// Faithful MFlashKV Figure 8 Multi-Stream + MoE All-to-All Overlap End-to-End Benchmark (Local PCIe NVMe SSDs)
//
// Captures the exact 3-stream Figure 8 schedule (MFlashKV Section 4.2 Eq. 1-2 & Section 5.2 Fig. 8)
// inside a SINGLE CUDA Graph (cudaGraphExec_t):
//   1. Main path (main_stream):
//        [pre-MoE l-2] -> [Layer l-2 MoE block (dispatch a2a + MoE compute + combine a2a)]
//        -> [Layer l-1: Attn l-1 + dispatch a2a + MoE l-1]
//        -> [Layer l-1 trailing MoE Combine all-to-all (a2a_us, idle SMs)]
//        -> wait(ev_kv_ready) -> [Attn l ready!]
//   2. Selection side stream (sel_stream, high priority):
//        wait(ev_pre_moe_l2) -> [Indexer l (indexer_us)] -> [Cache Planner (PureLRU vs TandemKV flat lookup)] -> record(ev_plan_done)
//   3. KV fetch side stream (kv_stream, high priority):
//        wait(ev_plan_done [+ optional ev_l1_start]) -> [issue (submit_batches)]
//        -> wait(ev_pre_combine_l1 [or --early-finish-us]) -> [finish (finish_batches)] -> record(ev_kv_ready)
//
// Measures TRUE critical-path exposed latency added to Main path before Attn l can execute:
//   exposed_main_us = total_main_with_kv_us - total_main_no_kv_p50_us
// alongside post-a2a stall, Layer l-1 compute stretch, and side-stream Plan / Issue / Finish durations,
// with 100% bit-exact 4,096-byte payload cross-verification against independent GPU-Direct NVMe reads.

#include "mflashkv/cpu_spdk.hpp"
#include "mflashkv/hybrid_lru.hpp"
#include "mflashkv/lru/cuda.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;
using namespace seasonzeng::hybrid_lru;

namespace {

__device__ __forceinline__ unsigned long long f8_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void f8_mark_kernel(unsigned long long* times, unsigned idx) {
    if (threadIdx.x == 0) times[idx] = f8_timer_ns();
}

__global__ void f8_idle_sm_comm_kernel(unsigned long long dur_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dur_ns > 0) {
        const unsigned long long t0 = f8_timer_ns();
        while (f8_timer_ns() - t0 < dur_ns) {}
    }
}

// Multi-wave SM + HBM compute tile modeling real Attn / MoE GEMM CTA waves across all H20 SMs
__global__ void f8_active_compute_tile_kernel(uint4* __restrict__ buf, size_t n_vec4, int fma_iters, uint32_t salt) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t idx = (tid + size_t(salt) * 1315423911ULL) % n_vec4;
    uint4 v = buf[idx];
    float a = float(v.x & 0xffffu) * 1e-4f + 1.0f;
    float b = float(v.y & 0xffffu) * 1e-4f + 1.1f;
    float c = float(v.z & 0xffffu) * 1e-4f + 0.9f;
    #pragma unroll 4
    for (int k = 0; k < fma_iters; ++k) {
        a = fmaf(a, b, c);
        b = fmaf(b, c, a * 0.5f);
        c = fmaf(c, 0.9999f, a * 1e-3f);
    }
    if ((idx % stride) < 64 || fma_iters > 0) {
        v.w ^= uint32_t(a + b + c);
        buf[idx] = v;
    }
}

__global__ void f8_zero_stripe_counts_kernel(uint32_t num_links, uint32_t* const* stripe_counts) {
    if (threadIdx.x < num_links) *stripe_counts[threadIdx.x] = 0u;
}

__global__ void f8_pure_lru_emit_stripes_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ d_count,
    const int32_t* __restrict__ slots,
    const bool* __restrict__ misses,
    uint8_t* hbm_pool,
    uint32_t num_links,
    uint32_t* __restrict__ const* stripe_counts,
    IoRequest* __restrict__ const* stripe_items,
    uint64_t lba_mask) {
    const int n = *d_count;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (!misses[i]) continue;
        const int32_t k = keys[i];
        const int32_t slot = slots[i];
        const uint32_t s = uint32_t(k) % num_links;
        const uint32_t pos = atomicAdd(stripe_counts[s], 1u);
        const uint64_t blk = ((uint64_t(uint32_t(k) / num_links) + 1ULL) * 2654435761ULL) & lba_mask;
        stripe_items[s][pos] = {blk, hbm_pool + size_t(slot) * kBlockBytes, 0};
    }
}

__global__ void f8_verify_slot_pages_kernel(
    const int32_t* __restrict__ miss_slots,
    uint32_t num_misses,
    const uint8_t* __restrict__ hbm_pool,
    const uint8_t* __restrict__ ref_pages,
    uint32_t* __restrict__ d_err) {
    const uint32_t m = blockIdx.x;
    if (m >= num_misses) return;
    const uint8_t* got = hbm_pool + size_t(miss_slots[m]) * kBlockBytes;
    const uint8_t* ref = ref_pages + size_t(m) * kBlockBytes;
    for (uint32_t b = threadIdx.x; b < kBlockBytes; b += blockDim.x) {
        if (got[b] != ref[b]) {
            if (atomicAdd(&d_err[0], 1u) == 0u) {
                d_err[1] = m;
                d_err[2] = b;
            }
            return;
        }
    }
}

enum class Fig8Mode {
    A2_PureLRU_Pipelined,
    A1_Pika_PureLRU_Fused,
    AB_AsyncLRU_GPU_IO,
    AB_PureLRU_CPU_SPDK,
    B1_Hybrid_SPDK_Stream,
    B4_Hybrid_SPDK_AsyncTMA
};

const char* mode_name(Fig8Mode m) {
    switch (m) {
        case Fig8Mode::A2_PureLRU_Pipelined:    return "A2_FullGPU_Pipelined";
        case Fig8Mode::A1_Pika_PureLRU_Fused:   return "A1_Pika_FullGPU_Fused";
        case Fig8Mode::AB_AsyncLRU_GPU_IO:      return "AB_AsyncLRU_GPU_IO";
        case Fig8Mode::AB_PureLRU_CPU_SPDK:     return "AB_PureLRU_CPU_SPDK";
        case Fig8Mode::B1_Hybrid_SPDK_Stream:   return "B1_Hybrid_AsyncLRU_SPDK_Stream";
        case Fig8Mode::B4_Hybrid_SPDK_AsyncTMA: return "B4_Hybrid_AsyncLRU_SPDK_AsyncTMA";
    }
    return "Unknown";
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

struct Fig8Config {
    std::string sock_path = std::getenv("MFLASHKV_QID_SOCK") ? std::getenv("MFLASHKV_QID_SOCK") : "/tmp/mflashkv_qid.sock";
    int gpu = 4;
    int numa_node = 1;
    int num_links = 4;
    int link_offset = 0;
    int spdk_workers = 1;
    int lru_cpu_core = 58;
    std::vector<int> spdk_cores = {56, 57, 59, 60};

    int num_keys = 1048576;
    int num_slots = 65536;
    uint32_t cold_reserve = 10240;
    int keys_per_step = 19200;
    int target_misses = 1848;

    uint64_t gap_us = 1500;       // Total Layer l-1 duration T_{l-1}^{layer} = T_{l-1}^{compute} + T_{a2a}
    uint64_t a2a_us = 95;         // Trailing MoE Combine all-to-all duration T_{a2a} at end of Layer l-1 (0 for dense/TP)
    int64_t l2_moe_us = -1;       // Total Layer l-2 MoE block duration T_{l-2}^{MoE} (-1 => auto 0.60 * gap_us)
    int64_t indexer_us = -1;      // Indexer l duration on Selection side stream (-1 => auto fits before l-2 combine a2a)
    int64_t early_finish_us = -1; // >=0 => launch finish X us after issue instead of waiting for Layer l-1 trailing a2a
    int active_sm = 1;            // 1 => calibrated multi-wave SM+HBM compute tiles during Attn/MoE; 0 => pure timer
    int align_issue_l1 = 1;       // 1 => issue starts at max(ev_plan_done, ev_l1_start) as drawn in Figure 8
    size_t a2a_pcie_kb = 0;       // Optional concurrent PCIe DMA traffic during trailing all-to-all

    int warmup = 20;
    int samples = 80;
    uint64_t lba_span_pow2 = (1ULL << 24);
    std::string label = "fig8";
    bool ablation_2x2 = false;
    bool random_working_set = false;
    bool header = false;
};

struct Fig8Harness {
    Fig8Config cfg;
    std::vector<SharedNvmeLink> hw_links;
    std::vector<CpuSpdkLinkContext> spdk_ctxs;

    uint8_t* d_hbm_pool = nullptr;
    uint4* d_sim_buf = nullptr;
    size_t sim_vec4_count = 0;
    double single_tile_us = 10.0;
    int tile_fma_iters = 64;

    uint8_t* h_a2a_pinned = nullptr;
    uint8_t* d_a2a_buf = nullptr;

    cudaStream_t main_stream = nullptr;
    cudaStream_t sel_stream = nullptr;
    cudaStream_t kv_stream = nullptr;
    cudaStream_t a2a_dma_stream = nullptr;

    cudaEvent_t ev_pre_moe_l2 = nullptr;
    cudaEvent_t ev_l1_start = nullptr;
    cudaEvent_t ev_pre_combine_l1 = nullptr;
    cudaEvent_t ev_plan_done = nullptr;
    cudaEvent_t ev_kv_ready = nullptr;
    cudaEvent_t ev_a2a_fork = nullptr;
    cudaEvent_t ev_a2a_join = nullptr;

    uint32_t max_verify_misses = 0;
    uint8_t* d_verify_ref = nullptr;
    int32_t* d_verify_miss_slots = nullptr;
    uint32_t* d_verify_err = nullptr;

    int32_t* d_active_keys = nullptr;
    int32_t* d_key_count = nullptr;
    int32_t* d_out_slots = nullptr;
    bool* d_out_misses = nullptr;
    int32_t* d_evicted = nullptr;
    // d_main_times: [0]=t0(pre_moe_l2), [1]=l1_start, [2]=l1_a2a_start, [3]=l1_end, [4]=attn_l_ready
    unsigned long long* d_main_times = nullptr;
    // d_side_times: [0]=plan_start, [1]=plan_end, [2]=issue_start, [3]=issue_end, [4]=finish_start, [5]=finish_end
    unsigned long long* d_side_times = nullptr;

    std::vector<IoRequest*> d_stripe_items;
    std::vector<uint32_t*> d_stripe_counts;
    std::vector<IoStatus*> d_stripe_results;
    IoRequest** d_stripe_items_ptrs = nullptr;
    uint32_t** d_stripe_counts_ptrs = nullptr;
    IoBatch* d_batches = nullptr;

    int total_steps = 0;
    int32_t* d_trace_keys = nullptr;
    std::vector<int32_t> seed_keys;
    std::vector<int32_t> host_trace;

    mflashkv::cuda::PureLRU* pure_lru = nullptr;
    CpuAsyncLruEngine hybrid_lru;
    uint64_t lba_mask = 0;

    uint64_t eff_l2_moe_us = 0;
    uint64_t eff_indexer_us = 0;
    uint64_t eff_a2a_us = 0;
    uint64_t eff_l1_compute_us = 0;

    double ref_full_main_p50_us = 0.0;
    double ref_l1_main_p50_us = 0.0;

    void init(const Fig8Config& c) {
        cfg = c;
        check_cuda(cudaSetDevice(cfg.gpu));

        int least_prio = 0, greatest_prio = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        check_cuda(cudaStreamCreateWithPriority(&main_stream, cudaStreamNonBlocking, least_prio));
        check_cuda(cudaStreamCreateWithPriority(&sel_stream, cudaStreamNonBlocking, greatest_prio));
        check_cuda(cudaStreamCreateWithPriority(&kv_stream, cudaStreamNonBlocking, greatest_prio));
        check_cuda(cudaStreamCreateWithPriority(&a2a_dma_stream, cudaStreamNonBlocking, least_prio));

        for (cudaEvent_t* ep : {&ev_pre_moe_l2, &ev_l1_start, &ev_pre_combine_l1,
                                &ev_plan_done, &ev_kv_ready, &ev_a2a_fork, &ev_a2a_join}) {
            check_cuda(cudaEventCreateWithFlags(ep, cudaEventDisableTiming));
        }

        hw_links.resize(cfg.num_links);
        spdk_ctxs.resize(cfg.num_links);
        uint64_t min_blocks = UINT64_MAX;
        for (int k = 0; k < cfg.num_links; ++k) {
            hw_links[k].open(cfg.sock_path.c_str(), uint32_t(cfg.link_offset + k), cfg.gpu);
            spdk_ctxs[k].init(&hw_links[k], cfg.numa_node);
            min_blocks = std::min(min_blocks, hw_links[k].total_4k_blocks);
        }
        uint64_t p2 = 1;
        while ((p2 << 1) <= std::min(cfg.lba_span_pow2, min_blocks)) p2 <<= 1;
        lba_mask = p2 - 1ULL;

        check_cuda(cudaMalloc(&d_hbm_pool, size_t(cfg.num_slots) * kBlockBytes));
        check_cuda(cudaMemset(d_hbm_pool, 0, size_t(cfg.num_slots) * kBlockBytes));

        // 128 MiB simulation buffer (>2.5x H20 50 MiB L2 cache) for realistic active SM + HBM compute tiles
        const size_t sim_bytes = 128ULL * 1024 * 1024;
        sim_vec4_count = sim_bytes / sizeof(uint4);
        check_cuda(cudaMalloc(&d_sim_buf, sim_bytes));
        check_cuda(cudaMemset(d_sim_buf, 1, sim_bytes));

        if (cfg.a2a_pcie_kb > 0) {
            const size_t abytes = cfg.a2a_pcie_kb * 1024ULL;
            check_cuda(cudaHostAlloc(&h_a2a_pinned, abytes, cudaHostAllocPortable));
            std::memset(h_a2a_pinned, 0x42, abytes);
            check_cuda(cudaMalloc(&d_a2a_buf, abytes));
        }

        max_verify_misses = uint32_t(cfg.num_links) * 2u * MFLASHKV_DEPTH;
        check_cuda(cudaMalloc(&d_verify_ref, size_t(max_verify_misses) * kBlockBytes));
        check_cuda(cudaMalloc(&d_verify_miss_slots, size_t(max_verify_misses) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_verify_err, 3 * sizeof(uint32_t)));

        check_cuda(cudaMalloc(&d_active_keys, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_key_count, sizeof(int32_t)));
        check_cuda(cudaMemcpy(d_key_count, &cfg.keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaMalloc(&d_out_slots, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_out_misses, size_t(cfg.keys_per_step) * sizeof(bool)));
        check_cuda(cudaMalloc(&d_evicted, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_main_times, 5 * sizeof(unsigned long long)));
        check_cuda(cudaMalloc(&d_side_times, 6 * sizeof(unsigned long long)));

        d_stripe_items.resize(cfg.num_links);
        d_stripe_counts.resize(cfg.num_links);
        d_stripe_results.resize(cfg.num_links);
        for (int k = 0; k < cfg.num_links; ++k) {
            check_cuda(cudaMalloc(&d_stripe_items[k], 2 * MFLASHKV_DEPTH * sizeof(IoRequest)));
            check_cuda(cudaMalloc(&d_stripe_counts[k], sizeof(uint32_t)));
            check_cuda(cudaMalloc(&d_stripe_results[k], 2 * MFLASHKV_DEPTH * sizeof(IoStatus)));
        }
        check_cuda(cudaMalloc(&d_stripe_items_ptrs, cfg.num_links * sizeof(IoRequest*)));
        check_cuda(cudaMalloc(&d_stripe_counts_ptrs, cfg.num_links * sizeof(uint32_t*)));
        check_cuda(cudaMemcpy(d_stripe_items_ptrs, d_stripe_items.data(),
                              cfg.num_links * sizeof(IoRequest*), cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(d_stripe_counts_ptrs, d_stripe_counts.data(),
                              cfg.num_links * sizeof(uint32_t*), cudaMemcpyHostToDevice));
        check_cuda(cudaMalloc(&d_batches, cfg.num_links * sizeof(IoBatch)));

        check_cuda(mflashkv::cuda::create_lru(&pure_lru, cfg.num_keys, cfg.num_slots), "create_lru");
        hybrid_lru.init(cfg.num_keys, cfg.num_slots, cfg.cold_reserve, cfg.keys_per_step, cfg.numa_node);

        // Configure Figure 8 layer & all-to-all windows
        eff_a2a_us = std::min(cfg.a2a_us, cfg.gap_us);
        eff_l1_compute_us = cfg.gap_us - eff_a2a_us;
        if (cfg.gap_us == 0) {
            eff_l2_moe_us = 0;
            eff_indexer_us = 0;
        } else {
            eff_l2_moe_us = (cfg.l2_moe_us >= 0)
                ? uint64_t(cfg.l2_moe_us)
                : std::max<uint64_t>(200, uint64_t(std::llround(0.60 * double(cfg.gap_us))));
            if (cfg.indexer_us >= 0) {
                eff_indexer_us = uint64_t(cfg.indexer_us);
            } else {
                const uint64_t planner_slack = std::max<uint64_t>(35, eff_a2a_us);
                eff_indexer_us = (eff_l2_moe_us > planner_slack) ? (eff_l2_moe_us - planner_slack) : 0;
            }
        }

        calibrate_active_tile();
        build_trace();
        measure_no_kv_reference();
    }

    void calibrate_active_tile() {
        if (!cfg.active_sm) return;
        // Calibrate INSIDE a warmed-up captured CUDA Graph with L2 flush so clock boost & cache state match 100%!
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t cex = nullptr;
        constexpr int kCalTiles = 32;
        check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
        for (int t = 0; t < kCalTiles; ++t) {
            f8_active_compute_tile_kernel<<<256, 256, 0, main_stream>>>(d_sim_buf, sim_vec4_count, tile_fma_iters, uint32_t(t * 97));
        }
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 1);
        check_cuda(cudaStreamEndCapture(main_stream, &cg));
        check_cuda(cudaGraphInstantiate(&cex, cg, 0));
        std::vector<double> cal_us;
        for (int it = 0; it < 35; ++it) {
            check_cuda(cudaMemsetAsync(d_hbm_pool, 0x55, std::min<size_t>(size_t(cfg.num_slots) * kBlockBytes, 64ULL * 1024 * 1024), main_stream));
            check_cuda(cudaGraphLaunch(cex, main_stream));
            unsigned long long cm[2]{};
            check_cuda(cudaMemcpyAsync(cm, d_main_times, sizeof(cm), cudaMemcpyDeviceToHost, main_stream));
            check_cuda(cudaStreamSynchronize(main_stream));
            if (it >= 15) cal_us.push_back(double(cm[1] - cm[0]) / 1000.0);
        }
        single_tile_us = std::max(2.0, pct(cal_us, 50.0) / double(kCalTiles));
        cudaGraphExecDestroy(cex);
        cudaGraphDestroy(cg);
    }

    void enqueue_compute_segment(cudaStream_t s, uint64_t target_us, uint32_t salt_base) {
        if (target_us == 0) return;
        if (!cfg.active_sm) {
            f8_idle_sm_comm_kernel<<<1, 32, 0, s>>>(target_us * 1000ULL);
            return;
        }
        int n_tiles = int(std::floor(double(target_us) / single_tile_us));
        for (int t = 0; t < n_tiles; ++t) {
            f8_active_compute_tile_kernel<<<256, 256, 0, s>>>(
                d_sim_buf, sim_vec4_count, tile_fma_iters, salt_base + uint32_t(t) * 97u);
        }
        const double rem_us = double(target_us) - double(n_tiles) * single_tile_us;
        if (rem_us > 1.5) {
            f8_idle_sm_comm_kernel<<<1, 32, 0, s>>>(uint64_t(rem_us * 1000.0));
        }
    }

    void enqueue_main_path_layers() {
        // Layer l-2 MoE block: [dispatch a2a] -> [MoE GEMM] -> [combine a2a]
        if (eff_l2_moe_us > 0) {
            const uint64_t l2_a2a_each = std::min(eff_a2a_us, eff_l2_moe_us / 2);
            const uint64_t l2_gemm = eff_l2_moe_us - 2 * l2_a2a_each;
            if (l2_a2a_each > 0) f8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(l2_a2a_each * 1000ULL);
            enqueue_compute_segment(main_stream, l2_gemm, 1000u);
            if (l2_a2a_each > 0) f8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(l2_a2a_each * 1000ULL);
        }

        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 1);
        check_cuda(cudaEventRecord(ev_l1_start, main_stream));

        // Layer l-1 Compute before trailing Combine all-to-all: [Attn l-1] -> [dispatch a2a] -> [MoE l-1]
        if (eff_l1_compute_us > 0) {
            const uint64_t disp_a2a = std::min(eff_a2a_us, eff_l1_compute_us / 3);
            const uint64_t gemm_tot = eff_l1_compute_us - disp_a2a;
            const uint64_t attn_us = gemm_tot * 40ULL / 100ULL;
            const uint64_t moe_us = gemm_tot - attn_us;
            enqueue_compute_segment(main_stream, attn_us, 2000u);
            if (disp_a2a > 0) f8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(disp_a2a * 1000ULL);
            enqueue_compute_segment(main_stream, moe_us, 3000u);
        }

        // Start of Layer l-1 trailing MoE Combine all-to-all window (where MFlashKV launches finish!)
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 2);
        check_cuda(cudaEventRecord(ev_pre_combine_l1, main_stream));

        if (eff_a2a_us > 0) {
            if (cfg.a2a_pcie_kb > 0) {
                const size_t half_b = (cfg.a2a_pcie_kb * 1024ULL) / 2;
                check_cuda(cudaEventRecord(ev_a2a_fork, main_stream));
                check_cuda(cudaStreamWaitEvent(a2a_dma_stream, ev_a2a_fork, 0));
                if (half_b > 0) {
                    check_cuda(cudaMemcpyAsync(h_a2a_pinned, d_a2a_buf, half_b, cudaMemcpyDeviceToHost, a2a_dma_stream));
                    check_cuda(cudaMemcpyAsync(d_a2a_buf + half_b, h_a2a_pinned + half_b, half_b, cudaMemcpyHostToDevice, a2a_dma_stream));
                }
                check_cuda(cudaEventRecord(ev_a2a_join, a2a_dma_stream));
            }
            f8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(eff_a2a_us * 1000ULL);
            if (cfg.a2a_pcie_kb > 0) {
                check_cuda(cudaStreamWaitEvent(main_stream, ev_a2a_join, 0));
            }
        }
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 3);
    }

    void measure_no_kv_reference() {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
        check_cuda(cudaEventRecord(ev_pre_moe_l2, main_stream));
        enqueue_main_path_layers();
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 4);
        check_cuda(cudaStreamEndCapture(main_stream, &g));
        check_cuda(cudaGraphInstantiate(&ex, g, 0));

        std::vector<double> full_v, l1_v;
        const int steps = cfg.warmup + cfg.samples;
        for (int s = 0; s < steps; ++s) {
            if (cfg.active_sm) {
                check_cuda(cudaMemsetAsync(d_hbm_pool, 0x55, std::min<size_t>(size_t(cfg.num_slots) * kBlockBytes, 64ULL * 1024 * 1024), main_stream));
            }
            check_cuda(cudaGraphLaunch(ex, main_stream));
            unsigned long long m[5]{};
            check_cuda(cudaMemcpyAsync(m, d_main_times, sizeof(m), cudaMemcpyDeviceToHost, main_stream));
            check_cuda(cudaStreamSynchronize(main_stream));
            if (s >= cfg.warmup) {
                full_v.push_back(double(m[4] - m[0]) / 1000.0);
                l1_v.push_back(double(m[4] - m[1]) / 1000.0);
            }
        }
        ref_full_main_p50_us = pct(full_v, 50.0);
        ref_l1_main_p50_us = pct(l1_v, 50.0);
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(g);
    }

    void build_trace() {
        total_steps = cfg.warmup + cfg.samples;
        seed_keys.resize(cfg.num_slots);
        if (cfg.random_working_set) {
            std::mt19937_64 rseed(20261223ULL);
            std::vector<int32_t> u(cfg.num_keys);
            std::iota(u.begin(), u.end(), 0);
            for (int i = 0; i < cfg.num_slots; ++i) {
                size_t j = size_t(i) + size_t(rseed() % (u.size() - size_t(i)));
                std::swap(u[i], u[j]);
                seed_keys[i] = u[i];
            }
        } else {
            std::iota(seed_keys.begin(), seed_keys.end(), 0);
        }

        const int max_active = cfg.num_slots - int(cfg.cold_reserve);
        if (max_active < cfg.keys_per_step) {
            throw std::runtime_error("num_slots - cold_reserve must be >= keys_per_step");
        }
        const int hot_span = std::max(cfg.keys_per_step, max_active - 1024);
        const int hot_begin = cfg.num_slots - hot_span;
        std::vector<int32_t> hot_pool;
        hot_pool.reserve(hot_span);
        for (int i = hot_begin; i < cfg.num_slots; ++i) hot_pool.push_back(seed_keys[i]);

        std::unordered_set<int32_t> seeded_set(seed_keys.begin(), seed_keys.end());
        std::vector<int32_t> cold_universe;
        cold_universe.reserve(std::min(cfg.num_keys - cfg.num_slots, (total_steps + 2) * std::max(1, cfg.target_misses)));
        for (int k = 0; k < cfg.num_keys && int(cold_universe.size()) < (total_steps + 4) * std::max(16, cfg.target_misses); ++k) {
            if (seeded_set.find(k) == seeded_set.end()) cold_universe.push_back(k);
        }
        if (cold_universe.empty()) throw std::runtime_error("Empty cold universe");

        size_t cold_cursor = 0;
        std::mt19937_64 rng(20261217ULL + uint64_t(cfg.keys_per_step) * 131ULL + uint64_t(cfg.target_misses));
        host_trace.resize(size_t(total_steps) * size_t(cfg.keys_per_step));

        for (int step = 0; step < total_steps; ++step) {
            const int n_miss = std::min(cfg.target_misses, cfg.keys_per_step);
            const int n_hit = cfg.keys_per_step - n_miss;
            for (int i = 0; i < n_hit; ++i) {
                size_t j = size_t(i) + size_t(rng() % (hot_pool.size() - size_t(i)));
                std::swap(hot_pool[i], hot_pool[j]);
            }
            int32_t* dst = &host_trace[size_t(step) * size_t(cfg.keys_per_step)];
            for (int i = 0; i < n_hit; ++i) dst[i] = hot_pool[i];
            for (int i = 0; i < n_miss; ++i) {
                int32_t ck = cold_universe[cold_cursor++ % cold_universe.size()];
                dst[n_hit + i] = ck;
                hot_pool[rng() % hot_pool.size()] = ck;
            }
            std::shuffle(dst, dst + cfg.keys_per_step, rng);
        }

        check_cuda(cudaMalloc(&d_trace_keys, host_trace.size() * sizeof(int32_t)));
        check_cuda(cudaMemcpy(d_trace_keys, host_trace.data(),
                              host_trace.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    void bind_io_batches(bool use_cpu_spdk) {
        std::vector<IoBatch> hb(cfg.num_links);
        for (int k = 0; k < cfg.num_links; ++k) {
            IoLinkDevice* lp = use_cpu_spdk
                ? static_cast<IoLinkDevice*>(spdk_ctxs[k].d_link)
                : static_cast<IoLinkDevice*>(hw_links[k].d_link);
            hb[k] = {lp, {d_stripe_items[k], d_stripe_counts[k], 2 * MFLASHKV_DEPTH}, d_stripe_results[k]};
        }
        check_cuda(cudaMemcpy(d_batches, hb.data(), hb.size() * sizeof(IoBatch), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    void verify_final_step(int step_idx, Fig8Mode mode) {
        std::vector<int32_t> h_keys(cfg.keys_per_step), h_slots(cfg.keys_per_step);
        std::vector<uint8_t> h_misses(cfg.keys_per_step);
        check_cuda(cudaMemcpy(h_keys.data(), d_active_keys, h_keys.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(h_slots.data(), d_out_slots, h_slots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(h_misses.data(), d_out_misses, h_misses.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        std::vector<int32_t> miss_slots;
        std::vector<std::vector<IoRequest>> ref_reqs(cfg.num_links);
        std::unordered_set<int32_t> seen;
        for (int i = 0; i < cfg.keys_per_step; ++i) {
            const int32_t s = h_slots[i];
            if (s < 0 || s >= cfg.num_slots || !seen.insert(s).second) {
                throw std::runtime_error(std::string(mode_name(mode)) + " invalid/duplicate HBM slot at step " + std::to_string(step_idx));
            }
            if (h_misses[i]) {
                const int32_t k = h_keys[i];
                const uint32_t st = uint32_t(k) % uint32_t(cfg.num_links);
                const uint64_t blk = ((uint64_t(uint32_t(k) / uint32_t(cfg.num_links)) + 1ULL) * 2654435761ULL) & lba_mask;
                const size_t midx = miss_slots.size();
                if (midx >= max_verify_misses) throw std::runtime_error("Misses exceed verify capacity");
                miss_slots.push_back(s);
                ref_reqs[st].push_back({blk, d_verify_ref + midx * kBlockBytes, 0});
            }
        }
        std::vector<IoStatus> st_buf(2 * MFLASHKV_DEPTH);
        for (int k = 0; k < cfg.num_links; ++k) {
            uint32_t sc = 0;
            check_cuda(cudaMemcpy(&sc, d_stripe_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (sc > 0) {
                check_cuda(cudaMemcpy(st_buf.data(), d_stripe_results[k], sc * sizeof(IoStatus), cudaMemcpyDeviceToHost));
                for (uint32_t j = 0; j < sc; ++j) {
                    if (st_buf[j].code != IoCode::Success)
                        throw std::runtime_error(std::string(mode_name(mode)) + " IoStatus != Success");
                }
            }
        }
        const uint32_t nm = uint32_t(miss_slots.size());
        if (!nm) return;

        for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
        bind_io_batches(false);
        check_cuda(cudaMemset(d_verify_ref, 0x5A, size_t(nm) * kBlockBytes));
        for (int k = 0; k < cfg.num_links; ++k) {
            const uint32_t cnt = uint32_t(ref_reqs[k].size());
            check_cuda(cudaMemcpy(d_stripe_counts[k], &cnt, sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (cnt > 0) {
                check_cuda(cudaMemcpy(d_stripe_items[k], ref_reqs[k].data(), cnt * sizeof(IoRequest), cudaMemcpyHostToDevice));
                check_cuda(cudaMemset(d_stripe_results[k], 0, cnt * sizeof(IoStatus)));
            }
        }
        if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, main_stream, Operation::Read) != 0 ||
            mflashkv::cuda::finish_batches(d_batches, cfg.num_links, main_stream, mflashkv::cuda::ReadPolicy::Pipelined) != 0) {
            throw std::runtime_error("Verify GPU-Direct NVMe read failed");
        }
        check_cuda(cudaMemcpy(d_verify_miss_slots, miss_slots.data(), nm * sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaMemset(d_verify_err, 0, 3 * sizeof(uint32_t)));
        f8_verify_slot_pages_kernel<<<nm, 256, 0, main_stream>>>(d_verify_miss_slots, nm, d_hbm_pool, d_verify_ref, d_verify_err);
        check_cuda(cudaStreamSynchronize(main_stream));
        uint32_t herr[3]{};
        check_cuda(cudaMemcpy(herr, d_verify_err, sizeof(herr), cudaMemcpyDeviceToHost));
        for (int k = 0; k < cfg.num_links; ++k) {
            hw_links[k].pull_cursor_from_gpu();
            hw_links[k].checkpoint_cursor();
        }
        if (herr[0] != 0) {
            throw std::runtime_error(std::string(mode_name(mode)) + " BIT-EXACT 4096B PAYLOAD MISMATCH");
        }
    }

    void run_mode(Fig8Mode mode) {
        const bool use_hybrid_lru = (mode == Fig8Mode::AB_AsyncLRU_GPU_IO ||
                                     mode == Fig8Mode::B1_Hybrid_SPDK_Stream ||
                                     mode == Fig8Mode::B4_Hybrid_SPDK_AsyncTMA);
        const bool use_cpu_spdk = (mode == Fig8Mode::AB_PureLRU_CPU_SPDK ||
                                   mode == Fig8Mode::B1_Hybrid_SPDK_Stream ||
                                   mode == Fig8Mode::B4_Hybrid_SPDK_AsyncTMA);
        const CpuFinishPolicy spdk_pol = (mode == Fig8Mode::B4_Hybrid_SPDK_AsyncTMA)
            ? CpuFinishPolicy::AsyncTma
            : CpuFinishPolicy::Streaming;

        check_cuda(cudaMemset(d_hbm_pool, uint8_t(0x21u + uint32_t(mode) * 0x19u), size_t(cfg.num_slots) * kBlockBytes));

        if (!use_hybrid_lru) {
            check_cuda(mflashkv::cuda::seed_lru(pure_lru, seed_keys.data(), cfg.num_slots), "seed_lru");
        } else {
            hybrid_lru.seed(seed_keys.data(), cfg.num_slots);
            hybrid_lru.start_worker(cfg.lru_cpu_core);
        }
        if (!use_cpu_spdk) {
            for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
        } else {
            for (int k = 0; k < cfg.num_links; ++k) spdk_ctxs[k].reset_telemetry();
        }
        bind_io_batches(use_cpu_spdk);

        CpuSpdkWorkerPool spdk_pool;
        std::vector<CpuSpdkLinkContext*> spdk_ptrs;
        if (use_cpu_spdk) {
            for (int k = 0; k < cfg.num_links; ++k) spdk_ptrs.push_back(&spdk_ctxs[k]);
            spdk_pool.start(spdk_ptrs, cfg.spdk_workers, cfg.spdk_cores, spdk_pol);
        }

        // Capture the FULL 3-stream Figure 8 schedule into a SINGLE CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));

        // 1. Main stream marks pre-MoE l-2 and forks Selection side stream
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
        check_cuda(cudaEventRecord(ev_pre_moe_l2, main_stream));

        // 2. Selection side stream: Indexer l + Cache Planner (PureLRU vs TandemKV flat lookup)
        check_cuda(cudaStreamWaitEvent(sel_stream, ev_pre_moe_l2, 0));
        if (eff_indexer_us > 0) {
            f8_idle_sm_comm_kernel<<<1, 32, 0, sel_stream>>>(eff_indexer_us * 1000ULL);
        }
        f8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 0);
        if (!use_hybrid_lru) {
            f8_zero_stripe_counts_kernel<<<1, 32, 0, sel_stream>>>(uint32_t(cfg.num_links), d_stripe_counts_ptrs);
            check_cuda(mflashkv::cuda::access_lru(
                pure_lru, d_active_keys, d_key_count, cfg.keys_per_step,
                d_out_slots, d_out_misses, d_evicted, sel_stream), "access_lru");
            f8_pure_lru_emit_stripes_kernel<<<64, 256, 0, sel_stream>>>(
                d_active_keys, d_key_count, d_out_slots, d_out_misses,
                d_hbm_pool, uint32_t(cfg.num_links), d_stripe_counts_ptrs, d_stripe_items_ptrs, lba_mask);
        } else {
            hybrid_lru.enqueue_gpu_plan_critical(
                d_active_keys, d_key_count, d_out_slots, d_out_misses,
                d_hbm_pool, uint32_t(cfg.num_links), d_stripe_counts_ptrs, d_stripe_items_ptrs,
                lba_mask, sel_stream);
        }
        f8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 1);
        check_cuda(cudaEventRecord(ev_plan_done, sel_stream));

        // 3. Main stream executes Layer l-2 MoE block + Layer l-1 [Attn + dispatch a2a + MoE + trailing combine a2a]
        enqueue_main_path_layers();

        // 4. KV fetch side stream: waits for Planner (+ Layer l-1 start if aligned), runs Issue, then runs Finish at trailing a2a!
        check_cuda(cudaStreamWaitEvent(kv_stream, ev_plan_done, 0));
        if (cfg.align_issue_l1 && eff_l2_moe_us > 0) {
            check_cuda(cudaStreamWaitEvent(kv_stream, ev_l1_start, 0));
        }
        f8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 2);
        if (!use_cpu_spdk) {
            if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, kv_stream, Operation::Read) != 0)
                throw std::runtime_error("GPU-Direct submit failed");
        } else {
            if (seasonzeng::cpu_driver::submit_batches(d_batches, cfg.num_links, kv_stream, Operation::Read, spdk_pol) != 0)
                throw std::runtime_error("CPU-SPDK submit failed");
        }
        f8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 3);

        if (use_hybrid_lru) {
            hybrid_lru.enqueue_fork_async_log(d_key_count, kv_stream);
        }

        if (cfg.early_finish_us >= 0) {
            if (cfg.early_finish_us > 0) {
                f8_idle_sm_comm_kernel<<<1, 32, 0, kv_stream>>>(uint64_t(cfg.early_finish_us) * 1000ULL);
            }
        } else {
            // Official Figure 8 schedule: defer finish until start of Layer l-1's trailing all-to-all!
            check_cuda(cudaStreamWaitEvent(kv_stream, ev_pre_combine_l1, 0));
        }

        f8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 4);
        if (!use_cpu_spdk) {
            auto pol = (mode == Fig8Mode::A1_Pika_PureLRU_Fused)
                ? mflashkv::cuda::ReadPolicy::Fused
                : mflashkv::cuda::ReadPolicy::Pipelined;
            if (mflashkv::cuda::finish_batches(d_batches, cfg.num_links, kv_stream, pol) != 0)
                throw std::runtime_error("GPU-Direct finish failed");
        } else {
            if (seasonzeng::cpu_driver::finish_batches(d_batches, cfg.num_links, kv_stream, spdk_pol) != 0)
                throw std::runtime_error("CPU-SPDK finish failed");
        }
        f8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 5);
        check_cuda(cudaEventRecord(ev_kv_ready, kv_stream));

        // 5. Main stream Attn l waits for KV readiness!
        check_cuda(cudaStreamWaitEvent(main_stream, ev_kv_ready, 0));
        f8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 4);

        if (use_hybrid_lru) {
            hybrid_lru.enqueue_join_async_log(main_stream);
        }

        check_cuda(cudaStreamEndCapture(main_stream, &graph));
        check_cuda(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<double> side_plan_v, side_issue_v, side_finish_v;
        std::vector<double> post_a2a_stall_v, l1_total_v, full_total_v, exposed_l1_v, exposed_full_v, l1_stretch_v;
        uint64_t meas_keys = 0, meas_misses = 0;

        for (int step = 0; step < total_steps; ++step) {
            if (step == cfg.warmup) {
                if (use_hybrid_lru) hybrid_lru.reset_telemetry();
                if (use_cpu_spdk) {
                    for (int k = 0; k < cfg.num_links; ++k) spdk_ctxs[k].reset_telemetry();
                }
            }
            if (cfg.active_sm) {
                check_cuda(cudaMemsetAsync(d_verify_ref, 0x55, std::min<size_t>(size_t(max_verify_misses) * kBlockBytes, 64ULL * 1024 * 1024), main_stream));
            }
            const int32_t* step_keys = d_trace_keys + size_t(step) * size_t(cfg.keys_per_step);
            check_cuda(cudaMemcpyAsync(d_active_keys, step_keys,
                                       size_t(cfg.keys_per_step) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, main_stream));
            check_cuda(cudaGraphLaunch(exec, main_stream));
            unsigned long long mt[5]{}, st[6]{};
            check_cuda(cudaMemcpyAsync(mt, d_main_times, sizeof(mt), cudaMemcpyDeviceToHost, main_stream));
            check_cuda(cudaMemcpyAsync(st, d_side_times, sizeof(st), cudaMemcpyDeviceToHost, main_stream));
            check_cuda(cudaStreamSynchronize(main_stream));

            if (step >= cfg.warmup) {
                uint32_t step_m = 0;
                for (int k = 0; k < cfg.num_links; ++k) {
                    uint32_t sc = 0;
                    check_cuda(cudaMemcpy(&sc, d_stripe_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    step_m += sc;
                }
                meas_keys += uint64_t(cfg.keys_per_step);
                meas_misses += uint64_t(step_m);

                const double s_plan = double(st[1] - st[0]) / 1000.0;
                const double s_issue = double(st[3] - st[2]) / 1000.0;
                const double s_finish = double(st[5] - st[4]) / 1000.0;
                const double post_a2a = double(mt[4] - mt[3]) / 1000.0;
                const double l1_dur = double(mt[3] - mt[1]) / 1000.0;
                const double l1_with_stall = double(mt[4] - mt[1]) / 1000.0;
                const double full_with_stall = double(mt[4] - mt[0]) / 1000.0;

                side_plan_v.push_back(s_plan);
                side_issue_v.push_back(s_issue);
                side_finish_v.push_back(s_finish);
                post_a2a_stall_v.push_back(post_a2a);
                l1_total_v.push_back(l1_with_stall);
                full_total_v.push_back(full_with_stall);
                l1_stretch_v.push_back(l1_dur - ref_l1_main_p50_us);
                exposed_l1_v.push_back(std::max(0.0, l1_with_stall - ref_l1_main_p50_us));
                exposed_full_v.push_back(std::max(0.0, full_with_stall - ref_full_main_p50_us));
            }
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        double cpu_lru_us = 0.0;
        if (use_cpu_spdk) spdk_pool.stop();
        else for (int k = 0; k < cfg.num_links; ++k) hw_links[k].pull_cursor_from_gpu();
        if (use_hybrid_lru) {
            hybrid_lru.flush_and_stop();
            cpu_lru_us = hybrid_lru.avg_cpu_maint_us();
        }

        verify_final_step(total_steps - 1, mode);

        const double hit_rate = 100.0 * (1.0 - double(meas_misses) / double(meas_keys));
        const double avg_misses = double(meas_misses) / double(cfg.samples);
        const double kv_mib = (avg_misses * double(kBlockBytes)) / (1024.0 * 1024.0);
        const double l1_e2e_p50 = pct(l1_total_v, 50.0);
        const double eff_bw_gbps = (avg_misses * double(kBlockBytes)) / (std::max(1.0, l1_e2e_p50) * 1e3);

        std::printf("%s,%s,%d,%d,%.1f,%.3f,%.2f,%llu,%llu,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f\n",
                    cfg.label.c_str(), mode_name(mode), cfg.num_links, cfg.keys_per_step,
                    avg_misses, kv_mib, hit_rate,
                    (unsigned long long)cfg.gap_us,
                    (unsigned long long)eff_a2a_us,
                    (unsigned long long)eff_l2_moe_us,
                    ref_l1_main_p50_us,
                    pct(side_plan_v, 50.0),
                    pct(side_issue_v, 50.0),
                    pct(side_finish_v, 50.0),
                    pct(post_a2a_stall_v, 50.0),
                    pct(l1_stretch_v, 50.0),
                    pct(exposed_full_v, 50.0),
                    l1_e2e_p50,
                    eff_bw_gbps,
                    cpu_lru_us);
        std::fflush(stdout);
    }

    void close() {
        if (pure_lru) { (void)mflashkv::cuda::destroy_lru(pure_lru); pure_lru = nullptr; }
        hybrid_lru.destroy();
        for (int k = 0; k < cfg.num_links; ++k) {
            if (d_stripe_items[k]) cudaFree(d_stripe_items[k]);
            if (d_stripe_counts[k]) cudaFree(d_stripe_counts[k]);
            if (d_stripe_results[k]) cudaFree(d_stripe_results[k]);
            spdk_ctxs[k].destroy();
            hw_links[k].close(false);
        }
        for (void* p : {(void*)d_stripe_items_ptrs, (void*)d_stripe_counts_ptrs, (void*)d_batches,
                        (void*)d_trace_keys, (void*)d_main_times, (void*)d_side_times,
                        (void*)d_evicted, (void*)d_out_misses, (void*)d_out_slots,
                        (void*)d_key_count, (void*)d_active_keys, (void*)d_verify_err,
                        (void*)d_verify_miss_slots, (void*)d_verify_ref, (void*)d_a2a_buf,
                        (void*)d_sim_buf, (void*)d_hbm_pool}) {
            if (p) cudaFree(p);
        }
        if (h_a2a_pinned) cudaFreeHost(h_a2a_pinned);
        for (cudaEvent_t e : {ev_pre_moe_l2, ev_l1_start, ev_pre_combine_l1,
                              ev_plan_done, ev_kv_ready, ev_a2a_fork, ev_a2a_join}) {
            if (e) cudaEventDestroy(e);
        }
        for (cudaStream_t s : {main_stream, sel_stream, kv_stream, a2a_dma_stream}) {
            if (s) cudaStreamDestroy(s);
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    Fig8Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
            return argv[++i];
        };
        if (a == "--sock") cfg.sock_path = next();
        else if (a == "--gpu") cfg.gpu = std::stoi(next());
        else if (a == "--numa") cfg.numa_node = std::stoi(next());
        else if (a == "--links") cfg.num_links = std::stoi(next());
        else if (a == "--link-offset") cfg.link_offset = std::stoi(next());
        else if (a == "--spdk-workers") cfg.spdk_workers = std::stoi(next());
        else if (a == "--lru-core") cfg.lru_cpu_core = std::stoi(next());
        else if (a == "--spdk-cores") {
            cfg.spdk_cores.clear();
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) cfg.spdk_cores.push_back(std::stoi(tok));
        }
        else if (a == "--keys") cfg.keys_per_step = std::stoi(next());
        else if (a == "--num-keys") cfg.num_keys = std::stoi(next());
        else if (a == "--misses") cfg.target_misses = std::stoi(next());
        else if (a == "--slots") cfg.num_slots = std::stoi(next());
        else if (a == "--reserve") cfg.cold_reserve = uint32_t(std::stoul(next()));
        else if (a == "--gap-us") cfg.gap_us = std::stoull(next());
        else if (a == "--a2a-us") cfg.a2a_us = std::stoull(next());
        else if (a == "--l2-moe-us") cfg.l2_moe_us = std::stoll(next());
        else if (a == "--indexer-us") cfg.indexer_us = std::stoll(next());
        else if (a == "--early-finish-us") cfg.early_finish_us = std::stoll(next());
        else if (a == "--active-sm") cfg.active_sm = std::stoi(next());
        else if (a == "--align-issue-l1") cfg.align_issue_l1 = std::stoi(next());
        else if (a == "--a2a-pcie-kb") cfg.a2a_pcie_kb = std::stoull(next());
        else if (a == "--warmup") cfg.warmup = std::stoi(next());
        else if (a == "--samples") cfg.samples = std::stoi(next());
        else if (a == "--label") cfg.label = next();
        else if (a == "--ablation-2x2") cfg.ablation_2x2 = true;
        else if (a == "--random-working-set") cfg.random_working_set = true;
        else if (a == "--header") cfg.header = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.header) {
        std::puts("label,mode,links,keys_per_step,avg_misses,kv_mib,hit_rate_pct,gap_us,a2a_us,l2_moe_us,ref_l1_p50_us,side_plan_p50_us,side_issue_p50_us,side_finish_p50_us,post_a2a_stall_p50_us,l1_stretch_p50_us,exposed_p50_us,l1_e2e_p50_us,eff_bw_gbps,cpu_lru_us");
    }

    try {
        Fig8Harness h;
        h.init(cfg);
        if (cfg.ablation_2x2) {
            h.run_mode(Fig8Mode::A2_PureLRU_Pipelined);
            h.run_mode(Fig8Mode::AB_AsyncLRU_GPU_IO);
            h.run_mode(Fig8Mode::AB_PureLRU_CPU_SPDK);
            h.run_mode(Fig8Mode::B1_Hybrid_SPDK_Stream);
            h.run_mode(Fig8Mode::B4_Hybrid_SPDK_AsyncTMA);
        } else {
            h.run_mode(Fig8Mode::A2_PureLRU_Pipelined);
            h.run_mode(Fig8Mode::A1_Pika_PureLRU_Fused);
            h.run_mode(Fig8Mode::B1_Hybrid_SPDK_Stream);
            h.run_mode(Fig8Mode::B4_Hybrid_SPDK_AsyncTMA);
        }
        h.close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
