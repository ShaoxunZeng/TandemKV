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

__device__ __forceinline__ unsigned long long e2e_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void e2e_mark_kernel(unsigned long long* times, unsigned idx) {
    if (threadIdx.x == 0) times[idx] = e2e_timer_ns();
}

__global__ void e2e_compute_kernel(unsigned long long* times, unsigned long long gap_ns) {
    if (threadIdx.x == 0) {
        const unsigned long long t_start = e2e_timer_ns();
        if (gap_ns > 0) {
            while (e2e_timer_ns() - t_start < gap_ns) {}
        }
        times[3] = e2e_timer_ns();
    }
}

// Helper kernels for Pipeline A (Official PureLRU -> Multi-SSD Stripe IoBatch Emitter)
__global__ void zero_stripe_counts_kernel(uint32_t num_links, uint32_t* const* stripe_counts) {
    if (threadIdx.x < num_links) {
        *stripe_counts[threadIdx.x] = 0u;
    }
}

__global__ void pure_lru_emit_stripes_kernel(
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

__global__ void verify_slot_pages_kernel(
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

enum class PipelineMode {
    A1_Pika_PureLRU_Fused,
    A2_PureLRU_Pipelined,
    C_Sync_CPU_LRU_SPDK,
    B1_Hybrid_AsyncLRU_SPDK_Stream,
    B2_Hybrid_AsyncLRU_SPDK_Batch,
    B3_Hybrid_AsyncLRU_SPDK_DirectHBM,
    B4_Hybrid_AsyncLRU_SPDK_AsyncTMA
};

const char* pipeline_name(PipelineMode m) {
    switch (m) {
        case PipelineMode::A1_Pika_PureLRU_Fused:             return "A1_Pika_FullGPU_Fused";
        case PipelineMode::A2_PureLRU_Pipelined:              return "A2_FullGPU_Pipelined";
        case PipelineMode::C_Sync_CPU_LRU_SPDK:               return "C_FullSync_CPU_LRU_SPDK";
        case PipelineMode::B1_Hybrid_AsyncLRU_SPDK_Stream:    return "B1_Hybrid_AsyncLRU_SPDK_Stream";
        case PipelineMode::B2_Hybrid_AsyncLRU_SPDK_Batch:     return "B2_Hybrid_AsyncLRU_SPDK_Batch";
        case PipelineMode::B3_Hybrid_AsyncLRU_SPDK_DirectHBM: return "B3_Hybrid_AsyncLRU_SPDK_DirectHBM";
        case PipelineMode::B4_Hybrid_AsyncLRU_SPDK_AsyncTMA:  return "B4_Hybrid_AsyncLRU_SPDK_AsyncTMA";
    }
    return "Unknown";
}

CpuFinishPolicy e2e_cpu_policy(PipelineMode m) {
    if (m == PipelineMode::B4_Hybrid_AsyncLRU_SPDK_AsyncTMA) return CpuFinishPolicy::AsyncTma;
    if (m == PipelineMode::B3_Hybrid_AsyncLRU_SPDK_DirectHBM) return CpuFinishPolicy::DirectHbm;
    if (m == PipelineMode::B2_Hybrid_AsyncLRU_SPDK_Batch) return CpuFinishPolicy::Batch;
    return CpuFinishPolicy::Streaming;
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

struct E2EConfig {
    std::string sock_path = std::getenv("MFLASHKV_QID_SOCK") ? std::getenv("MFLASHKV_QID_SOCK") : "/tmp/mflashkv_qid.sock";
    int gpu = 4;
    int numa_node = 1;
    int num_links = 4;
    int spdk_workers = 1; // 1 single CPU core for SPDK NVMe polling!
    int lru_cpu_core = 58;
    std::vector<int> spdk_cores = {56, 57, 59, 60};
    bool with_sync_cpu = false;

    int num_keys = 1048576;      // Logical KV block ID space (configurable via --num-keys)
    int num_slots = 65536;       // HBM KV slot pool (configurable via --slots)
    uint32_t cold_reserve = 10240;// >2 layers worst-case cold slot reserve (Paper §6.2)
    int keys_per_step = 19200;   // Paper §6.1: 64 concurrent requests x ~300 distinct blocks/req
    int target_misses = 1550;    // Controlled miss count per layer (~91.9% hit rate @ 19,200 keys!)
    uint64_t gap_us = 0;
    int warmup = 20;
    int samples = 100;
    uint64_t lba_span_pow2 = (1ULL << 24); // 16M blocks = 64 GiB per SSD
    std::string label;           // Optional scenario tag (enables extended multi-dimensional CSV columns)
    bool header = false;
    bool verify_verbose = false;
};

struct E2EHarness {
    E2EConfig cfg;
    std::vector<SharedNvmeLink> hw_links;
    std::vector<CpuSpdkLinkContext> spdk_ctxs;

    uint8_t* d_hbm_pool = nullptr;
    cudaStream_t stream = nullptr;

    // Dedicated verification buffers (independent reference read + bit-exact GPU page comparator)
    uint32_t max_verify_misses = 0;
    uint8_t* d_verify_ref = nullptr;
    int32_t* d_verify_miss_slots = nullptr;
    uint32_t* d_verify_err = nullptr; // [0]=mismatch_count, [1]=first_bad_miss, [2]=first_bad_byte

    // Per-step active inputs/outputs on GPU
    int32_t* d_active_keys = nullptr;
    int32_t* d_key_count = nullptr;
    int32_t* d_out_slots = nullptr;
    bool* d_out_misses = nullptr;
    int32_t* d_evicted = nullptr;
    unsigned long long* d_times = nullptr; // [0]=t0, [1]=after_plan, [2]=after_issue, [3]=after_compute, [4]=after_finish

    // Striped IoBatch descriptors on GPU
    std::vector<IoRequest*> d_stripe_items;
    std::vector<uint32_t*> d_stripe_counts;
    std::vector<IoStatus*> d_stripe_results;
    IoRequest** d_stripe_items_ptrs = nullptr;
    uint32_t** d_stripe_counts_ptrs = nullptr;
    IoBatch* d_batches = nullptr;

    // Pre-generated multi-step trace in device memory
    int total_steps = 0;
    int32_t* d_trace_keys = nullptr;
    std::vector<int32_t> seed_keys;
    std::vector<int32_t> host_trace;

    // Three LRU engines
    mflashkv::cuda::PureLRU* pure_lru = nullptr;
    CpuAsyncLruEngine hybrid_lru;
    CpuSyncLruEngine sync_cpu_lru;
    uint64_t lba_mask = 0;

    void init(const E2EConfig& c) {
        cfg = c;
        check_cuda(cudaSetDevice(cfg.gpu));
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        hw_links.resize(cfg.num_links);
        spdk_ctxs.resize(cfg.num_links);
        uint64_t min_blocks = UINT64_MAX;
        for (int k = 0; k < cfg.num_links; ++k) {
            hw_links[k].open(cfg.sock_path.c_str(), uint32_t(k), cfg.gpu);
            spdk_ctxs[k].init(&hw_links[k], cfg.numa_node);
            min_blocks = std::min(min_blocks, hw_links[k].total_4k_blocks);
        }
        uint64_t p2 = 1;
        while ((p2 << 1) <= std::min(cfg.lba_span_pow2, min_blocks)) p2 <<= 1;
        lba_mask = p2 - 1ULL;

        check_cuda(cudaMalloc(&d_hbm_pool, size_t(cfg.num_slots) * kBlockBytes));
        check_cuda(cudaMemset(d_hbm_pool, 0, size_t(cfg.num_slots) * kBlockBytes));

        max_verify_misses = uint32_t(cfg.num_links) * (MFLASHKV_DEPTH - 1);
        check_cuda(cudaMalloc(&d_verify_ref, size_t(max_verify_misses) * kBlockBytes));
        check_cuda(cudaMalloc(&d_verify_miss_slots, size_t(max_verify_misses) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_verify_err, 3 * sizeof(uint32_t)));

        check_cuda(cudaMalloc(&d_active_keys, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_key_count, sizeof(int32_t)));
        check_cuda(cudaMemcpy(d_key_count, &cfg.keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaMalloc(&d_out_slots, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_out_misses, size_t(cfg.keys_per_step) * sizeof(bool)));
        check_cuda(cudaMalloc(&d_evicted, size_t(cfg.keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_times, 5 * sizeof(unsigned long long)));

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
        if (cfg.with_sync_cpu) {
            sync_cpu_lru.init(cfg.num_keys, cfg.num_slots, d_hbm_pool, uint32_t(cfg.num_links),
                              lba_mask, cfg.numa_node);
        }

        build_realistic_decode_trace();
    }

    // Build a realistic multi-step sparse-attention decode trace (Paper §6.1):
    // - Hot working set resides near MRU end of seeded cache (~90-95% hit rate)
    // - Each step reselects ~2/3 from recent hot working set + rotates in `target_misses` cold historical blocks
    // - Identical deterministic key stream replayed from identical initial seed state for ALL pipelines!
    void build_realistic_decode_trace() {
        total_steps = cfg.warmup + cfg.samples;
        seed_keys.resize(cfg.num_slots);
        std::iota(seed_keys.begin(), seed_keys.end(), 0); // keys [0 .. num_slots-1] seeded oldest->newest

        // Hot working pool resides in the top (num_slots - cold_reserve - 2048) newest seeded keys
        // so both full-capacity LRU and 2-layer-reserved LRU share the exact hot working set!
        const int max_active = cfg.num_slots - int(cfg.cold_reserve);
        if (max_active < cfg.keys_per_step) {
            throw std::runtime_error("num_slots - cold_reserve must be >= keys_per_step");
        }
        const int hot_span = std::max(cfg.keys_per_step, max_active - 1024);
        const int hot_begin = cfg.num_slots - hot_span;
        std::vector<int32_t> hot_pool;
        hot_pool.reserve(hot_span);
        for (int k = hot_begin; k < cfg.num_slots; ++k) hot_pool.push_back(k);

        int next_cold_key = cfg.num_slots;
        std::mt19937_64 rng(20261217ULL + uint64_t(cfg.keys_per_step) * 131ULL + uint64_t(cfg.target_misses));

        host_trace.resize(size_t(total_steps) * size_t(cfg.keys_per_step));
        for (int step = 0; step < total_steps; ++step) {
            const int n_miss = std::min(cfg.target_misses, cfg.keys_per_step);
            const int n_hit = cfg.keys_per_step - n_miss;

            // Sample n_hit distinct keys from hot_pool
            for (int i = 0; i < n_hit; ++i) {
                size_t j = size_t(i) + size_t(rng() % (hot_pool.size() - size_t(i)));
                std::swap(hot_pool[i], hot_pool[j]);
            }
            int32_t* dst = &host_trace[size_t(step) * size_t(cfg.keys_per_step)];
            for (int i = 0; i < n_hit; ++i) dst[i] = hot_pool[i];

            // Inject n_miss distinct cold historical keys (wrapping cleanly only across large cold universe)
            for (int i = 0; i < n_miss; ++i) {
                int32_t ck = next_cold_key++;
                if (next_cold_key >= cfg.num_keys) next_cold_key = cfg.num_slots;
                dst[n_hit + i] = ck;
                // Newly fetched KV blocks become part of the shifting hot working set (Paper §6.1)!
                hot_pool[rng() % hot_pool.size()] = ck;
            }
            // Shuffle step keys so hits and misses are uniformly interleaved just like Top-k output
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
            hb[k] = {lp, {d_stripe_items[k], d_stripe_counts[k], MFLASHKV_DEPTH - 1}, d_stripe_results[k]};
        }
        check_cuda(cudaMemcpy(d_batches, hb.data(), hb.size() * sizeof(IoBatch), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    struct VerifiedStepPlan {
        int step_idx = -1;
        std::vector<int32_t> miss_slots;
        std::vector<int32_t> miss_keys;
        std::vector<uint64_t> miss_blks;
        std::vector<std::vector<IoRequest>> ref_stripe_reqs;
    };

    // Verify 100% slot uniqueness, exact emitted stripe (block_id, HBM address) descriptors,
    // and IoStatus == Success; simultaneously reconstruct independent reference read requests!
    void verify_step_descriptors(int step_idx, PipelineMode mode, VerifiedStepPlan& plan) {
        std::vector<int32_t> h_keys(cfg.keys_per_step);
        std::vector<int32_t> h_slots(cfg.keys_per_step);
        std::vector<uint8_t> h_misses(cfg.keys_per_step);
        check_cuda(cudaMemcpy(h_keys.data(), d_active_keys, h_keys.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(h_slots.data(), d_out_slots, h_slots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(h_misses.data(), d_out_misses, h_misses.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));

        plan = VerifiedStepPlan{};
        plan.step_idx = step_idx;
        plan.ref_stripe_reqs.assign(cfg.num_links, {});

        std::vector<std::vector<std::pair<uint64_t, uintptr_t>>> expected_pairs(cfg.num_links);
        std::unordered_set<int32_t> seen_slots;
        seen_slots.reserve(cfg.keys_per_step * 2);

        for (int i = 0; i < cfg.keys_per_step; ++i) {
            const int32_t s = h_slots[i];
            if (s < 0 || s >= cfg.num_slots) {
                throw std::runtime_error(std::string(pipeline_name(mode)) +
                                         " invalid HBM slot index " + std::to_string(s) +
                                         " at step " + std::to_string(step_idx));
            }
            if (!seen_slots.insert(s).second) {
                throw std::runtime_error(std::string(pipeline_name(mode)) +
                                         " duplicate HBM slot collision on slot " + std::to_string(s) +
                                         " at step " + std::to_string(step_idx));
            }
            if (h_misses[i]) {
                const int32_t k = h_keys[i];
                const uint32_t stripe = uint32_t(k) % uint32_t(cfg.num_links);
                const uint64_t blk = ((uint64_t(uint32_t(k) / uint32_t(cfg.num_links)) + 1ULL) * 2654435761ULL) & lba_mask;
                const size_t miss_idx = plan.miss_slots.size();
                if (miss_idx >= max_verify_misses) {
                    throw std::runtime_error("Total misses exceed verification buffer capacity");
                }
                plan.miss_slots.push_back(s);
                plan.miss_keys.push_back(k);
                plan.miss_blks.push_back(blk);
                expected_pairs[stripe].push_back({blk, uintptr_t(d_hbm_pool + size_t(s) * kBlockBytes)});
                plan.ref_stripe_reqs[stripe].push_back({blk, d_verify_ref + miss_idx * kBlockBytes, 0});
            }
        }

        // Verify stripe counts, exact 1-to-1 emitted (block_id, address) descriptors, and IoStatus == Success
        std::vector<IoRequest> emitted_items(MFLASHKV_DEPTH);
        std::vector<IoStatus> st(MFLASHKV_DEPTH);
        for (int k = 0; k < cfg.num_links; ++k) {
            uint32_t sc = 0;
            check_cuda(cudaMemcpy(&sc, d_stripe_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (sc > MFLASHKV_DEPTH - 1) {
                throw std::runtime_error("Stripe " + std::to_string(k) + " count " + std::to_string(sc) +
                                         " exceeds single-wave queue capacity " + std::to_string(MFLASHKV_DEPTH - 1));
            }
            if (sc != expected_pairs[k].size()) {
                throw std::runtime_error(std::string(pipeline_name(mode)) + " stripe " + std::to_string(k) +
                                         " count mismatch: emitted=" + std::to_string(sc) +
                                         " expected=" + std::to_string(expected_pairs[k].size()) +
                                         " at step " + std::to_string(step_idx));
            }
            if (sc > 0) {
                check_cuda(cudaMemcpy(emitted_items.data(), d_stripe_items[k], sc * sizeof(IoRequest), cudaMemcpyDeviceToHost));
                std::vector<std::pair<uint64_t, uintptr_t>> emitted_pairs(sc);
                for (uint32_t j = 0; j < sc; ++j) {
                    emitted_pairs[j] = {emitted_items[j].block_id, uintptr_t(emitted_items[j].address)};
                }
                std::sort(emitted_pairs.begin(), emitted_pairs.end());
                std::sort(expected_pairs[k].begin(), expected_pairs[k].end());
                if (emitted_pairs != expected_pairs[k]) {
                    throw std::runtime_error(std::string(pipeline_name(mode)) + " stripe " + std::to_string(k) +
                                             " emitted (block_id, HBM addr) descriptor mismatch at step " +
                                             std::to_string(step_idx));
                }

                check_cuda(cudaMemcpy(st.data(), d_stripe_results[k], sc * sizeof(IoStatus), cudaMemcpyDeviceToHost));
                for (uint32_t j = 0; j < sc; ++j) {
                    if (st[j].code != IoCode::Success) {
                        throw std::runtime_error(std::string(pipeline_name(mode)) + " stripe " + std::to_string(k) +
                                                 " IoStatus != Success at item " + std::to_string(j));
                    }
                }
            }
        }
    }

    // Read every missed 4 KiB SSD block independently into a distinctly poisoned HBM reference buffer,
    // then compare ALL 4,096 bytes of every dynamically allocated LRU HBM slot bit-for-bit on GPU!
    void verify_bit_exact_slot_payloads(const VerifiedStepPlan& plan, PipelineMode mode,
                                        bool force_gpu_direct, const char* check_tag) {
        const uint32_t num_misses = uint32_t(plan.miss_slots.size());
        if (num_misses == 0) {
            if (cfg.verify_verbose) {
                std::fprintf(stderr, "[VERIFY PASS] %s step=%d (%s): 0 misses (slots & descriptors verified)\n",
                             pipeline_name(mode), plan.step_idx, check_tag);
            }
            return;
        }

        // Poison d_verify_ref with a byte pattern strictly distinct from d_hbm_pool's mode poison
        const uint8_t ref_poison = force_gpu_direct ? 0x5Au : 0xA5u;
        check_cuda(cudaMemset(d_verify_ref, ref_poison, size_t(num_misses) * kBlockBytes));

        for (int k = 0; k < cfg.num_links; ++k) {
            const uint32_t cnt = uint32_t(plan.ref_stripe_reqs[k].size());
            check_cuda(cudaMemcpy(d_stripe_counts[k], &cnt, sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (cnt > 0) {
                check_cuda(cudaMemcpy(d_stripe_items[k], plan.ref_stripe_reqs[k].data(),
                                      cnt * sizeof(IoRequest), cudaMemcpyHostToDevice));
                check_cuda(cudaMemset(d_stripe_results[k], 0, cnt * sizeof(IoStatus)));
            }
        }

        if (force_gpu_direct) {
            if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, stream, Operation::Read) != 0)
                throw std::runtime_error("Verify GPU-Direct submit failed");
            if (mflashkv::cuda::finish_batches(d_batches, cfg.num_links, stream,
                                               mflashkv::cuda::ReadPolicy::Pipelined) != 0)
                throw std::runtime_error("Verify GPU-Direct finish failed");
        } else {
            const CpuFinishPolicy spdk_pol = e2e_cpu_policy(mode);
            if (seasonzeng::cpu_driver::submit_batches(d_batches, cfg.num_links, stream,
                                                       Operation::Read, spdk_pol) != 0)
                throw std::runtime_error("Verify CPU SPDK submit failed");
            if (seasonzeng::cpu_driver::finish_batches(d_batches, cfg.num_links, stream, spdk_pol) != 0)
                throw std::runtime_error("Verify CPU SPDK finish failed");
        }
        check_cuda(cudaStreamSynchronize(stream));

        std::vector<IoStatus> st(MFLASHKV_DEPTH);
        for (int k = 0; k < cfg.num_links; ++k) {
            const uint32_t cnt = uint32_t(plan.ref_stripe_reqs[k].size());
            if (cnt > 0) {
                check_cuda(cudaMemcpy(st.data(), d_stripe_results[k], cnt * sizeof(IoStatus), cudaMemcpyDeviceToHost));
                for (uint32_t j = 0; j < cnt; ++j) {
                    if (st[j].code != IoCode::Success) {
                        throw std::runtime_error(std::string(pipeline_name(mode)) + " verify reference read failed on stripe " +
                                                 std::to_string(k) + " item " + std::to_string(j));
                    }
                }
            }
        }

        check_cuda(cudaMemcpy(d_verify_miss_slots, plan.miss_slots.data(),
                              num_misses * sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaMemset(d_verify_err, 0, 3 * sizeof(uint32_t)));
        verify_slot_pages_kernel<<<num_misses, 256, 0, stream>>>(
            d_verify_miss_slots, num_misses, d_hbm_pool, d_verify_ref, d_verify_err);
        check_cuda(cudaStreamSynchronize(stream));

        uint32_t h_err[3]{};
        check_cuda(cudaMemcpy(h_err, d_verify_err, sizeof(h_err), cudaMemcpyDeviceToHost));
        if (h_err[0] != 0) {
            const uint32_t m = h_err[1];
            const uint32_t b = h_err[2];
            uint8_t got_b = 0, ref_b = 0;
            check_cuda(cudaMemcpy(&got_b, d_hbm_pool + size_t(plan.miss_slots[m]) * kBlockBytes + b, 1, cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(&ref_b, d_verify_ref + size_t(m) * kBlockBytes + b, 1, cudaMemcpyDeviceToHost));
            char msg[320];
            std::snprintf(msg, sizeof(msg),
                          "%s BIT-EXACT 4KiB PAYLOAD MISMATCH (%s) step=%d: mismatched_pages=%u "
                          "first_miss=%u key=%d blk=%llu slot=%d byte=%u got=0x%02x ref=0x%02x",
                          pipeline_name(mode), check_tag, plan.step_idx, h_err[0],
                          m, plan.miss_keys[m], (unsigned long long)plan.miss_blks[m],
                          plan.miss_slots[m], b, unsigned(got_b), unsigned(ref_b));
            throw std::runtime_error(msg);
        }

        if (cfg.verify_verbose) {
            std::fprintf(stderr, "[VERIFY PASS] %s step=%d (%s): %u misses x 4096B = %zu bytes bit-exact\n",
                         pipeline_name(mode), plan.step_idx, check_tag, num_misses, size_t(num_misses) * kBlockBytes);
        }
    }

    void run_pipeline(PipelineMode mode) {
        const bool use_cpu_spdk = (mode != PipelineMode::A1_Pika_PureLRU_Fused &&
                                   mode != PipelineMode::A2_PureLRU_Pipelined);
        const bool is_hybrid = (mode == PipelineMode::B1_Hybrid_AsyncLRU_SPDK_Stream ||
                                mode == PipelineMode::B2_Hybrid_AsyncLRU_SPDK_Batch ||
                                mode == PipelineMode::B3_Hybrid_AsyncLRU_SPDK_DirectHBM ||
                                mode == PipelineMode::B4_Hybrid_AsyncLRU_SPDK_AsyncTMA);
        const bool is_sync_cpu = (mode == PipelineMode::C_Sync_CPU_LRU_SPDK);
        const CpuFinishPolicy spdk_pol = e2e_cpu_policy(mode);

        // Poison HBM pool with mode-distinct byte pattern so stale pages from earlier modes can never pass!
        const uint8_t pool_poison = uint8_t(0x33u + uint32_t(mode) * 0x17u);
        check_cuda(cudaMemset(d_hbm_pool, pool_poison, size_t(cfg.num_slots) * kBlockBytes));

        // Reset LRU state identically to seeded warm pool!
        if (!use_cpu_spdk) {
            check_cuda(mflashkv::cuda::seed_lru(pure_lru, seed_keys.data(), cfg.num_slots), "seed_lru");
            for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
        } else {
            for (int k = 0; k < cfg.num_links; ++k) spdk_ctxs[k].reset_telemetry();
            if (is_hybrid) {
                hybrid_lru.seed(seed_keys.data(), cfg.num_slots);
                hybrid_lru.start_worker(cfg.lru_cpu_core);
            } else if (is_sync_cpu) {
                sync_cpu_lru.seed(seed_keys.data(), cfg.num_slots);
                sync_cpu_lru.start_worker(cfg.lru_cpu_core);
            }
        }
        bind_io_batches(use_cpu_spdk);

        CpuSpdkWorkerPool spdk_pool;
        std::vector<CpuSpdkLinkContext*> spdk_ptrs;
        if (use_cpu_spdk) {
            for (int k = 0; k < cfg.num_links; ++k) spdk_ptrs.push_back(&spdk_ctxs[k]);
            spdk_pool.start(spdk_ptrs, cfg.spdk_workers, cfg.spdk_cores, spdk_pol);
        }

        // Capture the ENTIRE [LRU Plan -> Stripe Pack -> NVMe Issue -> Layer Compute -> NVMe Finish] into ONE CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

        e2e_mark_kernel<<<1, 1, 0, stream>>>(d_times, 0);
        if (!use_cpu_spdk) {
            zero_stripe_counts_kernel<<<1, 32, 0, stream>>>(uint32_t(cfg.num_links), d_stripe_counts_ptrs);
            check_cuda(mflashkv::cuda::access_lru(
                pure_lru, d_active_keys, d_key_count, cfg.keys_per_step,
                d_out_slots, d_out_misses, d_evicted, stream), "access_lru");
            pure_lru_emit_stripes_kernel<<<64, 256, 0, stream>>>(
                d_active_keys, d_key_count, d_out_slots, d_out_misses,
                d_hbm_pool, uint32_t(cfg.num_links), d_stripe_counts_ptrs, d_stripe_items_ptrs, lba_mask);
        } else if (is_hybrid) {
            hybrid_lru.enqueue_gpu_plan_critical(
                d_active_keys, d_key_count, d_out_slots, d_out_misses,
                d_hbm_pool, uint32_t(cfg.num_links), d_stripe_counts_ptrs, d_stripe_items_ptrs,
                lba_mask, stream);
        } else {
            sync_cpu_lru.enqueue_gpu_plan(
                d_active_keys, d_key_count, d_out_slots, d_out_misses,
                uint32_t(cfg.num_links), d_stripe_counts_ptrs, d_stripe_items_ptrs, stream);
        }
        e2e_mark_kernel<<<1, 1, 0, stream>>>(d_times, 1);

        if (!use_cpu_spdk) {
            if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, stream, Operation::Read) != 0)
                throw std::runtime_error("Group A submit failed");
        } else {
            if (seasonzeng::cpu_driver::submit_batches(d_batches, cfg.num_links, stream, Operation::Read, spdk_pol) != 0)
                throw std::runtime_error("Group B/C submit failed");
        }
        e2e_mark_kernel<<<1, 1, 0, stream>>>(d_times, 2);
        if (is_hybrid) {
            hybrid_lru.enqueue_fork_async_log(d_key_count, stream);
        }
        e2e_compute_kernel<<<1, 32, 0, stream>>>(d_times, cfg.gap_us * 1000ULL);

        if (!use_cpu_spdk) {
            auto pol = (mode == PipelineMode::A1_Pika_PureLRU_Fused)
                ? mflashkv::cuda::ReadPolicy::Fused
                : mflashkv::cuda::ReadPolicy::Pipelined;
            if (mflashkv::cuda::finish_batches(d_batches, cfg.num_links, stream, pol) != 0)
                throw std::runtime_error("Group A finish failed");
        } else {
            if (seasonzeng::cpu_driver::finish_batches(d_batches, cfg.num_links, stream, spdk_pol) != 0)
                throw std::runtime_error("Group B/C finish failed");
        }
        e2e_mark_kernel<<<1, 1, 0, stream>>>(d_times, 4);
        if (is_hybrid) {
            hybrid_lru.enqueue_join_async_log(stream);
        }

        check_cuda(cudaStreamEndCapture(stream, &graph));
        check_cuda(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<double> plan_us, issue_us, finish_us, exposed_us, total_us;
        uint64_t total_measured_keys = 0, total_measured_misses = 0;
        VerifiedStepPlan final_plan;
        const int last_warmup = (cfg.warmup > 0) ? (cfg.warmup - 1) : -1;

        for (int step = 0; step < total_steps; ++step) {
            if (step == cfg.warmup) {
                if (is_hybrid) hybrid_lru.reset_telemetry();
                if (is_sync_cpu) sync_cpu_lru.reset_telemetry();
                if (use_cpu_spdk) {
                    for (int k = 0; k < cfg.num_links; ++k) spdk_ctxs[k].reset_telemetry();
                }
            }

            const int32_t* step_keys = d_trace_keys + size_t(step) * size_t(cfg.keys_per_step);
            check_cuda(cudaMemcpyAsync(d_active_keys, step_keys,
                                       size_t(cfg.keys_per_step) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
            check_cuda(cudaGraphLaunch(exec, stream));
            unsigned long long marks[5]{};
            check_cuda(cudaMemcpyAsync(marks, d_times, sizeof(marks), cudaMemcpyDeviceToHost, stream));
            check_cuda(cudaStreamSynchronize(stream));

            if (step >= cfg.warmup) {
                uint32_t step_misses = 0;
                for (int k = 0; k < cfg.num_links; ++k) {
                    uint32_t sc = 0;
                    check_cuda(cudaMemcpy(&sc, d_stripe_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    step_misses += sc;
                }
                total_measured_keys += uint64_t(cfg.keys_per_step);
                total_measured_misses += uint64_t(step_misses);

                double pl = double(marks[1] - marks[0]) / 1000.0;
                double is = double(marks[2] - marks[1]) / 1000.0;
                double fn = double(marks[4] - marks[3]) / 1000.0;
                double tt = double(marks[4] - marks[0]) / 1000.0;
                plan_us.push_back(pl);
                issue_us.push_back(is);
                finish_us.push_back(fn);
                exposed_us.push_back(pl + is + fn);
                total_us.push_back(tt);
            }

            if (step + 1 == total_steps) {
                // Save descriptors for post-loop independent GPU-Direct NVMe cross-verification
                verify_step_descriptors(step, mode, final_plan);
            } else if (step == 0 || step == last_warmup) {
                VerifiedStepPlan step_plan;
                verify_step_descriptors(step, mode, step_plan);
                verify_bit_exact_slot_payloads(step_plan, mode, /*force_gpu_direct=*/!use_cpu_spdk,
                                               "in_loop_payload_check");
            }
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        double cpu_lru_us = 0.0;
        if (use_cpu_spdk) {
            spdk_pool.stop();
            if (is_hybrid) {
                hybrid_lru.flush_and_stop();
                cpu_lru_us = hybrid_lru.avg_cpu_maint_us();
            } else if (is_sync_cpu) {
                cpu_lru_us = sync_cpu_lru.avg_cpu_maint_us();
                sync_cpu_lru.stop();
            }
        } else {
            for (int k = 0; k < cfg.num_links; ++k) hw_links[k].pull_cursor_from_gpu();
        }

        // Cross-verify ALL final-step 4 KiB HBM slot payloads landed by `mode` against an independent
        // Official GPU-Direct NVMe read into distinctly poisoned reference memory!
        for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
        bind_io_batches(/*use_cpu_spdk=*/false);
        verify_bit_exact_slot_payloads(final_plan, mode, /*force_gpu_direct=*/true,
                                       "cross_verify_vs_gpu_direct_nvme");
        for (int k = 0; k < cfg.num_links; ++k) {
            hw_links[k].pull_cursor_from_gpu();
            hw_links[k].checkpoint_cursor();
        }

        double hit_rate = 100.0 * (1.0 - double(total_measured_misses) / double(total_measured_keys));
        double avg_misses = double(total_measured_misses) / double(cfg.samples);
        double kv_mib = (avg_misses * double(kBlockBytes)) / (1024.0 * 1024.0);
        double p50_total = pct(total_us, 50.0);
        double io_window_us = std::max(1.0, p50_total - pct(plan_us, 50.0));
        double eff_bw_gbps = (avg_misses * double(kBlockBytes)) / (io_window_us * 1e3);

        if (!cfg.label.empty()) {
            // Extended CSV format:
            // label,mode,links,keys_per_step,avg_misses,kv_mib,hit_rate_pct,gap_us,plan_p50_us,issue_p50_us,finish_p50_us,finish_p99_us,exposed_gpu_p50_us,exposed_gpu_p99_us,total_p50_us,total_p99_us,eff_bw_gbps,cpu_lru_us
            std::printf("%s,%s,%d,%d,%.1f,%.3f,%.2f,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f\n",
                        cfg.label.c_str(), pipeline_name(mode), cfg.num_links,
                        cfg.keys_per_step, avg_misses, kv_mib, hit_rate,
                        (unsigned long long)cfg.gap_us,
                        pct(plan_us, 50.0),
                        pct(issue_us, 50.0),
                        pct(finish_us, 50.0),
                        pct(finish_us, 99.0),
                        pct(exposed_us, 50.0),
                        pct(exposed_us, 99.0),
                        p50_total,
                        pct(total_us, 99.0),
                        eff_bw_gbps,
                        cpu_lru_us);
        } else {
            // Standard CSV format:
            // mode,keys_per_step,avg_misses,hit_rate_pct,gap_us,plan_p50_us,issue_p50_us,finish_p50_us,exposed_gpu_p50_us,total_p50_us,total_p99_us,cpu_lru_us
            std::printf("%s,%d,%.1f,%.2f,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                        pipeline_name(mode), cfg.keys_per_step, avg_misses, hit_rate,
                        (unsigned long long)cfg.gap_us,
                        pct(plan_us, 50.0),
                        pct(issue_us, 50.0),
                        pct(finish_us, 50.0),
                        pct(exposed_us, 50.0),
                        p50_total,
                        pct(total_us, 99.0),
                        cpu_lru_us);
        }
        std::fflush(stdout);
    }

    void close() {
        if (pure_lru) { (void)mflashkv::cuda::destroy_lru(pure_lru); pure_lru = nullptr; }
        hybrid_lru.destroy();
        sync_cpu_lru.destroy();

        for (int k = 0; k < cfg.num_links; ++k) {
            if (d_stripe_items[k]) cudaFree(d_stripe_items[k]);
            if (d_stripe_counts[k]) cudaFree(d_stripe_counts[k]);
            if (d_stripe_results[k]) cudaFree(d_stripe_results[k]);
            spdk_ctxs[k].destroy();
            hw_links[k].close(false);
        }
        if (d_stripe_items_ptrs) cudaFree(d_stripe_items_ptrs);
        if (d_stripe_counts_ptrs) cudaFree(d_stripe_counts_ptrs);
        if (d_batches) cudaFree(d_batches);
        if (d_trace_keys) cudaFree(d_trace_keys);
        if (d_times) cudaFree(d_times);
        if (d_evicted) cudaFree(d_evicted);
        if (d_out_misses) cudaFree(d_out_misses);
        if (d_out_slots) cudaFree(d_out_slots);
        if (d_key_count) cudaFree(d_key_count);
        if (d_active_keys) cudaFree(d_active_keys);
        if (d_verify_err) cudaFree(d_verify_err);
        if (d_verify_miss_slots) cudaFree(d_verify_miss_slots);
        if (d_verify_ref) cudaFree(d_verify_ref);
        if (d_hbm_pool) cudaFree(d_hbm_pool);
        if (stream) cudaStreamDestroy(stream);
    }
};

} // namespace

int main(int argc, char** argv) {
    E2EConfig cfg;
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
        else if (a == "--gap-us") cfg.gap_us = std::stoull(next());
        else if (a == "--slots") cfg.num_slots = std::stoi(next());
        else if (a == "--reserve") cfg.cold_reserve = uint32_t(std::stoul(next()));
        else if (a == "--spdk-workers") cfg.spdk_workers = std::stoi(next());
        else if (a == "--warmup") cfg.warmup = std::stoi(next());
        else if (a == "--samples") cfg.samples = std::stoi(next());
        else if (a == "--label") cfg.label = next();
        else if (a == "--with-sync-cpu") cfg.with_sync_cpu = true;
        else if (a == "--header") cfg.header = true;
        else if (a == "--verify-verbose") cfg.verify_verbose = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.header) {
        if (!cfg.label.empty()) {
            std::puts("label,mode,links,keys_per_step,avg_misses,kv_mib,hit_rate_pct,gap_us,plan_p50_us,issue_p50_us,finish_p50_us,finish_p99_us,exposed_gpu_p50_us,exposed_gpu_p99_us,total_p50_us,total_p99_us,eff_bw_gbps,cpu_lru_us");
        } else {
            std::puts("mode,keys_per_step,avg_misses,hit_rate_pct,gap_us,plan_p50_us,issue_p50_us,finish_p50_us,exposed_gpu_p50_us,total_p50_us,total_p99_us,cpu_lru_us");
        }
    }

    try {
        E2EHarness h;
        h.init(cfg);
        // Default 4-system order: MFlashKV Original (Pipelined) -> Pika (Fused) -> Ours w/o AsyncTMA -> Ours w/ AsyncTMA
        h.run_pipeline(PipelineMode::A2_PureLRU_Pipelined);
        h.run_pipeline(PipelineMode::A1_Pika_PureLRU_Fused);
        if (cfg.with_sync_cpu) {
            h.run_pipeline(PipelineMode::C_Sync_CPU_LRU_SPDK);
        }
        h.run_pipeline(PipelineMode::B1_Hybrid_AsyncLRU_SPDK_Stream);
        h.run_pipeline(PipelineMode::B4_Hybrid_AsyncLRU_SPDK_AsyncTMA);
        h.close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
