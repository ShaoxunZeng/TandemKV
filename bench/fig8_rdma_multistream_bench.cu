// Faithful MFlashKV Figure 8 Multi-Stream + MoE All-to-All Overlap Remote RoCEv2 SSD Benchmark:
//   MiniMax Official MFlashKV (DOCA 3.4 GPUNetIO Pipelined & Fused + GPU PureLRU)
//     vs
//   TandemKV (Zero GPU NIC/NVMe Driver + CPU libibverbs + HybridAsyncLRU + AsyncTMA / DirectHBM)
//
// Captures the exact 3-stream Figure 8 schedule inside a single CUDA Graph AND optionally drives
// real concurrent Cross-Node MoE Combine All-to-All RoCEv2 RDMA traffic (--a2a-roce-kb) on the
// exact same physical RoCEv2 RNIC pair during Layer l-1's trailing Combine all-to-all window!

#include "mflashkv/cuda.hpp"
#include "mflashkv/cpu_spdk.hpp"
#include "mflashkv/hybrid_lru.hpp"
#include "mflashkv/lru/cuda.hpp"
#include "rdma_target.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;
using namespace seasonzeng::hybrid_lru;

namespace {

__device__ __forceinline__ unsigned long long r8_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void r8_mark_kernel(unsigned long long* times, unsigned idx) {
    if (threadIdx.x == 0) times[idx] = r8_timer_ns();
}

__global__ void r8_idle_sm_comm_kernel(unsigned long long dur_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dur_ns > 0) {
        const unsigned long long t0 = r8_timer_ns();
        while (r8_timer_ns() - t0 < dur_ns) {}
    }
}

// Signals a host RoCEv2 All-to-All worker right when Layer l-1's trailing Combine all-to-all starts,
// and waits for both T_a2a and the physical RoCEv2 All-to-All transfer to complete!
struct alignas(128) HostRoceA2AChannel {
    alignas(128) volatile uint64_t trigger_seq;
    alignas(128) volatile uint64_t done_seq;
};

__global__ void r8_roce_a2a_kernel(HostRoceA2AChannel* dev_ch, uint64_t* d_seq, unsigned long long min_dur_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned long long t0 = r8_timer_ns();
        if (dev_ch) {
            const uint64_t s = ++(*d_seq);
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&dev_ch->trigger_seq), "l"(s) : "memory");
            uint64_t d = 0;
            do {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(d) : "l"(&dev_ch->done_seq) : "memory");
            } while (d < s);
        }
        while (r8_timer_ns() - t0 < min_dur_ns) {}
    }
}

__global__ void r8_active_compute_tile_kernel(uint4* __restrict__ buf, size_t n_vec4, int fma_iters, uint32_t salt) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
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
    v.w ^= uint32_t(a + b + c);
    buf[idx] = v;
}

__global__ void r8_zero_stripe_counts_kernel(uint32_t num_links, uint32_t* const* stripe_counts) {
    if (threadIdx.x < num_links) *stripe_counts[threadIdx.x] = 0u;
}

__global__ void r8_pure_lru_emit_stripes_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ d_count,
    const int32_t* __restrict__ slots,
    const bool* __restrict__ misses,
    uint8_t* hbm_pool,
    uint32_t num_links,
    uint32_t* __restrict__ const* stripe_counts,
    IoRequest* __restrict__ const* stripe_items,
    uint64_t lba_mask,
    uint32_t hbm_lkey) {
    const int n = *d_count;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (!misses[i]) continue;
        const int32_t k = keys[i];
        const int32_t slot = slots[i];
        const uint32_t s = uint32_t(k) % num_links;
        const uint32_t pos = atomicAdd(stripe_counts[s], 1u);
        const uint64_t blk = ((uint64_t(uint32_t(k) / num_links) + 1ULL) * 2654435761ULL) & lba_mask;
        stripe_items[s][pos] = {blk, hbm_pool + size_t(slot) * kBlockBytes, hbm_lkey};
    }
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

struct CapturedVerifySnapshot {
    std::string sys_name;
    int step = 0;
    std::vector<uint32_t> link_idx;
    std::vector<uint64_t> blks;
    std::vector<uint8_t> pages; // Got from GPU HBM after RoCEv2 transfer
};

// Background Cross-Node MoE All-to-All traffic generator on the same RoCEv2 RNIC pair during Combine all-to-all
struct RoceA2AWorker {
    struct Ep {
        ibv_context* ctx = nullptr;
        ibv_pd* pd = nullptr;
        ibv_cq* cq = nullptr;
        ibv_qp* qp = nullptr;
        ibv_mr* mr = nullptr;
        void* buf = nullptr;
        ibv_gid gid{};
        ibv_mtu mtu = IBV_MTU_4096;
    } a, b;

    HostRoceA2AChannel* host_ch = nullptr;
    HostRoceA2AChannel* dev_ch = nullptr;
    uint64_t* d_seq = nullptr;
    size_t payload_bytes = 0;
    std::atomic<bool> running{false};
    std::thread th;

    void init(const std::string& hca_a, const std::string& hca_b, int gid_idx, size_t bytes, int core) {
        payload_bytes = bytes;
        if (payload_bytes == 0) return;
        const size_t cap = std::max<size_t>(16ULL * 1024 * 1024, payload_bytes * 4);
        auto open_ep = [&](Ep& e, const std::string& hca) {
            int n = 0;
            ibv_device** list = ibv_get_device_list(&n);
            for (int i = 0; i < n; ++i)
                if (hca == ibv_get_device_name(list[i])) { e.ctx = ibv_open_device(list[i]); break; }
            ibv_free_device_list(list);
            if (!e.ctx) throw std::runtime_error("RoceA2AWorker open HCA failed: " + hca);
            ibv_port_attr pa{};
            ibv_query_port(e.ctx, 1, &pa);
            e.mtu = pa.active_mtu;
            ibv_query_gid(e.ctx, 1, gid_idx, &e.gid);
            e.pd = ibv_alloc_pd(e.ctx);
            e.cq = ibv_create_cq(e.ctx, 64, nullptr, nullptr, 0);
            ibv_qp_init_attr qia{};
            qia.send_cq = qia.recv_cq = e.cq;
            qia.qp_type = IBV_QPT_RC;
            qia.cap = {32, 32, 1, 1, 0};
            e.qp = ibv_create_qp(e.pd, &qia);
            ibv_qp_attr qa{};
            qa.qp_state = IBV_QPS_INIT; qa.port_num = 1;
            qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
            ibv_modify_qp(e.qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
            e.buf = std::aligned_alloc(4096, cap);
            std::memset(e.buf, 0x77, cap);
            e.mr = ibv_reg_mr(e.pd, e.buf, cap, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        };
        open_ep(a, hca_a);
        open_ep(b, hca_b);
        auto conn = [&](Ep& s, const Ep& p) {
            ibv_qp_attr qa{};
            qa.qp_state = IBV_QPS_RTR;
            qa.path_mtu = std::min(s.mtu, p.mtu);
            qa.dest_qp_num = p.qp->qp_num;
            qa.max_dest_rd_atomic = 16; qa.min_rnr_timer = 12;
            qa.ah_attr.is_global = 1; qa.ah_attr.port_num = 1;
            qa.ah_attr.grh.sgid_index = uint8_t(gid_idx); qa.ah_attr.grh.hop_limit = 64;
            qa.ah_attr.grh.dgid = p.gid;
            ibv_modify_qp(s.qp, &qa, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                     IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
            std::memset(&qa, 0, sizeof(qa));
            qa.qp_state = IBV_QPS_RTS; qa.timeout = 14; qa.retry_cnt = 3; qa.rnr_retry = 3; qa.max_rd_atomic = 16;
            ibv_modify_qp(s.qp, &qa, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                     IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
        };
        conn(a, b);
        conn(b, a);

        check_cuda(cudaHostAlloc(&host_ch, sizeof(HostRoceA2AChannel), cudaHostAllocMapped));
        std::memset(host_ch, 0, sizeof(HostRoceA2AChannel));
        check_cuda(cudaHostGetDevicePointer(&dev_ch, host_ch, 0));
        check_cuda(cudaMalloc(&d_seq, sizeof(uint64_t)));
        check_cuda(cudaMemset(d_seq, 0, sizeof(uint64_t)));
        reset_seq();

        running.store(true, std::memory_order_release);
        th = std::thread([this, core, cap]() {
            if (core >= 0) {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
            uint64_t cur = 0;
            while (running.load(std::memory_order_relaxed)) {
                const uint64_t trig = __atomic_load_n(&host_ch->trigger_seq, __ATOMIC_ACQUIRE);
                if (trig <= cur) { _mm_pause(); continue; }
                // Full-duplex Combine all-to-all burst across the same RoCEv2 RNIC pair!
                ibv_sge sa{uintptr_t(a.buf), uint32_t(payload_bytes), a.mr->lkey};
                ibv_send_wr wa{};
                wa.wr_id = trig; wa.sg_list = &sa; wa.num_sge = 1;
                wa.opcode = IBV_WR_RDMA_WRITE; wa.send_flags = IBV_SEND_SIGNALED;
                wa.wr.rdma.remote_addr = uintptr_t(b.buf) + cap / 2; wa.wr.rdma.rkey = b.mr->rkey;

                ibv_sge sb{uintptr_t(b.buf), uint32_t(payload_bytes), b.mr->lkey};
                ibv_send_wr wb{};
                wb.wr_id = trig; wb.sg_list = &sb; wb.num_sge = 1;
                wb.opcode = IBV_WR_RDMA_WRITE; wb.send_flags = IBV_SEND_SIGNALED;
                wb.wr.rdma.remote_addr = uintptr_t(a.buf) + cap / 2; wb.wr.rdma.rkey = a.mr->rkey;

                ibv_send_wr *ba = nullptr, *bb = nullptr;
                ibv_post_send(a.qp, &wa, &ba);
                ibv_post_send(b.qp, &wb, &bb);
                int da = 0, db = 0;
                ibv_wc wc{};
                while (!da || !db) {
                    if (!da && ibv_poll_cq(a.cq, 1, &wc) > 0) da = 1;
                    if (!db && ibv_poll_cq(b.cq, 1, &wc) > 0) db = 1;
                }
                cur = trig;
                __atomic_store_n(&host_ch->done_seq, cur, __ATOMIC_RELEASE);
            }
        });
    }

    void reset_seq() {
        // Monotonic sequence counters across runs avoid worker/device cursor desynchronization!
    }

    void stop() {
        running.store(false, std::memory_order_release);
        if (th.joinable()) th.join();
        for (Ep* e : {&a, &b}) {
            if (e->mr) { ibv_dereg_mr(e->mr); e->mr = nullptr; }
            if (e->qp) { ibv_destroy_qp(e->qp); e->qp = nullptr; }
            if (e->cq) { ibv_destroy_cq(e->cq); e->cq = nullptr; }
            if (e->pd) { ibv_dealloc_pd(e->pd); e->pd = nullptr; }
            if (e->ctx) { ibv_close_device(e->ctx); e->ctx = nullptr; }
            if (e->buf) { std::free(e->buf); e->buf = nullptr; }
        }
        if (host_ch) { cudaFreeHost(host_ch); host_ch = nullptr; dev_ch = nullptr; }
        if (d_seq) { cudaFree(d_seq); d_seq = nullptr; }
    }
    ~RoceA2AWorker() { stop(); }
};

} // namespace

int main(int argc, char** argv) {
    std::string init_hca = "mlx5_bond_8", target_hca = "mlx5_bond_2", sock_path = "/tmp/mflashkv_qid.sock", label = "rdma_fig8";
    int gpu = 4, numa = 1, gid_index = 3, num_links = 4;
    int spdk_core = 56, lru_core = 58, target_core_base = 60, a2a_core = 66;
    int keys_per_step = 19200, target_misses = 1550, num_slots = 65536, num_keys = 1048576;
    uint32_t reserve = 10240;
    uint64_t gap_us = 1500, a2a_us = 110;
    size_t a2a_roce_kb = 0; // Concurrent Cross-Node MoE Combine All-to-All traffic per rank (KiB)
    int active_sm = 1;
    int warmup = 10, samples = 30;
    bool header = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
            return argv[++i];
        };
        if (a == "--hca") init_hca = next();
        else if (a == "--target-hca") target_hca = next();
        else if (a == "--sock") sock_path = next();
        else if (a == "--label") label = next();
        else if (a == "--gpu") gpu = std::stoi(next());
        else if (a == "--numa") numa = std::stoi(next());
        else if (a == "--gid-index") gid_index = std::stoi(next());
        else if (a == "--links") num_links = std::stoi(next());
        else if (a == "--spdk-core") spdk_core = std::stoi(next());
        else if (a == "--lru-core") lru_core = std::stoi(next());
        else if (a == "--keys") keys_per_step = std::stoi(next());
        else if (a == "--misses") target_misses = std::stoi(next());
        else if (a == "--gap-us") gap_us = std::stoull(next());
        else if (a == "--a2a-us") a2a_us = std::stoull(next());
        else if (a == "--a2a-roce-kb") a2a_roce_kb = std::stoull(next());
        else if (a == "--active-sm") active_sm = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--samples") samples = std::stoi(next());
        else if (a == "--header") header = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    try {
        check_cuda(cudaSetDevice(gpu));
        int least_prio = 0, greatest_prio = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        cudaStream_t main_stream = nullptr, sel_stream = nullptr, kv_stream = nullptr;
        check_cuda(cudaStreamCreateWithPriority(&main_stream, cudaStreamNonBlocking, least_prio));
        check_cuda(cudaStreamCreateWithPriority(&sel_stream, cudaStreamNonBlocking, greatest_prio));
        check_cuda(cudaStreamCreateWithPriority(&kv_stream, cudaStreamNonBlocking, greatest_prio));

        cudaEvent_t ev_pre_moe_l2, ev_l1_start, ev_pre_combine_l1, ev_plan_done, ev_kv_ready;
        for (cudaEvent_t* ep : {&ev_pre_moe_l2, &ev_l1_start, &ev_pre_combine_l1, &ev_plan_done, &ev_kv_ready})
            check_cuda(cudaEventCreateWithFlags(ep, cudaEventDisableTiming));

        const size_t pool_bytes = size_t(num_slots) * kBlockBytes;
        uint8_t* d_hbm_pool = nullptr;
        check_cuda(cudaMalloc(&d_hbm_pool, pool_bytes));

        const size_t sim_bytes = 128ULL * 1024 * 1024;
        const size_t sim_vec4 = sim_bytes / sizeof(uint4);
        uint4* d_sim_buf = nullptr;
        check_cuda(cudaMalloc(&d_sim_buf, sim_bytes));
        check_cuda(cudaMemset(d_sim_buf, 1, sim_bytes));

        double single_tile_us = 10.0;
        if (active_sm) {
            for (int w = 0; w < 8; ++w)
                r8_active_compute_tile_kernel<<<256, 256, 0, main_stream>>>(d_sim_buf, sim_vec4, 64, uint32_t(w));
            check_cuda(cudaStreamSynchronize(main_stream));
            cudaEvent_t c0, c1;
            cudaEventCreate(&c0); cudaEventCreate(&c1);
            cudaEventRecord(c0, main_stream);
            for (int t = 0; t < 40; ++t)
                r8_active_compute_tile_kernel<<<256, 256, 0, main_stream>>>(d_sim_buf, sim_vec4, 64, uint32_t(t));
            cudaEventRecord(c1, main_stream);
            check_cuda(cudaStreamSynchronize(main_stream));
            float cms = 0.0f;
            cudaEventElapsedTime(&cms, c0, c1);
            single_tile_us = std::max(2.0, (double(cms) * 1000.0) / 40.0);
            cudaEventDestroy(c0); cudaEventDestroy(c1);
        }

        RoceA2AWorker roce_a2a;
        auto reset_a2a_worker = [&]() {
            roce_a2a.stop();
            // Let switch/NIC RoCEv2 DCQCN congestion timers decay between distinct systems (never inside a run)
            if (a2a_roce_kb > 0) usleep(1500000);
            roce_a2a.init(init_hca, target_hca, gid_index, a2a_roce_kb * 1024ULL, a2a_core);
        };
        reset_a2a_worker();

        const uint64_t eff_a2a_us = std::min(a2a_us, gap_us);
        const uint64_t eff_l1_cmp_us = gap_us - eff_a2a_us;
        const uint64_t eff_l2_moe_us = (gap_us == 0) ? 0 : std::max<uint64_t>(200, uint64_t(std::llround(0.60 * double(gap_us))));
        const uint64_t planner_slack = std::max<uint64_t>(35, eff_a2a_us);
        const uint64_t eff_indexer_us = (eff_l2_moe_us > planner_slack) ? (eff_l2_moe_us - planner_slack) : 0;

        auto enqueue_compute_seg = [&](cudaStream_t s, uint64_t tus, uint32_t salt) {
            if (!tus) return;
            if (!active_sm) { r8_idle_sm_comm_kernel<<<1, 32, 0, s>>>(tus * 1000ULL); return; }
            int nt = int(std::floor(double(tus) / single_tile_us));
            for (int t = 0; t < nt; ++t)
                r8_active_compute_tile_kernel<<<256, 256, 0, s>>>(d_sim_buf, sim_vec4, 64, salt + uint32_t(t) * 97u);
            double rem = double(tus) - double(nt) * single_tile_us;
            if (rem > 1.5) r8_idle_sm_comm_kernel<<<1, 32, 0, s>>>(uint64_t(rem * 1000.0));
        };

        unsigned long long *d_main_times = nullptr, *d_side_times = nullptr;
        check_cuda(cudaMalloc(&d_main_times, 5 * sizeof(unsigned long long)));
        check_cuda(cudaMalloc(&d_side_times, 6 * sizeof(unsigned long long)));

        auto enqueue_main_layers = [&]() {
            if (eff_l2_moe_us > 0) {
                uint64_t l2a = std::min(eff_a2a_us, eff_l2_moe_us / 2);
                uint64_t l2g = eff_l2_moe_us - 2 * l2a;
                if (l2a > 0) r8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(l2a * 1000ULL);
                enqueue_compute_seg(main_stream, l2g, 1000u);
                if (l2a > 0) r8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(l2a * 1000ULL);
            }
            r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 1);
            check_cuda(cudaEventRecord(ev_l1_start, main_stream));

            if (eff_l1_cmp_us > 0) {
                uint64_t da = std::min(eff_a2a_us, eff_l1_cmp_us / 3);
                uint64_t gt = eff_l1_cmp_us - da;
                uint64_t au = gt * 40ULL / 100ULL;
                enqueue_compute_seg(main_stream, au, 2000u);
                if (da > 0) r8_idle_sm_comm_kernel<<<1, 32, 0, main_stream>>>(da * 1000ULL);
                enqueue_compute_seg(main_stream, gt - au, 3000u);
            }
            r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 2);
            check_cuda(cudaEventRecord(ev_pre_combine_l1, main_stream));
            if (eff_a2a_us > 0 || a2a_roce_kb > 0) {
                r8_roce_a2a_kernel<<<1, 32, 0, main_stream>>>(roce_a2a.dev_ch, roce_a2a.d_seq, eff_a2a_us * 1000ULL);
            }
            r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 3);
        };

        // Measure unperturbed No-KV Main path reference (including real RoCEv2 Combine all-to-all if enabled!)
        double ref_full_p50_us = 0.0, ref_l1_p50_us = 0.0, ref_a2a_p50_us = 0.0;
        {
            roce_a2a.reset_seq();
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));
            r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
            check_cuda(cudaEventRecord(ev_pre_moe_l2, main_stream));
            enqueue_main_layers();
            r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 4);
            check_cuda(cudaStreamEndCapture(main_stream, &g));
            check_cuda(cudaGraphInstantiate(&ex, g, 0));

            std::vector<double> fv, lv, av;
            for (int s = 0; s < warmup + samples; ++s) {
                check_cuda(cudaGraphLaunch(ex, main_stream));
                unsigned long long mt[5]{};
                check_cuda(cudaMemcpyAsync(mt, d_main_times, sizeof(mt), cudaMemcpyDeviceToHost, main_stream));
                check_cuda(cudaStreamSynchronize(main_stream));
                if (s >= warmup) {
                    fv.push_back(double(mt[4] - mt[0]) / 1000.0);
                    lv.push_back(double(mt[4] - mt[1]) / 1000.0);
                    av.push_back(double(mt[3] - mt[2]) / 1000.0);
                }
            }
            ref_full_p50_us = pct(fv, 50.0);
            ref_l1_p50_us = pct(lv, 50.0);
            ref_a2a_p50_us = pct(av, 50.0);
            cudaGraphExecDestroy(ex);
            cudaGraphDestroy(g);
        }

        const uint64_t lba_mask = (1ULL << 24) - 1ULL;
        int32_t *d_active_keys = nullptr, *d_key_count = nullptr, *d_out_slots = nullptr;
        bool* d_out_misses = nullptr;
        check_cuda(cudaMalloc(&d_active_keys, size_t(keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_key_count, sizeof(int32_t)));
        check_cuda(cudaMemcpy(d_key_count, &keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
        check_cuda(cudaMalloc(&d_out_slots, size_t(keys_per_step) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_out_misses, size_t(keys_per_step) * sizeof(bool)));

        std::vector<IoRequest*> d_items(num_links);
        std::vector<uint32_t*> d_counts(num_links);
        std::vector<IoStatus*> d_results(num_links);
        for (int k = 0; k < num_links; ++k) {
            check_cuda(cudaMalloc(&d_items[k], MFLASHKV_DEPTH * sizeof(IoRequest)));
            check_cuda(cudaMalloc(&d_counts[k], sizeof(uint32_t)));
            check_cuda(cudaMalloc(&d_results[k], MFLASHKV_DEPTH * sizeof(IoStatus)));
        }
        IoRequest** d_items_ptrs = nullptr;
        uint32_t** d_counts_ptrs = nullptr;
        IoBatch* d_batches = nullptr;
        check_cuda(cudaMalloc(&d_items_ptrs, num_links * sizeof(IoRequest*)));
        check_cuda(cudaMalloc(&d_counts_ptrs, num_links * sizeof(uint32_t*)));
        check_cuda(cudaMalloc(&d_batches, num_links * sizeof(IoBatch)));
        check_cuda(cudaMemcpy(d_items_ptrs, d_items.data(), num_links * sizeof(IoRequest*), cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(d_counts_ptrs, d_counts.data(), num_links * sizeof(uint32_t*), cudaMemcpyHostToDevice));

        const int total_steps = warmup + samples;
        std::vector<int32_t> seed_keys(num_slots);
        std::iota(seed_keys.begin(), seed_keys.end(), 0);
        const int hot_span = std::max(keys_per_step, num_slots - int(reserve) - 1024);
        std::vector<int32_t> hot_pool(hot_span);
        std::iota(hot_pool.begin(), hot_pool.end(), num_slots - hot_span);
        std::mt19937_64 rng(20261221ULL);
        int next_cold = num_slots;
        std::vector<int32_t> host_trace(size_t(total_steps) * size_t(keys_per_step));
        for (int s = 0; s < total_steps; ++s) {
            const int nm = std::min(target_misses, keys_per_step);
            const int nh = keys_per_step - nm;
            for (int i = 0; i < nh; ++i) std::swap(hot_pool[i], hot_pool[i + rng() % (hot_pool.size() - i)]);
            int32_t* dst = &host_trace[size_t(s) * size_t(keys_per_step)];
            for (int i = 0; i < nh; ++i) dst[i] = hot_pool[i];
            for (int i = 0; i < nm; ++i) {
                int32_t ck = next_cold++;
                if (next_cold >= num_keys) next_cold = num_slots;
                dst[nh + i] = ck;
                hot_pool[rng() % hot_pool.size()] = ck;
            }
            std::shuffle(dst, dst + keys_per_step, rng);
        }
        int32_t* d_trace = nullptr;
        check_cuda(cudaMalloc(&d_trace, host_trace.size() * sizeof(int32_t)));
        check_cuda(cudaMemcpy(d_trace, host_trace.data(), host_trace.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<CapturedVerifySnapshot> verify_snaps;
        std::vector<uint8_t> hbm_snap_tmp(pool_bytes);

        auto capture_verify_e2e = [&](const char* name, int step) {
            std::vector<int32_t> hk(keys_per_step), hs(keys_per_step);
            std::vector<uint8_t> hm(keys_per_step);
            check_cuda(cudaMemcpy(hk.data(), d_active_keys, hk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(hs.data(), d_out_slots, hs.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(hm.data(), d_out_misses, hm.size(), cudaMemcpyDeviceToHost));
            std::vector<int32_t> m_slots;
            CapturedVerifySnapshot snap{};
            snap.sys_name = name;
            snap.step = step;
            std::unordered_set<int32_t> uniq;
            for (int i = 0; i < keys_per_step; ++i) {
                if (hs[i] < 0 || hs[i] >= num_slots || !uniq.insert(hs[i]).second)
                    throw std::runtime_error(std::string(name) + " invalid/duplicate HBM slot");
                if (hm[i]) {
                    uint32_t s = uint32_t(hk[i]) % uint32_t(num_links);
                    uint64_t blk = ((uint64_t(uint32_t(hk[i]) / uint32_t(num_links)) + 1ULL) * 2654435761ULL) & lba_mask;
                    m_slots.push_back(hs[i]);
                    snap.link_idx.push_back(s);
                    snap.blks.push_back(blk);
                }
            }
            std::vector<IoStatus> st(MFLASHKV_DEPTH);
            for (int k = 0; k < num_links; ++k) {
                uint32_t sc = 0;
                check_cuda(cudaMemcpy(&sc, d_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (sc > 0) {
                    check_cuda(cudaMemcpy(st.data(), d_results[k], sc * sizeof(IoStatus), cudaMemcpyDeviceToHost));
                    for (uint32_t j = 0; j < sc; ++j)
                        if (st[j].code != IoCode::Success)
                            throw std::runtime_error(std::string(name) + " IoStatus != Success");
                }
            }
            const size_t nm = m_slots.size();
            if (!nm) return;
            check_cuda(cudaMemcpy(hbm_snap_tmp.data(), d_hbm_pool, pool_bytes, cudaMemcpyDeviceToHost));
            snap.pages.resize(nm * kBlockBytes);
            for (size_t i = 0; i < nm; ++i) {
                std::memcpy(snap.pages.data() + i * kBlockBytes,
                            hbm_snap_tmp.data() + size_t(m_slots[i]) * kBlockBytes, kBlockBytes);
            }
            verify_snaps.push_back(std::move(snap));
        };

        if (header) {
            std::puts("label,system,links,ssd_io_p50_us,a2a_us,a2a_roce_kb,keys_per_step,avg_misses,gap_us,ref_l1_p50_us,ref_a2a_p50_us,side_plan_p50_us,side_issue_p50_us,side_finish_p50_us,a2a_with_kv_p50_us,post_a2a_stall_p50_us,exposed_p50_us,l1_e2e_p50_us,cpu_rdma_us,cpu_lru_us");
        }

        // PART 1: Official MFlashKV DOCA 3.4 GPUNetIO over REAL physical Solidigm NVMe SSDs + 200GbE RoCEv2
        {
            std::vector<std::unique_ptr<RealNvmeRdmaTarget>> targets;
            for (int k = 0; k < num_links; ++k) {
                auto t = std::make_unique<RealNvmeRdmaTarget>();
                t->prepare(target_hca, 1, gid_index, sock_path.c_str(), uint32_t(k));
                targets.push_back(std::move(t));
            }
            mflashkv::cuda::ContextOptions copt{};
            copt.gpu = gpu; copt.hca = init_hca.c_str(); copt.gid_index = gid_index; copt.port = 1; copt.rd_atomic = 16;
            mflashkv::cuda::IoContext* io_ctx = nullptr;
            if (mflashkv::cuda::create_context(copt, &io_ctx) != 0)
                throw std::runtime_error("Official DOCA create_context failed");
            mflashkv::cuda::IoBuffer io_buf{};
            if (mflashkv::cuda::register_buffer(io_ctx, d_hbm_pool, pool_bytes, &io_buf) != 0)
                throw std::runtime_error("Official DOCA register_buffer failed");
            const uint32_t doca_lkey = io_buf.view.lkey;

            std::vector<mflashkv::cuda::IoLink> olinks(num_links);
            std::vector<IoBatch> h_batches(num_links);
            for (int k = 0; k < num_links; ++k) {
                mflashkv::cuda::LinkOptions lopt{};
                lopt.ssd_id = uint32_t(k); lopt.endpoint = targets[k]->ep;
                mflashkv_endpoint peer{};
                if (mflashkv::cuda::prepare_link(io_ctx, lopt, &olinks[k], &peer) != 0)
                    throw std::runtime_error("Official prepare_link failed");
                targets[k]->connect_and_start(peer, target_core_base + k);
                if (mflashkv::cuda::activate_link(&olinks[k]) != 0)
                    throw std::runtime_error("Official activate_link failed");
                h_batches[k] = {olinks[k].device, {d_items[k], d_counts[k], MFLASHKV_DEPTH - 1}, d_results[k]};
            }
            check_cuda(cudaMemcpy(d_batches, h_batches.data(), num_links * sizeof(IoBatch), cudaMemcpyHostToDevice));

            struct OffSpec { const char* name; mflashkv::cuda::ReadPolicy pol; };
            for (size_t si = 0; si < 2; ++si) {
                OffSpec sp = (si == 0)
                    ? OffSpec{"Official_DOCA_Pipelined", mflashkv::cuda::ReadPolicy::Pipelined}
                    : OffSpec{"Official_DOCA_Fused",     mflashkv::cuda::ReadPolicy::Fused};
                check_cuda(cudaMemset(d_hbm_pool, uint8_t(0x11u + si * 0x22u), pool_bytes));
                reset_a2a_worker();

                mflashkv::cuda::PureLRU* pure_lru = nullptr;
                check_cuda(mflashkv::cuda::create_lru(&pure_lru, num_keys, num_slots), "create_lru");
                check_cuda(mflashkv::cuda::seed_lru(pure_lru, seed_keys.data(), num_slots), "seed_lru");

                cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
                check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));
                r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
                check_cuda(cudaEventRecord(ev_pre_moe_l2, main_stream));

                check_cuda(cudaStreamWaitEvent(sel_stream, ev_pre_moe_l2, 0));
                if (eff_indexer_us > 0) r8_idle_sm_comm_kernel<<<1, 32, 0, sel_stream>>>(eff_indexer_us * 1000ULL);
                r8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 0);
                check_cuda(mflashkv::cuda::access_lru(pure_lru, d_active_keys, d_key_count, keys_per_step,
                                                      d_out_slots, d_out_misses, nullptr, sel_stream), "access_lru");
                r8_zero_stripe_counts_kernel<<<1, 32, 0, sel_stream>>>(uint32_t(num_links), d_counts_ptrs);
                r8_pure_lru_emit_stripes_kernel<<<std::min(64, (keys_per_step + 255) / 256), 256, 0, sel_stream>>>(
                    d_active_keys, d_key_count, d_out_slots, d_out_misses,
                    d_hbm_pool, uint32_t(num_links), d_counts_ptrs, d_items_ptrs, lba_mask, doca_lkey);
                r8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 1);
                check_cuda(cudaEventRecord(ev_plan_done, sel_stream));

                enqueue_main_layers();

                check_cuda(cudaStreamWaitEvent(kv_stream, ev_plan_done, 0));
                if (eff_l2_moe_us > 0) check_cuda(cudaStreamWaitEvent(kv_stream, ev_l1_start, 0));
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 2);
                if (mflashkv::cuda::submit_batches(d_batches, uint32_t(num_links), kv_stream, Operation::Read) != 0)
                    throw std::runtime_error("Official submit failed");
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 3);

                check_cuda(cudaStreamWaitEvent(kv_stream, ev_pre_combine_l1, 0));
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 4);
                if (mflashkv::cuda::finish_batches(d_batches, uint32_t(num_links), kv_stream, sp.pol) != 0)
                    throw std::runtime_error("Official finish failed");
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 5);
                check_cuda(cudaEventRecord(ev_kv_ready, kv_stream));

                check_cuda(cudaStreamWaitEvent(main_stream, ev_kv_ready, 0));
                r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 4);
                check_cuda(cudaStreamEndCapture(main_stream, &graph));
                check_cuda(cudaGraphInstantiate(&exec, graph, 0));

                std::vector<double> sp_v, si_v, sf_v, a2a_v, post_v, exp_v, l1_v, ssd_v;
                uint64_t meas_m = 0;
                for (int step = 0; step < total_steps; ++step) {
                    check_cuda(cudaMemcpyAsync(d_active_keys, d_trace + size_t(step) * keys_per_step,
                                               size_t(keys_per_step) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream));
                    check_cuda(cudaGraphLaunch(exec, main_stream));
                    unsigned long long mt[5]{}, st[6]{};
                    check_cuda(cudaMemcpyAsync(mt, d_main_times, sizeof(mt), cudaMemcpyDeviceToHost, main_stream));
                    check_cuda(cudaMemcpyAsync(st, d_side_times, sizeof(st), cudaMemcpyDeviceToHost, main_stream));
                    check_cuda(cudaStreamSynchronize(main_stream));

                    if (step >= warmup) {
                        for (int k = 0; k < num_links; ++k) {
                            uint32_t sc = 0;
                            check_cuda(cudaMemcpy(&sc, d_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                            meas_m += sc;
                        }
                        uint64_t mx_ssd = 0;
                        for (int k = 0; k < num_links; ++k)
                            mx_ssd = std::max(mx_ssd, targets[k]->last_wave_ssd_ns.load(std::memory_order_acquire));
                        ssd_v.push_back(double(mx_ssd) / 1000.0);
                        sp_v.push_back(double(st[1] - st[0]) / 1000.0);
                        si_v.push_back(double(st[3] - st[2]) / 1000.0);
                        sf_v.push_back(double(st[5] - st[4]) / 1000.0);
                        a2a_v.push_back(double(mt[3] - mt[2]) / 1000.0);
                        post_v.push_back(double(mt[4] - mt[3]) / 1000.0);
                        l1_v.push_back(double(mt[4] - mt[1]) / 1000.0);
                        exp_v.push_back(std::max(0.0, double(mt[4] - mt[0]) / 1000.0 - ref_full_p50_us));
                    }
                    if (step == 0 || step + 1 == total_steps) capture_verify_e2e(sp.name, step);
                }
                cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
                (void)mflashkv::cuda::destroy_lru(pure_lru);

                std::printf("%s,%s,%d,%.2f,%llu,%zu,%d,%.1f,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,0.00,0.00\n",
                            label.c_str(), sp.name, num_links, pct(ssd_v, 50.0),
                            (unsigned long long)eff_a2a_us, a2a_roce_kb, keys_per_step,
                            double(meas_m) / double(samples), (unsigned long long)gap_us,
                            ref_l1_p50_us, ref_a2a_p50_us,
                            pct(sp_v, 50.0), pct(si_v, 50.0), pct(sf_v, 50.0),
                            pct(a2a_v, 50.0), pct(post_v, 50.0),
                            pct(exp_v, 50.0),
                            pct(l1_v, 50.0));
                std::fflush(stdout);
            }
            for (int k = 0; k < num_links; ++k) (void)mflashkv::cuda::close_link(&olinks[k]);
            (void)mflashkv::cuda::unregister_buffer(&io_buf);
            (void)mflashkv::cuda::close_context(&io_ctx);
            for (auto& t : targets) t->stop();
        }

        // PART 2: TandemKV (Ours — Zero GPU NIC/NVMe Driver + libibverbs) over REAL physical Solidigm NVMe SSDs
        {
            std::vector<std::unique_ptr<RealNvmeRdmaTarget>> targets;
            std::vector<RemoteRdmaLink> rdma_links(num_links);
            std::vector<CpuSpdkLinkContext> spdk_ctxs(num_links);

            RemoteRdmaOptions ropt{};
            ropt.hca_name = init_hca; ropt.port = 1; ropt.gid_index = gid_index; ropt.gpu = gpu; ropt.numa_node = numa;
            for (int k = 0; k < num_links; ++k) {
                auto t = std::make_unique<RealNvmeRdmaTarget>();
                t->prepare(target_hca, 1, gid_index, sock_path.c_str(), uint32_t(k));
                if (k == 0) rdma_links[k].open(t->ep, ropt);
                else rdma_links[k].open(t->ep, ropt, rdma_links[0].ctx, rdma_links[0].pd);
                t->connect_and_start(rdma_links[k].local_peer, target_core_base + k);
                targets.push_back(std::move(t));
            }
            std::vector<CpuSpdkLinkContext*> spdk_ptrs;
            std::vector<IoBatch> h_batches(num_links);
            for (int k = 0; k < num_links; ++k) {
                spdk_ctxs[k].init_remote(&rdma_links[k], numa);
                spdk_ptrs.push_back(&spdk_ctxs[k]);
                h_batches[k] = {spdk_ctxs[k].d_link, {d_items[k], d_counts[k], MFLASHKV_DEPTH - 1}, d_results[k]};
            }
            check_cuda(cudaMemcpy(d_batches, h_batches.data(), num_links * sizeof(IoBatch), cudaMemcpyHostToDevice));

            HbmRdmaRegistration hbm_reg{};
            const bool has_gpudirect = rdma_links[0].try_register_hbm(d_hbm_pool, pool_bytes, hbm_reg);

            CpuAsyncLruEngine lru;
            lru.init(num_keys, num_slots, reserve, keys_per_step, numa);

            struct OurSpec { const char* name; CpuFinishPolicy pol; uint32_t lkey; };
            std::vector<OurSpec> our_specs = {
                {"Ours_RDMA_Staged_Stream",   CpuFinishPolicy::Streaming, 0u},
                {"Ours_RDMA_Staged_AsyncTMA", CpuFinishPolicy::AsyncTma,  0u},
                {"Ours_RDMA_DirectHBM",       CpuFinishPolicy::DirectHbm, has_gpudirect ? hbm_reg.lkey : 0u},
            };

            for (size_t si = 0; si < our_specs.size(); ++si) {
                const auto& sp = our_specs[si];
                check_cuda(cudaMemset(d_hbm_pool, uint8_t(0x66u + si * 0x22u), pool_bytes));
                reset_a2a_worker();
                for (int k = 0; k < num_links; ++k) spdk_ctxs[k].reset_telemetry();
                lru.seed(seed_keys.data(), num_slots);
                lru.start_worker(lru_core);

                CpuSpdkWorkerPool spdk_pool;
                spdk_pool.start(spdk_ptrs, 1, {spdk_core}, sp.pol);

                cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
                check_cuda(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeThreadLocal));
                r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 0);
                check_cuda(cudaEventRecord(ev_pre_moe_l2, main_stream));

                check_cuda(cudaStreamWaitEvent(sel_stream, ev_pre_moe_l2, 0));
                if (eff_indexer_us > 0) r8_idle_sm_comm_kernel<<<1, 32, 0, sel_stream>>>(eff_indexer_us * 1000ULL);
                r8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 0);
                lru.enqueue_gpu_plan_critical(d_active_keys, d_key_count, d_out_slots, d_out_misses,
                                              d_hbm_pool, uint32_t(num_links), d_counts_ptrs, d_items_ptrs,
                                              lba_mask, sel_stream, sp.lkey);
                r8_mark_kernel<<<1, 1, 0, sel_stream>>>(d_side_times, 1);
                check_cuda(cudaEventRecord(ev_plan_done, sel_stream));

                enqueue_main_layers();

                check_cuda(cudaStreamWaitEvent(kv_stream, ev_plan_done, 0));
                if (eff_l2_moe_us > 0) check_cuda(cudaStreamWaitEvent(kv_stream, ev_l1_start, 0));
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 2);
                if (submit_batches(d_batches, uint32_t(num_links), kv_stream, Operation::Read, sp.pol) != 0)
                    throw std::runtime_error("Ours submit failed");
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 3);
                lru.enqueue_fork_async_log(d_key_count, kv_stream);

                check_cuda(cudaStreamWaitEvent(kv_stream, ev_pre_combine_l1, 0));
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 4);
                if (finish_batches(d_batches, uint32_t(num_links), kv_stream, sp.pol) != 0)
                    throw std::runtime_error("Ours finish failed");
                r8_mark_kernel<<<1, 1, 0, kv_stream>>>(d_side_times, 5);
                check_cuda(cudaEventRecord(ev_kv_ready, kv_stream));

                check_cuda(cudaStreamWaitEvent(main_stream, ev_kv_ready, 0));
                r8_mark_kernel<<<1, 1, 0, main_stream>>>(d_main_times, 4);
                lru.enqueue_join_async_log(main_stream);

                check_cuda(cudaStreamEndCapture(main_stream, &graph));
                check_cuda(cudaGraphInstantiate(&exec, graph, 0));

                std::vector<double> sp_v, si_v, sf_v, a2a_v, post_v, exp_v, l1_v, ssd_v;
                uint64_t meas_m = 0;
                for (int step = 0; step < total_steps; ++step) {
                    if (step == warmup) {
                        lru.reset_telemetry();
                        for (int k = 0; k < num_links; ++k) spdk_ctxs[k].reset_telemetry();
                    }
                    check_cuda(cudaMemcpyAsync(d_active_keys, d_trace + size_t(step) * keys_per_step,
                                               size_t(keys_per_step) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream));
                    check_cuda(cudaGraphLaunch(exec, main_stream));
                    unsigned long long mt[5]{}, st[6]{};
                    check_cuda(cudaMemcpyAsync(mt, d_main_times, sizeof(mt), cudaMemcpyDeviceToHost, main_stream));
                    check_cuda(cudaMemcpyAsync(st, d_side_times, sizeof(st), cudaMemcpyDeviceToHost, main_stream));
                    check_cuda(cudaStreamSynchronize(main_stream));

                    if (step >= warmup) {
                        for (int k = 0; k < num_links; ++k) {
                            uint32_t sc = 0;
                            check_cuda(cudaMemcpy(&sc, d_counts[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                            meas_m += sc;
                        }
                        uint64_t mx_ssd = 0;
                        for (int k = 0; k < num_links; ++k)
                            mx_ssd = std::max(mx_ssd, targets[k]->last_wave_ssd_ns.load(std::memory_order_acquire));
                        ssd_v.push_back(double(mx_ssd) / 1000.0);
                        sp_v.push_back(double(st[1] - st[0]) / 1000.0);
                        si_v.push_back(double(st[3] - st[2]) / 1000.0);
                        sf_v.push_back(double(st[5] - st[4]) / 1000.0);
                        a2a_v.push_back(double(mt[3] - mt[2]) / 1000.0);
                        post_v.push_back(double(mt[4] - mt[3]) / 1000.0);
                        l1_v.push_back(double(mt[4] - mt[1]) / 1000.0);
                        exp_v.push_back(std::max(0.0, double(mt[4] - mt[0]) / 1000.0 - ref_full_p50_us));
                    }
                    if (step == 0 || step + 1 == total_steps) capture_verify_e2e(sp.name, step);
                }
                cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
                spdk_pool.stop();
                lru.flush_and_stop();

                uint64_t waves = 0, rdma_ns = 0;
                for (int k = 0; k < num_links; ++k) {
                    waves += spdk_ctxs[k].total_waves;
                    rdma_ns += spdk_ctxs[k].sum_nvme_complete_ns;
                }
                const double avg_rdma_us = waves ? (double(rdma_ns) / double(waves) / 1000.0) : 0.0;

                std::printf("%s,%s,%d,%.2f,%llu,%zu,%d,%.1f,%llu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                            label.c_str(), sp.name, num_links, pct(ssd_v, 50.0),
                            (unsigned long long)eff_a2a_us, a2a_roce_kb, keys_per_step,
                            double(meas_m) / double(samples), (unsigned long long)gap_us,
                            ref_l1_p50_us, ref_a2a_p50_us,
                            pct(sp_v, 50.0), pct(si_v, 50.0), pct(sf_v, 50.0),
                            pct(a2a_v, 50.0), pct(post_v, 50.0),
                            pct(exp_v, 50.0),
                            pct(l1_v, 50.0),
                            avg_rdma_us, lru.avg_cpu_maint_us());
                std::fflush(stdout);
            }
            hbm_reg.unregister();
            lru.destroy();
            for (int k = 0; k < num_links; ++k) { spdk_ctxs[k].destroy(); rdma_links[k].close(); }
            for (auto& t : targets) t->stop();
        }

        // Bit-exact verification of every captured HBM snapshot against direct local reads of the REAL Solidigm SSDs!
        {
            std::vector<HostNvmeQueue> ref_qs(num_links);
            for (int k = 0; k < num_links; ++k) ref_qs[k].open(sock_path.c_str(), uint32_t(k));
            for (const auto& snap : verify_snaps) {
                std::vector<std::vector<uint64_t>> by_link_blks(num_links);
                std::vector<std::vector<size_t>> by_link_pos(num_links);
                for (size_t i = 0; i < snap.blks.size(); ++i) {
                    by_link_blks[snap.link_idx[i]].push_back(snap.blks[i]);
                    by_link_pos[snap.link_idx[i]].push_back(i);
                }
                for (int k = 0; k < num_links; ++k) {
                    if (by_link_blks[k].empty()) continue;
                    std::vector<uint8_t> ref_buf(by_link_blks[k].size() * kBlockBytes);
                    ref_qs[k].read_blocks_direct(by_link_blks[k].data(), uint32_t(by_link_blks[k].size()), ref_buf.data());
                    for (size_t j = 0; j < by_link_blks[k].size(); ++j) {
                        const size_t pos = by_link_pos[k][j];
                        if (std::memcmp(snap.pages.data() + pos * kBlockBytes,
                                        ref_buf.data() + j * kBlockBytes, kBlockBytes) != 0) {
                            throw std::runtime_error(snap.sys_name + " BIT-EXACT MISMATCH vs physical SSD step=" +
                                                     std::to_string(snap.step));
                        }
                    }
                }
            }
            for (int k = 0; k < num_links; ++k) ref_qs[k].close();
        }

        roce_a2a.stop();
        for (int k = 0; k < num_links; ++k) { cudaFree(d_items[k]); cudaFree(d_counts[k]); cudaFree(d_results[k]); }
        for (void* p : {(void*)d_trace, (void*)d_batches, (void*)d_counts_ptrs, (void*)d_items_ptrs,
                        (void*)d_main_times, (void*)d_side_times, (void*)d_out_misses, (void*)d_out_slots,
                        (void*)d_key_count, (void*)d_active_keys, (void*)d_sim_buf, (void*)d_hbm_pool})
            if (p) cudaFree(p);
        for (cudaEvent_t e : {ev_pre_moe_l2, ev_l1_start, ev_pre_combine_l1, ev_plan_done, ev_kv_ready})
            cudaEventDestroy(e);
        for (cudaStream_t s : {main_stream, sel_stream, kv_stream}) cudaStreamDestroy(s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
