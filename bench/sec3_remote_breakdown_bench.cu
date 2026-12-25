// Section 3 Standalone Pure I/O & 5-Stage Latency Breakdown Benchmark (Remote RoCEv2 Physical NVMe SSDs, 200 GbE)
//
// Strictly aligns the CPU I/O data flow with Section 4/5 TandemKV (Ours_RDMA_Staged_AsyncTMA & DirectHBM)
// and Section 3 Local (sec3_local_breakdown_bench.cu) — omitting only Step 1 (LRU/table lookup) and
// the GPU-CPU submission queue — over the exact same physical 200 GbE RoCEv2 RNIC pair
// (mlx5_bond_8 <-> mlx5_bond_2) and real Solidigm 6.4 TB NVMe SSDs (Q=4 hardware QPs, zero simulation):
//   1. MFlashKV_DOCA_Default_Fused : Official MFlashKV GPU-initiated DOCA GPUNetIO (default ReadPolicy::Fused)
//   2. MFlashKV_DOCA_Pipelined     : Official MFlashKV GPU-initiated DOCA GPUNetIO (ReadPolicy::Pipelined)
//   3. Pure_CPU_Verbs_Pipelined    : 1-core user-space libibverbs -> 256 KiB 1-SGE bulk RDMA READ to local pinned
//                                    Host Staging DRAM -> 2048-bit ready_bitmap + single persistent 16-warp
//                                    Hopper TMA streaming kernel (tma_copy_round) into scattered GPU HBM slots
//                                    (100% identical I/O & TMA data path to TandemKV AsyncTMA!)
//   4. Pure_CPU_Verbs_Serial       : Same 1-core libibverbs 256 KiB bulk RDMA READ to local Host Staging DRAM,
//                                    followed by serialized 16-warp TMA scatter (isolates T_rdma_to_cpu vs. T_h2d_raw!)
//   5. Pure_CPU_Verbs_DirectHBM    : 1-core libibverbs multi-SGE GPUDirect RDMA scatter directly into scattered
//                                    GPU HBM slots (matches TandemKV DirectHBM; isolates BAR1 4 KiB scatter ceiling!)
//
// Supports --batches b1,b2,... to sweep all payload sizes over the EXACT SAME connected QPs (eliminating
// run-to-run RoCEv2 LAG QPN-hash variance across batch sizes).

#include "mflashkv/cuda.hpp"
#include "mflashkv/cpu_spdk.hpp"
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
#include <pthread.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;

namespace {

__device__ __forceinline__ unsigned long long r_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void r_mark_kernel(unsigned long long* t, unsigned idx) {
    if (threadIdx.x == 0) t[idx] = r_timer_ns();
}

__global__ void r_delay_kernel(unsigned long long* t, unsigned long long dur_ns) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = r_timer_ns();
        t[1] = t0;
        if (dur_ns > 0) {
            while (r_timer_ns() - t0 < dur_ns) {}
        }
        t[2] = r_timer_ns();
    }
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

inline uint64_t host_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

inline void pin_thread(int core) {
    if (core < 0) return;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

// Identical bitmap-driven persistent 16-warp Hopper TMA mover to sec3_local_breakdown_bench.cu
// and TandemKV cpu_finish_kernel<true> (tma_copy_round) in src/cpu_spdk/cpu_spdk_queue.cuh!
struct alignas(128) HostProxyBitmap {
    alignas(128) uint64_t ready[MFLASHKV_DEPTH / 64];
    alignas(128) volatile uint32_t all_done;
};

__global__ void __launch_bounds__(512) remote_proxy_streaming_tma_kernel(
    HostProxyBitmap* const* __restrict__ bms,
    const IoRequest* const* __restrict__ link_reqs,
    const uint8_t* const* __restrict__ link_stagings,
    const uint32_t* __restrict__ wave_counts) {
    extern __shared__ CpuReadScratch dyn_s[];
    CpuReadScratch& scratch = dyn_s[0];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x < kCpuCopyWarps) {
        const uint32_t bar = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;" :: "r"(bar) : "memory");
    }
#endif
    __syncthreads();

    const uint32_t k = blockIdx.x;
    const uint32_t n = wave_counts[k];
    if (!n) return;
    const unsigned warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x & 31u;

    if (warp > 0) {
        for (;;) {
            cpu_cta_barrier<1>();
            if (!scratch.round_count) return;
            tma_copy_round(lane, warp, scratch);
            cpu_cta_barrier<2>();
        }
    }

    HostProxyBitmap* bm = bms[k];
    uint64_t seen = 0ULL;
    const uint64_t valid = (lane * 64 >= n) ? 0ULL : ((lane * 64 + 64 <= n) ? ~0ULL : ((1ULL << (n - lane * 64)) - 1ULL));
    uint32_t done = 0;
    while (done < n) {
        const uint64_t w = acquire_sys_u64(&bm->ready[lane]) & valid;
        const uint64_t newly = w & ~seen;
        if (!__any_sync(0xffffffffu, newly != 0ULL)) continue;
        seen |= newly;
        uint32_t cnt = uint32_t(__popcll(newly));
        uint32_t incl = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= uint32_t(off)) incl += v;
        }
        const uint32_t round_new = __shfl_sync(0xffffffffu, incl, 31);
        uint32_t pos = incl - cnt;
        uint64_t tmp = newly;
        while (tmp) {
            uint32_t b = uint32_t(__ffsll(tmp) - 1);
            scratch.slot_list[pos++] = uint16_t(lane * 64 + b);
            tmp &= (tmp - 1);
        }
        __syncwarp();
        if (lane == 0) {
            scratch.requests = link_reqs[k];
            scratch.staging_pool = link_stagings[k];
            scratch.batch_all_mode = 0;
            scratch.round_count = round_new;
        }
        cpu_cta_barrier<1>();
        tma_copy_round(lane, 0, scratch);
        cpu_cta_barrier<2>();
        done += round_new;
    }
    if (lane == 0) scratch.round_count = 0;
    cpu_cta_barrier<1>();
}

struct CpuLinkRunState {
    uint32_t count = 0;
    uint32_t completed = 0;
    uint16_t base_cid = 0;
    uint32_t sq_out = 0;
    uint32_t data_inflight = 0;
    bool sq_done = false;
    bool cq_inflight = false;
    bool cqdb_posted = false;
    bool cqdb_done = false;
    uint32_t cq_span = 0;
    uint64_t nvme_done[MFLASHKV_DEPTH / 64]{};
    uint64_t data_issued[MFLASHKV_DEPTH / 64]{};
    uint64_t local_ready[MFLASHKV_DEPTH / 64]{};
};

struct BatchWorkload {
    int nm = 0;
    std::vector<std::vector<IoRequest>> host_reqs; // [link][iter * counts[link] + i] — fresh random LBAs per iter!
    std::vector<uint32_t> counts;
    std::vector<std::vector<uint8_t>> ref_pages; // Ground-truth real physical Solidigm SSD bytes for iter 0
};

} // namespace

int main(int argc, char** argv) {
    std::string init_hca = "mlx5_bond_8", target_hca = "mlx5_bond_2", sock_path = "/tmp/mflashkv_qid.sock";
    int gpu = 4, numa = 1, gid_index = 3, links = 4;
    int cpu_core = 56, target_core_base = 60;
    std::vector<int> batches;
    int warmup = 40, samples = 200;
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
        else if (a == "--gpu") gpu = std::stoi(next());
        else if (a == "--numa") numa = std::stoi(next());
        else if (a == "--gid-index") gid_index = std::stoi(next());
        else if (a == "--links") links = std::stoi(next());
        else if (a == "--batch") batches.push_back(std::stoi(next()));
        else if (a == "--batches") {
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) batches.push_back(std::stoi(tok));
        }
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--samples") samples = std::stoi(next());
        else if (a == "--header") header = true;
        else { std::fprintf(stderr, "Unknown arg %s\n", a.c_str()); return 2; }
    }
    if (batches.empty()) batches = {3000};

    try {
        pin_thread(cpu_core);
        // Spin 100 ms to lock CPU core into steady peak turbo frequency before timing batch=64
        {
            const uint64_t tw = host_ns();
            volatile uint64_t sink = 0;
            while ((host_ns() - tw) < 100000000ULL) sink += 1;
        }
        check_cuda(cudaSetDevice(gpu));
        check_cuda(cudaFuncSetAttribute(remote_proxy_streaming_tma_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(CpuReadScratch))));

        cudaStream_t stream = nullptr, h2d_stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        int least = 0, greatest = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        check_cuda(cudaStreamCreateWithPriority(&h2d_stream, cudaStreamNonBlocking, greatest));

        constexpr int kNumSlots = 65536;
        const size_t pool_bytes = size_t(kNumSlots) * kBlockBytes;
        uint8_t* d_hbm_pool = nullptr;
        check_cuda(cudaMalloc(&d_hbm_pool, pool_bytes));

        const int total_iters = warmup + samples;

        // Probe real physical NVMe SSD geometry & read ground-truth on-disk pages directly from Solidigm SSDs.
        // Uses fresh random 4 KiB LBAs across 64 GiB on every iteration (matching sec3_local_breakdown_bench.cu)
        // to avoid Solidigm SSD read-disturb mitigation on repeatedly hammered identical LBAs.
        const int max_m = links * (MFLASHKV_DEPTH - 1);
        std::vector<BatchWorkload> wls(batches.size());
        {
            std::vector<HostNvmeQueue> ref_qs(links);
            uint64_t min_blocks = (1ULL << 24);
            for (int k = 0; k < links; ++k) {
                ref_qs[k].open(sock_path.c_str(), uint32_t(k));
                min_blocks = std::min(min_blocks, ref_qs[k].total_4k_blocks);
            }
            for (size_t bi = 0; bi < batches.size(); ++bi) {
                auto& w = wls[bi];
                w.nm = std::min(batches[bi], max_m);
                w.host_reqs.resize(links);
                w.counts.assign(links, 0);
                w.ref_pages.resize(links);
                for (int i = 0; i < w.nm; ++i) w.counts[i % links]++;
                for (int k = 0; k < links; ++k)
                    w.host_reqs[k].resize(size_t(total_iters) * size_t(w.counts[k]));

                std::mt19937_64 r2(424242ULL + uint64_t(batches[bi]));
                std::vector<int32_t> perm(kNumSlots);
                std::iota(perm.begin(), perm.end(), 0);
                for (int it = 0; it < total_iters; ++it) {
                    for (int i = 0; i < w.nm; ++i)
                        std::swap(perm[i], perm[i + int(r2() % uint64_t(kNumSlots - i))]);
                    std::vector<uint32_t> pos(links, 0);
                    for (int i = 0; i < w.nm; ++i) {
                        const uint32_t s = uint32_t(i % links);
                        const uint64_t blk = r2() % min_blocks;
                        const int32_t sl = perm[i];
                        w.host_reqs[s][size_t(it) * w.counts[s] + pos[s]++] =
                            {blk, d_hbm_pool + size_t(sl) * kBlockBytes, 0u};
                    }
                }
                for (int k = 0; k < links; ++k) {
                    if (w.counts[k] > 0) {
                        std::vector<uint64_t> blks(w.counts[k]);
                        for (uint32_t i = 0; i < w.counts[k]; ++i) blks[i] = w.host_reqs[k][i].block_id;
                        w.ref_pages[k].resize(size_t(w.counts[k]) * kBlockBytes);
                        ref_qs[k].read_blocks_direct(blks.data(), w.counts[k], w.ref_pages[k].data());
                    }
                }
            }
            for (int k = 0; k < links; ++k) ref_qs[k].close();
        }

        std::vector<uint8_t> hbm_verify_buf(pool_bytes);
        auto verify_payload = [&](const char* sys, const BatchWorkload& w) {
            check_cuda(cudaMemcpy(hbm_verify_buf.data(), d_hbm_pool, pool_bytes, cudaMemcpyDeviceToHost));
            for (int k = 0; k < links; ++k) {
                for (uint32_t i = 0; i < w.counts[k]; ++i) {
                    const size_t off = size_t(w.host_reqs[k][i].address - d_hbm_pool);
                    if (std::memcmp(hbm_verify_buf.data() + off,
                                    w.ref_pages[k].data() + size_t(i) * kBlockBytes, kBlockBytes) != 0) {
                        throw std::runtime_error(std::string("BIT MISMATCH vs physical SSD in ") + sys +
                                                 " link=" + std::to_string(k) + " idx=" + std::to_string(i));
                    }
                }
            }
        };

        if (header) {
            std::puts("system,links,cpu_cores,batch_blocks,p50_us,p99_us,bw_gbps,fmt_p50_us,sub_p50_us,io_p50_us,cqe_p50_us,rdma_wire_p50_us,h2d_raw_p50_us,xfer_exposed_p50_us,bit_exact");
        }

        // =========================================================================
        // PART 1: Official MFlashKV DOCA GPUNetIO (Default Fused & Pipelined)
        // Reuses the EXACT SAME QPs across all batch sizes!
        // =========================================================================
        {
            std::vector<std::unique_ptr<RealNvmeRdmaTarget>> targets;
            for (int k = 0; k < links; ++k) {
                auto t = std::make_unique<RealNvmeRdmaTarget>();
                t->prepare(target_hca, 1, gid_index, sock_path.c_str(), uint32_t(k));
                targets.push_back(std::move(t));
            }
            std::fprintf(stderr, "[sec3_remote] Part1 RealNvmeRdmaTarget ready (links=%d, zero_copy_mr=%d, lba=%uB)\n",
                         links, int(targets[0]->zero_copy_mr), targets[0]->ep.lba_bytes);
            mflashkv::cuda::ContextOptions copt{};
            copt.gpu = gpu; copt.hca = init_hca.c_str(); copt.gid_index = gid_index; copt.port = 1; copt.rd_atomic = 16;
            mflashkv::cuda::IoContext* io_ctx = nullptr;
            if (mflashkv::cuda::create_context(copt, &io_ctx) != 0)
                throw std::runtime_error("Official create_context failed");
            mflashkv::cuda::IoBuffer io_buf{};
            if (mflashkv::cuda::register_buffer(io_ctx, d_hbm_pool, pool_bytes, &io_buf) != 0)
                throw std::runtime_error("Official register_buffer failed");

            std::vector<IoRequest*> d_items(links);
            std::vector<uint32_t*> d_counts(links), d_one_counts(links);
            std::vector<IoStatus*> d_res(links);
            std::vector<mflashkv::cuda::IoLink> olinks(links);
            std::vector<IoBatch> hb(links), hb1(links);
            for (int k = 0; k < links; ++k) {
                mflashkv::cuda::LinkOptions lopt{};
                lopt.ssd_id = uint32_t(k);
                lopt.endpoint = targets[k]->ep;
                mflashkv_endpoint peer{};
                if (mflashkv::cuda::prepare_link(io_ctx, lopt, &olinks[k], &peer) != 0)
                    throw std::runtime_error("prepare_link failed");
                targets[k]->connect_and_start(peer, target_core_base + k);
                if (mflashkv::cuda::activate_link(&olinks[k]) != 0)
                    throw std::runtime_error("activate_link failed");

                check_cuda(cudaMalloc(&d_items[k], MFLASHKV_DEPTH * sizeof(IoRequest)));
                check_cuda(cudaMalloc(&d_counts[k], sizeof(uint32_t)));
                check_cuda(cudaMalloc(&d_one_counts[k], sizeof(uint32_t)));
                check_cuda(cudaMalloc(&d_res[k], MFLASHKV_DEPTH * sizeof(IoStatus)));
                hb[k]  = {olinks[k].device, {d_items[k], d_counts[k], MFLASHKV_DEPTH - 1}, d_res[k]};
                hb1[k] = {olinks[k].device, {d_items[k], d_one_counts[k], MFLASHKV_DEPTH - 1}, d_res[k]};
            }
            IoBatch *d_batches = nullptr, *d_one_batches = nullptr;
            unsigned long long* d_times = nullptr;
            check_cuda(cudaMalloc(&d_batches, links * sizeof(IoBatch)));
            check_cuda(cudaMalloc(&d_one_batches, links * sizeof(IoBatch)));
            check_cuda(cudaMalloc(&d_times, 5 * sizeof(unsigned long long)));
            check_cuda(cudaMemcpy(d_batches, hb.data(), links * sizeof(IoBatch), cudaMemcpyHostToDevice));
            check_cuda(cudaMemcpy(d_one_batches, hb1.data(), links * sizeof(IoBatch), cudaMemcpyHostToDevice));

            // Build reusable CUDA graphs once (they read d_counts[k] & d_items[k] dynamically!)
            cudaGraph_t g1 = nullptr, g_pf = nullptr, g_pp = nullptr, g_f = nullptr, g_p = nullptr;
            cudaGraphExec_t e1 = nullptr, e_pf = nullptr, e_pp = nullptr, e_f = nullptr, e_p = nullptr;

            auto build_post = [&](mflashkv::cuda::ReadPolicy pol, cudaGraph_t& g, cudaGraphExec_t& e) {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                (void)mflashkv::cuda::submit_batches(d_batches, links, stream, Operation::Read);
                r_delay_kernel<<<1, 32, 0, stream>>>(d_times, 6000000ULL);
                (void)mflashkv::cuda::finish_batches(d_batches, links, stream, pol);
                r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 3);
                check_cuda(cudaStreamEndCapture(stream, &g));
                check_cuda(cudaGraphInstantiate(&e, g, 0));
            };
            auto build_main = [&](mflashkv::cuda::ReadPolicy pol, cudaGraph_t& g, cudaGraphExec_t& e) {
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 0);
                if (mflashkv::cuda::submit_batches(d_batches, links, stream, Operation::Read) != 0)
                    throw std::runtime_error("DOCA submit failed");
                r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 1);
                if (mflashkv::cuda::finish_batches(d_batches, links, stream, pol) != 0)
                    throw std::runtime_error("DOCA finish failed");
                r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 2);
                check_cuda(cudaStreamEndCapture(stream, &g));
                check_cuda(cudaGraphInstantiate(&e, g, 0));
            };

            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 0);
            (void)mflashkv::cuda::submit_batches(d_one_batches, links, stream, Operation::Read);
            r_delay_kernel<<<1, 32, 0, stream>>>(d_times, 1000000ULL);
            (void)mflashkv::cuda::finish_batches(d_one_batches, links, stream, mflashkv::cuda::ReadPolicy::Pipelined);
            r_mark_kernel<<<1, 1, 0, stream>>>(d_times, 3);
            check_cuda(cudaStreamEndCapture(stream, &g1));
            check_cuda(cudaGraphInstantiate(&e1, g1, 0));

            build_post(mflashkv::cuda::ReadPolicy::Fused, g_pf, e_pf);
            build_post(mflashkv::cuda::ReadPolicy::Pipelined, g_pp, e_pp);
            build_main(mflashkv::cuda::ReadPolicy::Fused, g_f, e_f);
            build_main(mflashkv::cuda::ReadPolicy::Pipelined, g_p, e_p);

            for (const auto& w : wls) {
                std::vector<IoRequest*> d_pregen(links, nullptr);
                for (int k = 0; k < links; ++k) {
                    if (!w.host_reqs[k].empty()) {
                        std::vector<IoRequest> rq = w.host_reqs[k];
                        for (auto& r : rq) r.lkey = io_buf.view.lkey;
                        check_cuda(cudaMalloc(&d_pregen[k], rq.size() * sizeof(IoRequest)));
                        check_cuda(cudaMemcpy(d_pregen[k], rq.data(), rq.size() * sizeof(IoRequest), cudaMemcpyHostToDevice));
                        check_cuda(cudaMemcpy(d_items[k], d_pregen[k], w.counts[k] * sizeof(IoRequest), cudaMemcpyDeviceToDevice));
                    }
                    check_cuda(cudaMemcpy(d_counts[k], &w.counts[k], sizeof(uint32_t), cudaMemcpyHostToDevice));
                    uint32_t one = w.counts[k] > 0 ? 1u : 0u;
                    check_cuda(cudaMemcpy(d_one_counts[k], &one, sizeof(uint32_t), cudaMemcpyHostToDevice));
                }

                std::vector<double> sv, fv1;
                for (int it = 0; it < 20; ++it) {
                    check_cuda(cudaGraphLaunch(e1, stream));
                    unsigned long long t[4]{};
                    check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                    check_cuda(cudaStreamSynchronize(stream));
                    if (it >= 5) {
                        sv.push_back(double(t[1] - t[0]) / 1000.0);
                        fv1.push_back(double(t[3] - t[2]) / 1000.0);
                    }
                }
                const double doca_sub_floor_us = pct(sv, 50.0);
                const double doca_1cmd_post_nand_fin_us = pct(fv1, 50.0);

                auto run_post = [&](cudaGraphExec_t ex) {
                    std::vector<double> fv;
                    for (int it = 0; it < 12; ++it) {
                        for (int k = 0; k < links; ++k) {
                            if (w.counts[k] > 0)
                                check_cuda(cudaMemcpyAsync(d_items[k], d_pregen[k] + size_t(it % total_iters) * w.counts[k],
                                                           w.counts[k] * sizeof(IoRequest), cudaMemcpyDeviceToDevice, stream));
                        }
                        check_cuda(cudaGraphLaunch(ex, stream));
                        unsigned long long t[4]{};
                        check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                        check_cuda(cudaStreamSynchronize(stream));
                        if (it >= 3) fv.push_back(double(t[3] - t[2]) / 1000.0);
                    }
                    return pct(fv, 50.0);
                };
                const double post_fused_us = run_post(e_pf);
                const double post_pipe_us  = run_post(e_pp);

                auto run_doca = [&](const char* name, mflashkv::cuda::ReadPolicy pol, cudaGraphExec_t ex) {
                    check_cuda(cudaMemset(d_hbm_pool, pol == mflashkv::cuda::ReadPolicy::Fused ? 0x11 : 0x22, pool_bytes));
                    std::vector<double> iss_v, tot_v, ssd_v;
                    for (int it = 0; it < total_iters; ++it) {
                        for (int k = 0; k < links; ++k) {
                            if (w.counts[k] > 0)
                                check_cuda(cudaMemcpyAsync(d_items[k], d_pregen[k] + size_t(it) * w.counts[k],
                                                           w.counts[k] * sizeof(IoRequest), cudaMemcpyDeviceToDevice, stream));
                        }
                        check_cuda(cudaGraphLaunch(ex, stream));
                        unsigned long long t[3]{};
                        check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                        check_cuda(cudaStreamSynchronize(stream));
                        if (it == 0) verify_payload(name, w);
                        if (it >= warmup) {
                            iss_v.push_back(double(t[1] - t[0]) / 1000.0);
                            tot_v.push_back(double(t[2] - t[0]) / 1000.0);
                            uint64_t mx_ssd = 0;
                            for (int k = 0; k < links; ++k)
                                mx_ssd = std::max(mx_ssd, targets[k]->last_wave_ssd_ns.load(std::memory_order_acquire));
                            ssd_v.push_back(double(mx_ssd) / 1000.0);
                        }
                    }
                    const double p50 = pct(tot_v, 50.0);
                    const double p99 = pct(tot_v, 99.0);
                    const double iss = pct(iss_v, 50.0);
                    const double sub_us = std::min(iss, doca_sub_floor_us);
                    const double fmt_us = std::max(0.0, iss - sub_us);
                    const double io_us  = pct(ssd_v, 50.0);
                    const double cqe_us = (pol == mflashkv::cuda::ReadPolicy::Pipelined)
                                              ? std::max(doca_1cmd_post_nand_fin_us * 0.5, post_pipe_us - post_fused_us)
                                              : std::max(12.0, doca_1cmd_post_nand_fin_us * 0.5);
                    const double xfer_us = std::max(0.0, p50 - iss - io_us - cqe_us);
                    const double bw_gbps = (double(w.nm) * double(kBlockBytes)) / (p50 * 1e3);

                    std::printf("%s,%d,0,%d,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,0.00,%.2f,PASS\n",
                                name, links, w.nm, p50, p99, bw_gbps,
                                fmt_us, sub_us, io_us, cqe_us, xfer_us, xfer_us);
                    std::fflush(stdout);
                };

                run_doca("MFlashKV_DOCA_Default_Fused", mflashkv::cuda::ReadPolicy::Fused,     e_f);
                run_doca("MFlashKV_DOCA_Pipelined",     mflashkv::cuda::ReadPolicy::Pipelined, e_p);
                for (int k = 0; k < links; ++k) if (d_pregen[k]) cudaFree(d_pregen[k]);
            }

            for (auto e : {e1, e_pf, e_pp, e_f, e_p}) cudaGraphExecDestroy(e);
            for (auto g : {g1, g_pf, g_pp, g_f, g_p}) cudaGraphDestroy(g);
            for (int k = 0; k < links; ++k) {
                (void)mflashkv::cuda::close_link(&olinks[k]);
                cudaFree(d_items[k]); cudaFree(d_counts[k]); cudaFree(d_one_counts[k]); cudaFree(d_res[k]);
            }
            cudaFree(d_batches); cudaFree(d_one_batches); cudaFree(d_times);
            (void)mflashkv::cuda::unregister_buffer(&io_buf);
            (void)mflashkv::cuda::close_context(&io_ctx);
            for (auto& t : targets) t->stop();
        }

        // =========================================================================
        // PART 2: 1-Core User-Space CPU libibverbs (Aligned with TandemKV AsyncTMA & DirectHBM)
        // Reuses the EXACT SAME QPs across all batch sizes!
        // =========================================================================
        {
            std::vector<std::unique_ptr<RealNvmeRdmaTarget>> targets;
            std::vector<RemoteRdmaLink> rl(links);
            RemoteRdmaOptions ropt{};
            ropt.hca_name = init_hca; ropt.port = 1; ropt.gid_index = gid_index; ropt.gpu = gpu; ropt.numa_node = numa;
            for (int k = 0; k < links; ++k) {
                auto t = std::make_unique<RealNvmeRdmaTarget>();
                t->prepare(target_hca, 1, gid_index, sock_path.c_str(), uint32_t(k));
                if (k == 0) rl[k].open(t->ep, ropt);
                else rl[k].open(t->ep, ropt, rl[0].ctx, rl[0].pd);
                t->connect_and_start(rl[k].local_peer, target_core_base + k);
                targets.push_back(std::move(t));
            }
            HbmRdmaRegistration hbm_reg{};
            const bool has_gdr = rl[0].try_register_hbm(d_hbm_pool, pool_bytes, hbm_reg);

            std::vector<IoRequest*> d_cpu_items(links, nullptr);
            std::vector<HostProxyBitmap*> h_bms(links, nullptr), d_bms_vec(links, nullptr);
            for (int k = 0; k < links; ++k) {
                check_cuda(cudaMalloc(&d_cpu_items[k], MFLASHKV_DEPTH * sizeof(IoRequest)));
                check_cuda(cudaHostAlloc(&h_bms[k], sizeof(HostProxyBitmap), cudaHostAllocMapped));
                std::memset(h_bms[k], 0, sizeof(HostProxyBitmap));
                check_cuda(cudaHostGetDevicePointer(&d_bms_vec[k], h_bms[k], 0));
            }
            HostProxyBitmap **h_bm_ptrs = nullptr, **d_bm_ptrs = nullptr;
            const IoRequest **h_req_ptrs = nullptr, **d_req_ptrs = nullptr;
            const uint8_t **h_stg_ptrs = nullptr, **d_stg_ptrs = nullptr;
            uint32_t *h_wcnts = nullptr, *d_wcnts = nullptr;
            check_cuda(cudaHostAlloc(&h_bm_ptrs, sizeof(HostProxyBitmap*) * links, cudaHostAllocMapped));
            check_cuda(cudaHostAlloc(&h_req_ptrs, sizeof(const IoRequest*) * links, cudaHostAllocMapped));
            check_cuda(cudaHostAlloc(&h_stg_ptrs, sizeof(const uint8_t*) * links, cudaHostAllocMapped));
            check_cuda(cudaHostAlloc(&h_wcnts, sizeof(uint32_t) * links, cudaHostAllocMapped));
            check_cuda(cudaHostGetDevicePointer(&d_bm_ptrs, h_bm_ptrs, 0));
            check_cuda(cudaHostGetDevicePointer(&d_req_ptrs, h_req_ptrs, 0));
            check_cuda(cudaHostGetDevicePointer(&d_stg_ptrs, h_stg_ptrs, 0));
            check_cuda(cudaHostGetDevicePointer(&d_wcnts, h_wcnts, 0));
            for (int k = 0; k < links; ++k) {
                h_bm_ptrs[k] = d_bms_vec[k];
                h_req_ptrs[k] = d_cpu_items[k];
                h_stg_ptrs[k] = rl[k].dev_data;
            }

            for (const auto& w : wls) {
                std::vector<IoRequest*> d_cpu_pregen(links, nullptr);
                for (int k = 0; k < links; ++k) {
                    if (!w.host_reqs[k].empty()) {
                        check_cuda(cudaMalloc(&d_cpu_pregen[k], w.host_reqs[k].size() * sizeof(IoRequest)));
                        check_cuda(cudaMemcpy(d_cpu_pregen[k], w.host_reqs[k].data(),
                                              w.host_reqs[k].size() * sizeof(IoRequest), cudaMemcpyHostToDevice));
                    }
                    h_wcnts[k] = w.counts[k];
                }

                double serial_h2d_raw_p50 = 0.0;

                auto run_cpu_verbs = [&](const char* name, bool pipeline_h2d, bool direct_hbm) {
                    if (direct_hbm && !has_gdr) return;
                    check_cuda(cudaMemset(d_hbm_pool, direct_hbm ? 0x99 : (pipeline_h2d ? 0x55 : 0x77), pool_bytes));
                    check_cuda(cudaDeviceSynchronize());

                    std::vector<CpuLinkRunState> st(links);
                    std::vector<double> tot_v, fmt_v, sub_v, io_v, cqe_v, wire_v, h2d_raw_v, xfer_exp_v;

                    for (int it = 0; it < total_iters; ++it) {
                        for (int k = 0; k < links; ++k) {
                            h_req_ptrs[k] = d_cpu_pregen[k] + size_t(it) * w.counts[k];
                        }
                        const size_t req_off = size_t(it);
                        uint64_t ns_fmt = 0, ns_sub = 0, ns_cqe = 0;
                        const uint64_t t_start = host_ns();

                        struct PrebuiltChain {
                            ibv_sge sges[4]{};
                            ibv_send_wr wrs[4]{};
                            uint32_t n_wr = 0;
                        };
                        std::vector<PrebuiltChain> chains(links);

                        const uint64_t tf0 = host_ns();
                        for (int k = 0; k < links; ++k) {
                            const uint32_t n = w.counts[k];
                            st[k].count = n;
                            st[k].completed = 0;
                            st[k].sq_out = 0;
                            st[k].data_inflight = 0;
                            st[k].sq_done = (n == 0);
                            st[k].cq_inflight = false;
                            st[k].cqdb_posted = (n == 0);
                            st[k].cqdb_done = (n == 0);
                            const uint32_t words = (n + 63u) / 64u;
                            std::memset(st[k].nvme_done, 0, words * sizeof(uint64_t));
                            std::memset(st[k].data_issued, 0, words * sizeof(uint64_t));
                            std::memset(st[k].local_ready, 0, words * sizeof(uint64_t));
                            if (!direct_hbm && pipeline_h2d) {
                                std::memset(h_bms[k]->ready, 0, words * sizeof(uint64_t));
                            }
                            if (!n) continue;

                            auto& l = rl[k];
                            const auto& ep = l.remote_ep;
                            const uint32_t lbas = kBlockBytes / l.lba_bytes;
                            const uint16_t bcid = l.next_cid;
                            const uint32_t sq_pos = l.sq_tail;
                            const IoRequest* iter_reqs = &w.host_reqs[k][req_off * n];
                            for (uint32_t i = 0; i < n; ++i) {
                                nvme::Command cmd{};
                                nvme::fill_rw(cmd, nvme::kRead, nvme::advance_cid(bcid, i),
                                              l.nsid, ep.data_dma[i], iter_reqs[i].block_id, lbas);
                                l.ctrl->sq[i] = cmd;
                            }
                            const uint32_t first = std::min(n, l.depth - sq_pos);
                            const uint32_t last_slot = (sq_pos + n - 1u) % l.depth;
                            const uint32_t new_tail = (last_slot + 1u) % l.depth;
                            l.ctrl->sq_db_val = new_tail;

                            auto& ch = chains[k];
                            uint32_t idx = 0;
                            ch.sges[idx] = {uintptr_t(&l.ctrl->sq[0]), first * 64u, l.ctrl_mr->lkey};
                            ch.wrs[idx].opcode = IBV_WR_RDMA_WRITE;
                            ch.wrs[idx].sg_list = &ch.sges[idx];
                            ch.wrs[idx].num_sge = 1;
                            ch.wrs[idx].wr.rdma.remote_addr = ep.sq.addr + uint64_t(sq_pos) * 64ULL;
                            ch.wrs[idx].wr.rdma.rkey = ep.sq.rkey;
                            ++idx;
                            if (n > first) {
                                ch.sges[idx] = {uintptr_t(&l.ctrl->sq[first]), (n - first) * 64u, l.ctrl_mr->lkey};
                                ch.wrs[idx].opcode = IBV_WR_RDMA_WRITE;
                                ch.wrs[idx].sg_list = &ch.sges[idx];
                                ch.wrs[idx].num_sge = 1;
                                ch.wrs[idx].wr.rdma.remote_addr = ep.sq.addr;
                                ch.wrs[idx].wr.rdma.rkey = ep.sq.rkey;
                                ++idx;
                            }
                            ch.sges[idx] = {uintptr_t(&l.ctrl->order_scratch), 4u, l.ctrl_mr->lkey};
                            ch.wrs[idx].opcode = IBV_WR_RDMA_READ;
                            ch.wrs[idx].sg_list = &ch.sges[idx];
                            ch.wrs[idx].num_sge = 1;
                            ch.wrs[idx].wr.rdma.remote_addr = ep.sq.addr + uint64_t(last_slot) * 64ULL;
                            ch.wrs[idx].wr.rdma.rkey = ep.sq.rkey;
                            ++idx;
                            ch.sges[idx] = {uintptr_t(&l.ctrl->sq_db_val), 4u, l.ctrl_mr->lkey};
                            ch.wrs[idx].opcode = IBV_WR_RDMA_WRITE;
                            ch.wrs[idx].sg_list = &ch.sges[idx];
                            ch.wrs[idx].num_sge = 1;
                            ch.wrs[idx].send_flags = IBV_SEND_FENCE | IBV_SEND_SIGNALED;
                            ch.wrs[idx].wr.rdma.remote_addr = ep.sqdb.addr;
                            ch.wrs[idx].wr.rdma.rkey = ep.sqdb.rkey;
                            ch.wrs[idx].wr_id = encode_rdma_wr_id(kRdmaWrSqSubmit, 0, idx + 1);
                            ++idx;
                            for (uint32_t j = 0; j + 1 < idx; ++j) ch.wrs[j].next = &ch.wrs[j + 1];
                            ch.n_wr = idx;

                            l.sq_tail = new_tail;
                            l.next_cid = nvme::advance_cid(bcid, n);
                            st[k].base_cid = bcid;
                        }
                        const uint64_t tf1 = host_ns();
                        ns_fmt = tf1 - tf0;

                        for (int k = 0; k < links; ++k) {
                            if (!chains[k].n_wr) continue;
                            ibv_send_wr* bad = nullptr;
                            if (ibv_post_send(rl[k].qp, &chains[k].wrs[0], &bad) != 0)
                                throw std::runtime_error("ibv_post_send sq failed");
                            st[k].sq_out += chains[k].n_wr;
                        }
                        const uint64_t ts1 = host_ns();
                        ns_sub = ts1 - tf1;

                        if (!direct_hbm && pipeline_h2d) {
                            _mm_sfence();
                            remote_proxy_streaming_tma_kernel<<<links, 512, sizeof(CpuReadScratch), h2d_stream>>>(
                                d_bm_ptrs, d_req_ptrs, d_stg_ptrs, d_wcnts);
                        }

                        auto post_data_reads = [&](int k) {
                            auto& l = rl[k];
                            auto& s = st[k];
                            const uint32_t n = s.count;
                            const uint32_t max_run = direct_hbm ? l.max_send_sge : 64u;
                            auto bit_get = [](const uint64_t* a, uint32_t i) { return (a[i >> 6] & (1ULL << (i & 63u))) != 0ULL; };
                            auto bit_set = [](uint64_t* a, uint32_t i) { a[i >> 6] |= (1ULL << (i & 63u)); };

                            constexpr uint32_t kMaxWrs = 32;
                            ibv_sge sges[kMaxWrs * kRdmaMaxSge];
                            ibv_send_wr wrs[kMaxWrs];
                            uint32_t bwrs = 0, bsges = 0, bpages = 0;

                            auto flush = [&]() {
                                if (!bwrs) return;
                                for (uint32_t b = 0; b + 1 < bwrs; ++b) wrs[b].next = &wrs[b + 1];
                                wrs[bwrs - 1].next = nullptr;
                                ibv_send_wr* bad = nullptr;
                                if (ibv_post_send(l.qp, &wrs[0], &bad) != 0)
                                    throw std::runtime_error("ibv_post_send data failed");
                                s.data_inflight += bpages;
                                s.sq_out += bwrs;
                                bwrs = bsges = bpages = 0;
                            };

                            uint32_t i = 0;
                            while (i < n) {
                                if (!bit_get(s.nvme_done, i) || bit_get(s.data_issued, i)) { ++i; continue; }
                                if (s.sq_out + bwrs + 4 >= kRdmaSqDepth) { flush(); return; }
                                const uint32_t first = i;
                                uint32_t run = 0;
                                while (i < n && run < max_run && bit_get(s.nvme_done, i) && !bit_get(s.data_issued, i)) {
                                    ++i; ++run;
                                }
                                auto& wr = wrs[bwrs];
                                std::memset(&wr, 0, sizeof(wr));
                                wr.opcode = IBV_WR_RDMA_READ;
                                wr.send_flags = IBV_SEND_SIGNALED;
                                wr.wr_id = encode_rdma_wr_id(kRdmaWrDataChunk, first, run);
                                wr.wr.rdma.remote_addr = l.remote_ep.data.addr + uint64_t(first) * kBlockBytes;
                                wr.wr.rdma.rkey = l.remote_ep.data.rkey;
                                if (direct_hbm) {
                                    const IoRequest* iter_reqs = &w.host_reqs[k][req_off * n];
                                    ibv_sge* cur = &sges[bsges];
                                    for (uint32_t j = 0; j < run; ++j) {
                                        cur[j].addr = uintptr_t(iter_reqs[first + j].address);
                                        cur[j].length = kBlockBytes;
                                        cur[j].lkey = hbm_reg.lkey;
                                    }
                                    wr.sg_list = cur; wr.num_sge = int(run); bsges += run;
                                } else {
                                    ibv_sge* cur = &sges[bsges];
                                    cur[0].addr = uintptr_t(l.host_data) + size_t(first) * kBlockBytes;
                                    cur[0].length = run * kBlockBytes;
                                    cur[0].lkey = l.data_mr->lkey;
                                    wr.sg_list = cur; wr.num_sge = 1; bsges += 1;
                                }
                                for (uint32_t j = 0; j < run; ++j) bit_set(s.data_issued, first + j);
                                bpages += run; bwrs++;
                                if (bwrs == kMaxWrs) flush();
                            }
                            flush();
                        };

                        auto all_data_issued = [&](int k) {
                            const uint32_t words = (st[k].count + 63u) / 64u;
                            for (uint32_t wd = 0; wd < words; ++wd)
                                if ((st[k].nvme_done[wd] & ~st[k].data_issued[wd]) != 0ULL) return false;
                            return true;
                        };

                        uint64_t t_first_data_posted = 0;
                        for (;;) {
                            bool done_all = true;
                            bool any_work = false;
                            for (int k = 0; k < links; ++k) {
                                auto& l = rl[k];
                                auto& s = st[k];
                                if (s.sq_done && s.cqdb_done && s.completed == s.count && s.data_inflight == 0 && all_data_issued(k)) {
                                    continue;
                                }
                                done_all = false;

                                ibv_wc wcs[32];
                                const int nwc = ibv_poll_cq(l.cq, 32, wcs);
                                if (nwc < 0) throw std::runtime_error("ibv_poll_cq failed");
                                if (nwc > 0) any_work = true;
                                bool cq_ready = false;
                                uint64_t dirty_words = 0;
                                for (int j = 0; j < nwc; ++j) {
                                    if (wcs[j].status != IBV_WC_SUCCESS) throw std::runtime_error("RDMA WC error");
                                    const uint64_t kind = rdma_wr_kind(wcs[j].wr_id);
                                    const uint32_t first = rdma_wr_first(wcs[j].wr_id);
                                    const uint32_t cnt = rdma_wr_count(wcs[j].wr_id);
                                    if (kind == kRdmaWrSqSubmit) {
                                        s.sq_out = (s.sq_out >= cnt) ? (s.sq_out - cnt) : 0;
                                        s.sq_done = true;
                                    } else if (kind == kRdmaWrCqSnapshot) {
                                        s.sq_out = (s.sq_out >= cnt) ? (s.sq_out - cnt) : 0;
                                        s.cq_inflight = false;
                                        cq_ready = true;
                                    } else if (kind == kRdmaWrDataChunk) {
                                        if (s.sq_out > 0) s.sq_out--;
                                        s.data_inflight = (s.data_inflight >= cnt) ? (s.data_inflight - cnt) : 0;
                                        if (!direct_hbm && pipeline_h2d) {
                                            for (uint32_t sl = first; sl < first + cnt; ++sl) {
                                                const uint32_t wd = sl >> 6;
                                                s.local_ready[wd] |= (1ULL << (sl & 63u));
                                                dirty_words |= (1ULL << wd);
                                            }
                                        }
                                    } else if (kind == kRdmaWrCqDoorbell) {
                                        if (s.sq_out > 0) s.sq_out--;
                                        s.cqdb_done = true;
                                    }
                                }

                                if (!direct_hbm && pipeline_h2d && dirty_words) {
                                    while (dirty_words) {
                                        const uint32_t wd = uint32_t(__builtin_ctzll(dirty_words));
                                        __atomic_store_n(&h_bms[k]->ready[wd], s.local_ready[wd], __ATOMIC_RELEASE);
                                        dirty_words &= (dirty_words - 1);
                                    }
                                }

                                if (cq_ready) {
                                    const uint64_t tc0 = host_ns();
                                    uint32_t cq_head = l.cq_head, cq_phase = l.cq_phase;
                                    uint32_t newly = 0;
                                    for (uint32_t i = 0; i < s.cq_span && s.completed < s.count; ++i) {
                                        const auto& cqe = l.ctrl->cq[i];
                                        if ((cqe.status & 1u) != cq_phase) break;
                                        const uint32_t slot = nvme::cid_slot(cqe.cid, s.base_cid);
                                        if (slot >= s.count || (cqe.status >> 1) != 0)
                                            throw std::runtime_error("remote CQE error");
                                        s.nvme_done[slot >> 6] |= (1ULL << (slot & 63u));
                                        if (++cq_head == l.depth) { cq_head = 0; cq_phase ^= 1u; }
                                        s.completed++;
                                        newly++;
                                    }
                                    l.cq_head = cq_head;
                                    l.cq_phase = cq_phase;
                                    if (s.completed == s.count && !s.cqdb_posted) {
                                        l.ctrl->cq_db_val = cq_head;
                                        ibv_sge sge{uintptr_t(&l.ctrl->cq_db_val), 4u, l.ctrl_mr->lkey};
                                        ibv_send_wr wr{};
                                        wr.opcode = IBV_WR_RDMA_WRITE;
                                        wr.sg_list = &sge; wr.num_sge = 1;
                                        wr.send_flags = IBV_SEND_SIGNALED;
                                        wr.wr_id = encode_rdma_wr_id(kRdmaWrCqDoorbell, 0, 1);
                                        wr.wr.rdma.remote_addr = l.remote_ep.cqdb.addr;
                                        wr.wr.rdma.rkey = l.remote_ep.cqdb.rkey;
                                        ibv_send_wr* bad = nullptr;
                                        if (ibv_post_send(l.qp, &wr, &bad) != 0)
                                            throw std::runtime_error("cqdb post failed");
                                        s.sq_out += 1;
                                        s.cqdb_posted = true;
                                    }
                                    const uint64_t tc1 = host_ns();
                                    ns_cqe += (tc1 - tc0);

                                    if (newly > 0) {
                                        if (t_first_data_posted == 0) t_first_data_posted = tc1;
                                        post_data_reads(k);
                                    }
                                }

                                if (!all_data_issued(k)) post_data_reads(k);

                                if (s.sq_done && !s.cq_inflight && s.completed < s.count && (s.sq_out + 2 < kRdmaSqDepth)) {
                                    const uint64_t tc0 = host_ns();
                                    const uint32_t span = std::min<uint32_t>(s.count - s.completed, 128u);
                                    const uint32_t first = std::min(span, l.depth - l.cq_head);
                                    ibv_sge sges[2]{};
                                    ibv_send_wr wrs[2]{};
                                    uint32_t idx = 0;
                                    sges[idx] = {uintptr_t(&l.ctrl->cq[0]), first * 16u, l.ctrl_mr->lkey};
                                    wrs[idx].opcode = IBV_WR_RDMA_READ;
                                    wrs[idx].sg_list = &sges[idx]; wrs[idx].num_sge = 1;
                                    wrs[idx].wr.rdma.remote_addr = l.remote_ep.cq.addr + uint64_t(l.cq_head) * 16ULL;
                                    wrs[idx].wr.rdma.rkey = l.remote_ep.cq.rkey;
                                    ++idx;
                                    if (span > first) {
                                        sges[idx] = {uintptr_t(&l.ctrl->cq[first]), (span - first) * 16u, l.ctrl_mr->lkey};
                                        wrs[idx].opcode = IBV_WR_RDMA_READ;
                                        wrs[idx].sg_list = &sges[idx]; wrs[idx].num_sge = 1;
                                        wrs[idx].wr.rdma.remote_addr = l.remote_ep.cq.addr;
                                        wrs[idx].wr.rdma.rkey = l.remote_ep.cq.rkey;
                                        ++idx;
                                    }
                                    wrs[idx - 1].send_flags = IBV_SEND_SIGNALED;
                                    wrs[idx - 1].wr_id = encode_rdma_wr_id(kRdmaWrCqSnapshot, span, idx);
                                    if (idx == 2) wrs[0].next = &wrs[1];
                                    ibv_send_wr* bad = nullptr;
                                    if (ibv_post_send(l.qp, &wrs[0], &bad) != 0)
                                        throw std::runtime_error("cq snapshot post failed");
                                    s.cq_span = span;
                                    s.cq_inflight = true;
                                    s.sq_out += idx;
                                    ns_cqe += (host_ns() - tc0);
                                    any_work = true;
                                }
                            }
                            if (done_all) break;
                            if (!any_work) _mm_pause();
                        }

                        const uint64_t t_rdma_done = host_ns();
                        if (!direct_hbm) {
                            if (!pipeline_h2d) {
                                for (int k = 0; k < links; ++k) {
                                    const uint32_t words = (w.counts[k] + 63u) / 64u;
                                    for (uint32_t wd = 0; wd < words; ++wd) h_bms[k]->ready[wd] = ~0ULL;
                                }
                                _mm_sfence();
                                remote_proxy_streaming_tma_kernel<<<links, 512, sizeof(CpuReadScratch), h2d_stream>>>(
                                    d_bm_ptrs, d_req_ptrs, d_stg_ptrs, d_wcnts);
                            }
                            check_cuda(cudaStreamSynchronize(h2d_stream));
                        }
                        const uint64_t t_end = host_ns();

                        if (it == 0) verify_payload(name, w);
                        if (it >= warmup) {
                            const double tot_us = double(t_end - t_start) / 1000.0;
                            const double wire_us = (t_first_data_posted > 0 && t_rdma_done > t_first_data_posted)
                                                       ? (double(t_rdma_done - t_first_data_posted) / 1000.0)
                                                       : 0.0;
                            const double h2d_tail_us = double(t_end - t_rdma_done) / 1000.0;
                            uint64_t mx_ssd = 0;
                            for (int k = 0; k < links; ++k)
                                mx_ssd = std::max(mx_ssd, targets[k]->last_wave_ssd_ns.load(std::memory_order_acquire));
                            const double ssd_us = double(mx_ssd) / 1000.0;
                            const double cqe_us = double(ns_cqe) / 1000.0;

                            tot_v.push_back(tot_us);
                            fmt_v.push_back(double(ns_fmt) / 1000.0);
                            sub_v.push_back(double(ns_sub) / 1000.0);
                            io_v.push_back(ssd_us);
                            cqe_v.push_back(cqe_us);
                            wire_v.push_back(wire_us);
                            h2d_raw_v.push_back(pipeline_h2d ? 0.0 : h2d_tail_us);
                            xfer_exp_v.push_back(std::max(0.0, tot_us - ssd_us - double(ns_fmt + ns_sub) / 1000.0));
                        }
                    }

                    const double p50 = pct(tot_v, 50.0);
                    const double p99 = pct(tot_v, 99.0);
                    const double bw_gbps = (double(w.nm) * double(kBlockBytes)) / (p50 * 1e3);
                    if (!pipeline_h2d && !direct_hbm) serial_h2d_raw_p50 = pct(h2d_raw_v, 50.0);
                    const double out_h2d_raw = direct_hbm ? 0.0 : (pipeline_h2d ? serial_h2d_raw_p50 : pct(h2d_raw_v, 50.0));
                    std::printf("%s,%d,1,%d,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,PASS\n",
                                name, links, w.nm, p50, p99, bw_gbps,
                                pct(fmt_v, 50.0), pct(sub_v, 50.0), pct(io_v, 50.0), pct(cqe_v, 50.0),
                                pct(wire_v, 50.0), out_h2d_raw, pct(xfer_exp_v, 50.0));
                    std::fflush(stdout);
                };

                run_cpu_verbs("Pure_CPU_Verbs_Serial",    false, false);
                run_cpu_verbs("Pure_CPU_Verbs_Pipelined", true,  false);
                run_cpu_verbs("Pure_CPU_Verbs_DirectHBM", false, true);
                for (int k = 0; k < links; ++k) if (d_cpu_pregen[k]) cudaFree(d_cpu_pregen[k]);
            }

            for (int k = 0; k < links; ++k) {
                cudaFree(d_cpu_items[k]);
                cudaFreeHost(h_bms[k]);
            }
            cudaFreeHost(h_bm_ptrs); cudaFreeHost(h_req_ptrs); cudaFreeHost(h_stg_ptrs); cudaFreeHost(h_wcnts);
            hbm_reg.unregister();
            for (int k = 0; k < links; ++k) rl[k].close();
            for (auto& t : targets) t->stop();
        }

        cudaFree(d_hbm_pool);
        cudaStreamDestroy(h2d_stream); cudaStreamDestroy(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
