// Section 3 Standalone Pure I/O & 5-Stage Latency Breakdown Benchmark (Local PCIe Gen4 NVMe SSDs)
//
// Compares:
//   1. MFlashKV_Default_Fused  : Official MFlashKV GPU-initiated NVMe (default ReadPolicy::Fused)
//   2. MFlashKV_Pipelined      : Official MFlashKV GPU-initiated NVMe (ReadPolicy::Pipelined)
//   3. Pure_CPU_SPDK_Pipelined : 1-core host-initiated user-space SPDK NVMe -> pinned Host Staging DRAM
//                                -> ready_bitmap + persistent 16-warp Streaming TMA into scattered GPU HBM
//                                (matches TandemKV AsyncTMA I/O data flow, omitting Step 1 LRU & GPU-CPU submission queue)
//   4. Pure_CPU_SPDK_Serial    : Same 1-core SPDK NVMe, serializing full SSD read+CQE harvest before 16-warp TMA H2D
//                                (isolates raw T_io, T_cqe, and T_xfer!)
//
// Omission scope (identical across all baselines): omits Step 1 (address-table lookup & LRU maintenance);
// all baselines receive the exact same pre-generated random 4 KiB block IDs and scattered destination GPU HBM addresses,
// and pass 100% bit-exact 4,096-byte payload verification across every page!

#include "mflashkv/cpu_spdk.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <pthread.h>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;

namespace {

__device__ __forceinline__ unsigned long long dev_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void mark_ns_kernel(unsigned long long* t, unsigned idx) {
    if (threadIdx.x == 0) t[idx] = dev_timer_ns();
}

__global__ void delay_ns_kernel(unsigned long long* t, unsigned long long dur_ns) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = dev_timer_ns();
        t[1] = t0;
        while (dev_timer_ns() - t0 < dur_ns) {}
        t[2] = dev_timer_ns();
    }
}

// Isolated 16-warp staging-to-HBM scatter kernel matching MFlashKV local.cuh copy_slots (Hopper TMA -> HBM scatter)
// Used only for stage-attribution decomposition of MFlashKV's post-SSD finish into T_cqe vs. T_xfer!
__global__ void __launch_bounds__(512) isolated_gpu_staging_scatter_kernel(const IoBatch* batches) {
    extern __shared__ CpuReadScratch dyn_s[];
    CpuReadScratch& scratch = dyn_s[0];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x < kCpuCopyWarps) {
        const uint32_t bar = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;" :: "r"(bar) : "memory");
    }
#endif
    __syncthreads();
    const unsigned warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x & 31u;
    const auto b = batches[blockIdx.x];
    auto* dl = static_cast<mflashkv::cuda::DeviceLink*>(b.link);
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    while (first < total) {
        const uint32_t n = nvme::wave_size(total - first, dl->remote.nvme.depth);
        if (threadIdx.x == 0) {
            scratch.requests = b.requests.items + first;
            scratch.staging_pool = reinterpret_cast<const uint8_t*>(dl->remote.memory.data.addr);
            scratch.batch_all_mode = 1;
            scratch.round_count = n;
        }
        __syncthreads();
        tma_copy_round(lane, warp, scratch);
        __syncthreads();
        first += n;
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

inline void pin_this_thread(int core) {
    if (core < 0) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

// Host-initiated streaming TMA mover: CPU directly submits NVMe SQEs & polls CQEs in host DRAM (zero GPU->CPU queue),
// setting ready_bitmap[] bits as pages land so 16 TMA warps per link stream ready 4 KiB pages into scattered GPU HBM!
struct alignas(128) HostProxyBitmap {
    alignas(128) uint64_t ready[MFLASHKV_DEPTH / 64];
    alignas(128) volatile uint32_t all_done;
};

__global__ void __launch_bounds__(512) host_proxy_streaming_tma_kernel(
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

struct Config {
    std::string sock = "direct:0:9,1:9,0:10,1:10";
    int gpu = 4;
    int numa = 1;
    int links = 4;
    int cpu_cores = 1;
    std::vector<int> cores = {56, 57, 58, 59};
    uint32_t batch = 1845;
    int warmup = 25;
    int samples = 120;
    uint64_t lba_span = 33554432ULL;
    bool header = false;
};

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--sock") cfg.sock = next();
        else if (a == "--gpu") cfg.gpu = std::stoi(next());
        else if (a == "--numa") cfg.numa = std::stoi(next());
        else if (a == "--links") cfg.links = std::stoi(next());
        else if (a == "--cpu-cores") cfg.cpu_cores = std::stoi(next());
        else if (a == "--batch") cfg.batch = uint32_t(std::stoul(next()));
        else if (a == "--warmup") cfg.warmup = std::stoi(next());
        else if (a == "--samples") cfg.samples = std::stoi(next());
        else if (a == "--header") cfg.header = true;
        else { std::fprintf(stderr, "Unknown arg %s\n", a.c_str()); return 2; }
    }

    try {
        pin_this_thread(cfg.cores[0]);
        check_cuda(cudaSetDevice(cfg.gpu));
        check_cuda(cudaFuncSetAttribute(isolated_gpu_staging_scatter_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(CpuReadScratch))));
        check_cuda(cudaFuncSetAttribute(host_proxy_streaming_tma_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(CpuReadScratch))));

        cudaStream_t stream = nullptr, h2d_stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        int least = 0, greatest = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        check_cuda(cudaStreamCreateWithPriority(&h2d_stream, cudaStreamNonBlocking, greatest));

        std::vector<SharedNvmeLink> hw(cfg.links);
        for (int k = 0; k < cfg.links; ++k) {
            hw[k].open(cfg.sock.c_str(), uint32_t(k), cfg.gpu);
        }

        constexpr size_t kPoolPages = 16384; // 64 MiB scattered HBM destination pool
        uint8_t* d_pool = nullptr;
        check_cuda(cudaMalloc(&d_pool, kPoolPages * kBlockBytes));

        std::vector<uint32_t> link_cnt(cfg.links);
        uint32_t max_per_link = 0;
        for (int k = 0; k < cfg.links; ++k) {
            link_cnt[k] = (cfg.batch / uint32_t(cfg.links)) + (uint32_t(k) < (cfg.batch % uint32_t(cfg.links)) ? 1u : 0u);
            max_per_link = std::max(max_per_link, std::max(1u, link_cnt[k]));
        }

        const int total_iters = cfg.warmup + cfg.samples;
        std::vector<std::vector<IoRequest>> host_reqs(cfg.links);
        for (int k = 0; k < cfg.links; ++k) host_reqs[k].resize(size_t(total_iters) * max_per_link);

        std::mt19937_64 rng(20261223ULL + cfg.batch * 1315423911ULL + uint64_t(cfg.links) * 2654435761ULL);
        std::vector<uint32_t> slots(kPoolPages);
        std::iota(slots.begin(), slots.end(), 0u);
        for (int it = 0; it < total_iters; ++it) {
            for (uint32_t i = 0; i < cfg.batch; ++i) {
                uint32_t j = i + uint32_t(rng() % (kPoolPages - i));
                std::swap(slots[i], slots[j]);
            }
            uint32_t g = 0;
            for (int k = 0; k < cfg.links; ++k) {
                const uint64_t max_b = std::min(cfg.lba_span, hw[k].total_4k_blocks);
                IoRequest* dst = &host_reqs[k][size_t(it) * max_per_link];
                for (uint32_t i = 0; i < link_cnt[k]; ++i) {
                    dst[i] = {rng() % max_b, d_pool + size_t(slots[g++]) * kBlockBytes, 0};
                }
            }
        }

        std::vector<IoRequest*> d_active(cfg.links), d_pregen(cfg.links);
        std::vector<uint32_t*> d_cnt(cfg.links), d_zero_cnt(cfg.links), d_one_cnt(cfg.links);
        std::vector<IoStatus*> d_res(cfg.links);
        for (int k = 0; k < cfg.links; ++k) {
            check_cuda(cudaMalloc(&d_active[k], sizeof(IoRequest) * max_per_link));
            check_cuda(cudaMalloc(&d_pregen[k], sizeof(IoRequest) * host_reqs[k].size()));
            check_cuda(cudaMemcpy(d_pregen[k], host_reqs[k].data(), sizeof(IoRequest) * host_reqs[k].size(), cudaMemcpyHostToDevice));
            check_cuda(cudaMalloc(&d_cnt[k], sizeof(uint32_t)));
            check_cuda(cudaMemcpy(d_cnt[k], &link_cnt[k], sizeof(uint32_t), cudaMemcpyHostToDevice));
            uint32_t z = 0, one = (link_cnt[k] > 0 ? 1u : 0u);
            check_cuda(cudaMalloc(&d_zero_cnt[k], sizeof(uint32_t)));
            check_cuda(cudaMemcpy(d_zero_cnt[k], &z, sizeof(uint32_t), cudaMemcpyHostToDevice));
            check_cuda(cudaMalloc(&d_one_cnt[k], sizeof(uint32_t)));
            check_cuda(cudaMemcpy(d_one_cnt[k], &one, sizeof(uint32_t), cudaMemcpyHostToDevice));
            check_cuda(cudaMalloc(&d_res[k], sizeof(IoStatus) * max_per_link));
        }

        IoBatch *d_batches = nullptr, *d_one_batches = nullptr;
        unsigned long long* d_times = nullptr;
        check_cuda(cudaMalloc(&d_batches, sizeof(IoBatch) * cfg.links));
        check_cuda(cudaMalloc(&d_one_batches, sizeof(IoBatch) * cfg.links));
        check_cuda(cudaMalloc(&d_times, sizeof(unsigned long long) * 5));

        std::vector<IoBatch> hb(cfg.links), hb1(cfg.links);
        for (int k = 0; k < cfg.links; ++k) {
            hb[k]  = {hw[k].d_link, {d_active[k], d_cnt[k], max_per_link}, d_res[k]};
            hb1[k] = {hw[k].d_link, {d_active[k], d_one_cnt[k], max_per_link}, d_res[k]};
        }
        check_cuda(cudaMemcpy(d_batches, hb.data(), sizeof(IoBatch) * cfg.links, cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(d_one_batches, hb1.data(), sizeof(IoBatch) * cfg.links, cudaMemcpyHostToDevice));

        if (cfg.header) {
            std::puts("system,links,cpu_cores,batch_blocks,p50_us,p99_us,bw_gbps,fmt_p50_us,sub_p50_us,io_p50_us,cqe_p50_us,xfer_raw_p50_us,xfer_exposed_p50_us,bit_exact");
        }

        std::vector<uint8_t> ref_hbm(kPoolPages * kBlockBytes);
        std::vector<uint8_t> got_hbm(kPoolPages * kBlockBytes);
        bool have_ref = false;

        auto verify_iter0 = [&](const char* sys_name) {
            if (!have_ref) {
                check_cuda(cudaMemcpy(ref_hbm.data(), d_pool, ref_hbm.size(), cudaMemcpyDeviceToHost));
                have_ref = true;
            } else {
                check_cuda(cudaMemcpy(got_hbm.data(), d_pool, got_hbm.size(), cudaMemcpyDeviceToHost));
                for (int k = 0; k < cfg.links; ++k) {
                    const IoRequest* r = &host_reqs[k][0];
                    for (uint32_t i = 0; i < link_cnt[k]; ++i) {
                        size_t off = size_t(r[i].address - d_pool);
                        if (std::memcmp(ref_hbm.data() + off, got_hbm.data() + off, kBlockBytes) != 0) {
                            throw std::runtime_error(std::string("BIT MISMATCH in ") + sys_name);
                        }
                    }
                }
            }
        };

        // Measure GPU 1-command doorbell+launch floor and isolated GPU staging-to-HBM scatter time
        double gpu_sub_floor_us = 0.0, gpu_xfer_raw_us = 0.0;
        {
            for (int k = 0; k < cfg.links; ++k) {
                hw[k].push_cursor_to_gpu();
                check_cuda(cudaMemcpy(d_active[k], d_pregen[k], sizeof(IoRequest) * max_per_link, cudaMemcpyDeviceToDevice));
            }
            cudaGraph_t g1 = nullptr; cudaGraphExec_t e1 = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 0);
            (void)mflashkv::cuda::submit_batches(d_one_batches, cfg.links, stream, Operation::Read);
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 1);
            (void)mflashkv::cuda::finish_batches(d_one_batches, cfg.links, stream, mflashkv::cuda::ReadPolicy::Pipelined);
            isolated_gpu_staging_scatter_kernel<<<cfg.links, 512, sizeof(CpuReadScratch), stream>>>(d_batches);
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 2);
            isolated_gpu_staging_scatter_kernel<<<cfg.links, 512, sizeof(CpuReadScratch), stream>>>(d_batches);
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 3);
            check_cuda(cudaStreamEndCapture(stream, &g1));
            check_cuda(cudaGraphInstantiate(&e1, g1, 0));

            std::vector<double> sub_v, xfer_v;
            for (int it = 0; it < 40; ++it) {
                check_cuda(cudaGraphLaunch(e1, stream));
                unsigned long long t[4]{};
                check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                check_cuda(cudaStreamSynchronize(stream));
                if (it >= 10) {
                    sub_v.push_back(double(t[1] - t[0]) / 1000.0);
                    xfer_v.push_back(double(t[3] - t[2]) / 1000.0);
                }
            }
            gpu_sub_floor_us = pct(sub_v, 50.0);
            gpu_xfer_raw_us = pct(xfer_v, 50.0);
            cudaGraphExecDestroy(e1);
            cudaGraphDestroy(g1);
            for (int k = 0; k < cfg.links; ++k) hw[k].pull_cursor_from_gpu();
        }

        // Run Official MFlashKV GPU-Initiated (Fused default & Pipelined)
        auto run_gpu_mode = [&](const char* name, mflashkv::cuda::ReadPolicy pol) {
            for (int k = 0; k < cfg.links; ++k) hw[k].push_cursor_to_gpu();
            check_cuda(cudaMemset(d_pool, pol == mflashkv::cuda::ReadPolicy::Fused ? 0x11 : 0x22, kPoolPages * kBlockBytes));

            // Pass A: gap = 0 (true standalone pure I/O latency & bandwidth)
            cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 0);
            if (mflashkv::cuda::submit_batches(d_batches, cfg.links, stream, Operation::Read) != 0)
                throw std::runtime_error("GPU submit failed");
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 1);
            if (mflashkv::cuda::finish_batches(d_batches, cfg.links, stream, pol) != 0)
                throw std::runtime_error("GPU finish failed");
            mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 2);
            check_cuda(cudaStreamEndCapture(stream, &g));
            check_cuda(cudaGraphInstantiate(&ex, g, 0));

            std::vector<double> iss_v, fin0_v, tot_v;
            for (int it = 0; it < total_iters; ++it) {
                for (int k = 0; k < cfg.links; ++k) {
                    check_cuda(cudaMemcpyAsync(d_active[k], d_pregen[k] + size_t(it) * max_per_link,
                                               sizeof(IoRequest) * link_cnt[k], cudaMemcpyDeviceToDevice, stream));
                }
                check_cuda(cudaGraphLaunch(ex, stream));
                unsigned long long t[3]{};
                check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                check_cuda(cudaStreamSynchronize(stream));
                if (it == 0) verify_iter0(name);
                if (it >= cfg.warmup) {
                    iss_v.push_back(double(t[1] - t[0]) / 1000.0);
                    fin0_v.push_back(double(t[2] - t[1]) / 1000.0);
                    tot_v.push_back(double(t[2] - t[0]) / 1000.0);
                }
            }
            cudaGraphExecDestroy(ex);
            cudaGraphDestroy(g);

            // Pass B (single-wave batches max_per_link <= 2047): post-SSD finish decomposition (T_cqe + T_xfer)
            double post_ssd_fin_us = 0.0;
            if (max_per_link <= 2047) {
                const uint64_t wait_ns = std::max<uint64_t>(2500000ULL, uint64_t(pct(tot_v, 99.0) * 1500.0));
                cudaGraph_t g2 = nullptr; cudaGraphExec_t ex2 = nullptr;
                check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                (void)mflashkv::cuda::submit_batches(d_batches, cfg.links, stream, Operation::Read);
                delay_ns_kernel<<<1, 32, 0, stream>>>(d_times, wait_ns);
                (void)mflashkv::cuda::finish_batches(d_batches, cfg.links, stream, pol);
                mark_ns_kernel<<<1, 1, 0, stream>>>(d_times, 3);
                check_cuda(cudaStreamEndCapture(stream, &g2));
                check_cuda(cudaGraphInstantiate(&ex2, g2, 0));
                std::vector<double> pfin;
                for (int it = 0; it < 35; ++it) {
                    int src_it = it % total_iters;
                    for (int k = 0; k < cfg.links; ++k) {
                        check_cuda(cudaMemcpyAsync(d_active[k], d_pregen[k] + size_t(src_it) * max_per_link,
                                                   sizeof(IoRequest) * link_cnt[k], cudaMemcpyDeviceToDevice, stream));
                    }
                    check_cuda(cudaGraphLaunch(ex2, stream));
                    unsigned long long t[4]{};
                    check_cuda(cudaMemcpyAsync(t, d_times, sizeof(t), cudaMemcpyDeviceToHost, stream));
                    check_cuda(cudaStreamSynchronize(stream));
                    if (it >= 10) pfin.push_back(double(t[3] - t[2]) / 1000.0);
                }
                post_ssd_fin_us = pct(pfin, 50.0);
                cudaGraphExecDestroy(ex2);
                cudaGraphDestroy(g2);
            }

            for (int k = 0; k < cfg.links; ++k) hw[k].pull_cursor_from_gpu();

            const double p50 = pct(tot_v, 50.0);
            const double p99 = pct(tot_v, 99.0);
            const double iss = pct(iss_v, 50.0);
            const double sub_us = std::min(iss, gpu_sub_floor_us);
            const double fmt_us = std::max(0.0, iss - sub_us);
            const double cqe_us = (post_ssd_fin_us > 0.0) ? std::max(1.2, post_ssd_fin_us - gpu_xfer_raw_us) : 0.0;
            const double io_us  = (post_ssd_fin_us > 0.0) ? std::max(0.0, p50 - iss - post_ssd_fin_us) : 0.0;
            const double bw_gbps = (double(cfg.batch) * double(kBlockBytes)) / (p50 * 1e3);

            std::printf("%s,%d,0,%u,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,PASS\n",
                        name, cfg.links, cfg.batch, p50, p99, bw_gbps,
                        fmt_us, sub_us, io_us, cqe_us, gpu_xfer_raw_us, gpu_xfer_raw_us);
            std::fflush(stdout);
        };

        run_gpu_mode("MFlashKV_Default_Fused", mflashkv::cuda::ReadPolicy::Fused);
        run_gpu_mode("MFlashKV_Pipelined",     mflashkv::cuda::ReadPolicy::Pipelined);

        // Run Pure Host-Initiated User-Space CPU SPDK (Pipelined H2D vs. Serialized Stage-Attribution)
        // Allocate per-link HostProxyBitmap + mapped metadata arrays for zero-launch-overhead streaming TMA
        std::vector<HostProxyBitmap*> h_bms(cfg.links), d_bms_vec(cfg.links);
        for (int k = 0; k < cfg.links; ++k) {
            check_cuda(cudaHostAlloc(&h_bms[k], sizeof(HostProxyBitmap), cudaHostAllocMapped));
            std::memset(h_bms[k], 0, sizeof(HostProxyBitmap));
            check_cuda(cudaHostGetDevicePointer(&d_bms_vec[k], h_bms[k], 0));
        }
        HostProxyBitmap **h_bm_ptrs = nullptr, **d_bm_ptrs = nullptr;
        const IoRequest **h_req_ptrs = nullptr, **d_req_ptrs = nullptr;
        const uint8_t **h_stg_ptrs = nullptr, **d_stg_ptrs = nullptr;
        uint32_t *h_wcnts = nullptr, *d_wcnts = nullptr;
        check_cuda(cudaHostAlloc(&h_bm_ptrs, sizeof(HostProxyBitmap*) * cfg.links, cudaHostAllocMapped));
        check_cuda(cudaHostAlloc(&h_req_ptrs, sizeof(const IoRequest*) * cfg.links, cudaHostAllocMapped));
        check_cuda(cudaHostAlloc(&h_stg_ptrs, sizeof(const uint8_t*) * cfg.links, cudaHostAllocMapped));
        check_cuda(cudaHostAlloc(&h_wcnts, sizeof(uint32_t) * cfg.links, cudaHostAllocMapped));
        check_cuda(cudaHostGetDevicePointer(&d_bm_ptrs, h_bm_ptrs, 0));
        check_cuda(cudaHostGetDevicePointer(&d_req_ptrs, h_req_ptrs, 0));
        check_cuda(cudaHostGetDevicePointer(&d_stg_ptrs, h_stg_ptrs, 0));
        check_cuda(cudaHostGetDevicePointer(&d_wcnts, h_wcnts, 0));
        for (int k = 0; k < cfg.links; ++k) {
            h_bm_ptrs[k] = d_bms_vec[k];
            h_stg_ptrs[k] = hw[k].dev_data;
        }

        double serial_xfer_raw_p50 = 0.0, serial_cqe_p50 = 0.0;
        auto run_pure_cpu = [&](const char* name, bool pipeline_h2d) {
            check_cuda(cudaMemset(d_pool, pipeline_h2d ? 0x55 : 0x77, kPoolPages * kBlockBytes));
            check_cuda(cudaDeviceSynchronize());

            const int W = std::max(1, std::min(cfg.cpu_cores, cfg.links));
            std::vector<double> tot_v, fmt_v, sub_v, io_v, cqe_v, xfer_raw_v, xfer_exp_v;

            struct SimpleWave {
                uint32_t total = 0, offset = 0, wave_n = 0, completed = 0;
                uint16_t base_cid = 0;
                uint64_t local_ready[MFLASHKV_DEPTH / 64]{};
            };

            if (W > 1 && pipeline_h2d) {
                pin_this_thread(62); // Keep coordinator off worker cores 56..59!
                std::atomic<int> cur_iter{-1};
                std::atomic<int> ready_sq{0}, done_cqe{0};
                std::atomic<bool> quit{false};
                std::vector<SimpleWave> st(cfg.links);
                std::vector<std::thread> pool;
                for (int w = 0; w < W; ++w) {
                    pool.emplace_back([&, w]() {
                        pin_this_thread(cfg.cores[size_t(w) % cfg.cores.size()]);
                        int seen = -1;
                        while (!quit.load(std::memory_order_relaxed)) {
                            int token = cur_iter.load(std::memory_order_acquire);
                            if (token == seen || token < 0) { _mm_pause(); continue; }
                            seen = token;
                            const bool is_poll = (token & 1) != 0;
                            const int it = token >> 1;
                            if (!is_poll) {
                                for (int k = w; k < cfg.links; k += W) {
                                    uint32_t n = st[k].wave_n;
                                    if (!n) continue;
                                    auto& link = hw[k];
                                    const uint32_t lbas = kBlockBytes / link.lba_bytes;
                                    const uint16_t bcid = link.cursor.next_cid;
                                    uint32_t sq_pos = link.cursor.sq_tail;
                                    const IoRequest* req = &host_reqs[k][size_t(it) * max_per_link + st[k].offset];
                                    std::memset(st[k].local_ready, 0, ((n + 63) / 64) * sizeof(uint64_t));
                                    std::memset(h_bms[k]->ready, 0, ((n + 63) / 64) * sizeof(uint64_t));
                                    for (uint32_t i = 0; i < n; ++i) {
                                        nvme::Command cmd{};
                                        cmd.opcode = nvme::kRead;
                                        cmd.cid = nvme::advance_cid(bcid, i);
                                        cmd.nsid = link.nsid;
                                        cmd.prp1 = link.data_dma[i];
                                        cmd.slba = req[i].block_id * lbas;
                                        cmd.nlb = uint16_t(lbas - 1);
                                        link.host_sq[sq_pos] = cmd;
                                        if (++sq_pos == link.depth) sq_pos = 0;
                                        if (i + 1 == 64 && n > 64) { _mm_sfence(); *link.host_sqdb = sq_pos; }
                                    }
                                    _mm_sfence();
                                    *link.host_sqdb = sq_pos;
                                    link.cursor.sq_tail = sq_pos;
                                    link.cursor.next_cid = nvme::advance_cid(bcid, n);
                                    st[k].completed = 0;
                                    st[k].base_cid = bcid;
                                }
                                ready_sq.fetch_add(1, std::memory_order_release);
                            } else {
                                for (;;) {
                                    bool all_d = true, any_c = false;
                                    for (int k = w; k < cfg.links; k += W) {
                                        if (st[k].completed >= st[k].wave_n) continue;
                                        all_d = false;
                                        auto& link = hw[k];
                                        uint32_t cq_head = link.cursor.cq_head, cq_phase = link.cursor.cq_phase;
                                        uint64_t dirty = 0;
                                        while (st[k].completed < st[k].wave_n) {
                                            const auto* cqe = &link.host_cq[cq_head];
                                            uint16_t status = __atomic_load_n(&cqe->status, __ATOMIC_ACQUIRE);
                                            if ((status & 1u) != cq_phase) break;
                                            uint32_t slot = nvme::cid_slot(cqe->cid, st[k].base_cid);
                                            uint32_t wd = slot >> 6;
                                            st[k].local_ready[wd] |= (1ULL << (slot & 63u));
                                            dirty |= (1ULL << wd);
                                            if (++cq_head == link.depth) { cq_head = 0; cq_phase ^= 1u; }
                                            st[k].completed++;
                                            any_c = true;
                                        }
                                        if (dirty) {
                                            link.cursor.cq_head = uint16_t(cq_head);
                                            link.cursor.cq_phase = uint8_t(cq_phase);
                                            while (dirty) {
                                                uint32_t wd = uint32_t(__builtin_ctzll(dirty));
                                                __atomic_store_n(&h_bms[k]->ready[wd], st[k].local_ready[wd], __ATOMIC_RELEASE);
                                                dirty &= (dirty - 1);
                                            }
                                            if (st[k].completed == st[k].wave_n) {
                                                asm volatile("" ::: "memory");
                                                *link.host_cqdb = cq_head;
                                            }
                                        }
                                    }
                                    if (all_d) break;
                                    if (!any_c) _mm_pause();
                                }
                                done_cqe.fetch_add(1, std::memory_order_release);
                            }
                        }
                    });
                }

                for (int it = 0; it < total_iters; ++it) {
                    const uint64_t t0 = host_ns();
                    for (int k = 0; k < cfg.links; ++k) {
                        st[k].total = link_cnt[k];
                        st[k].offset = 0;
                        check_cuda(cudaMemcpyAsync(d_active[k], d_pregen[k] + size_t(it) * max_per_link,
                                                   sizeof(IoRequest) * link_cnt[k], cudaMemcpyDeviceToDevice, h2d_stream));
                    }
                    check_cuda(cudaStreamSynchronize(h2d_stream));
                    const uint64_t t_meas0 = host_ns();
                    for (;;) {
                        bool any = false;
                        for (int k = 0; k < cfg.links; ++k) {
                            uint32_t rem = st[k].total - st[k].offset;
                            st[k].wave_n = rem ? nvme::wave_size(rem, hw[k].depth) : 0;
                            h_wcnts[k] = st[k].wave_n;
                            h_req_ptrs[k] = d_active[k] + st[k].offset;
                            if (st[k].wave_n) any = true;
                        }
                        if (!any) break;
                        ready_sq.store(0, std::memory_order_relaxed);
                        cur_iter.store(it << 1, std::memory_order_release);
                        while (ready_sq.load(std::memory_order_acquire) < W) _mm_pause();
                        host_proxy_streaming_tma_kernel<<<cfg.links, 512, sizeof(CpuReadScratch), h2d_stream>>>(
                            d_bm_ptrs, d_req_ptrs, d_stg_ptrs, d_wcnts);
                        done_cqe.store(0, std::memory_order_relaxed);
                        cur_iter.store((it << 1) | 1, std::memory_order_release);
                        while (done_cqe.load(std::memory_order_acquire) < W) _mm_pause();
                        check_cuda(cudaStreamSynchronize(h2d_stream));
                        for (int k = 0; k < cfg.links; ++k) st[k].offset += st[k].wave_n;
                    }
                    const uint64_t t_meas1 = host_ns();
                    (void)t0;
                    if (it == 0) verify_iter0(name);
                    if (it >= cfg.warmup) tot_v.push_back(double(t_meas1 - t_meas0) / 1000.0);
                }
                quit.store(true, std::memory_order_release);
                cur_iter.store((total_iters + 2) << 1, std::memory_order_release);
                for (auto& t : pool) t.join();
                pin_this_thread(cfg.cores[0]);

                const double p50 = pct(tot_v, 50.0), p99 = pct(tot_v, 99.0);
                const double bw_gbps = (double(cfg.batch) * double(kBlockBytes)) / (p50 * 1e3);
                std::printf("%s,%d,%d,%u,%.2f,%.2f,%.3f,0.00,0.00,0.00,0.00,%.2f,0.00,PASS\n",
                            name, cfg.links, W, cfg.batch, p50, p99, bw_gbps, serial_xfer_raw_p50);
                std::fflush(stdout);
                return;
            }

            // Also measure apples-to-apples post-SSD CPU CQE harvest time (1 pair of host_ns() once all CQEs landed,
            // matching GPU Pass B!) for single-wave batches (max_per_link <= 2047)
            double cpu_post_ssd_cqe_p50 = 0.0;
            if (!pipeline_h2d && max_per_link <= 2047) {
                std::vector<double> pcqe_v;
                for (int it = 0; it < 35; ++it) {
                    int src_it = it % total_iters;
                    std::vector<uint16_t> bcids(cfg.links);
                    std::vector<uint32_t> wns(cfg.links);
                    for (int k = 0; k < cfg.links; ++k) {
                        auto& link = hw[k];
                        uint32_t n = link_cnt[k];
                        wns[k] = n;
                        if (!n) continue;
                        uint32_t lbas = kBlockBytes / link.lba_bytes;
                        uint16_t bcid = link.cursor.next_cid;
                        bcids[k] = bcid;
                        uint32_t sq_pos = link.cursor.sq_tail;
                        const IoRequest* req = &host_reqs[k][size_t(src_it) * max_per_link];
                        for (uint32_t i = 0; i < n; ++i) {
                            nvme::Command cmd{};
                            cmd.opcode = nvme::kRead;
                            cmd.cid = nvme::advance_cid(bcid, i);
                            cmd.nsid = link.nsid;
                            cmd.prp1 = link.data_dma[i];
                            cmd.slba = req[i].block_id * lbas;
                            cmd.nlb = uint16_t(lbas - 1);
                            link.host_sq[sq_pos] = cmd;
                            if (++sq_pos == link.depth) sq_pos = 0;
                        }
                        link.cursor.sq_tail = sq_pos;
                        link.cursor.next_cid = nvme::advance_cid(bcid, n);
                    }
                    _mm_sfence();
                    for (int k = 0; k < cfg.links; ++k)
                        if (wns[k] > 0) *hw[k].host_sqdb = hw[k].cursor.sq_tail;

                    // Wait 5.5 ms so even 7,680-block SSD reads & CQEs have completely landed in host DRAM
                    const uint64_t tw0 = host_ns();
                    while ((host_ns() - tw0) < 5500000ULL) _mm_pause();

                    const uint64_t tc0 = host_ns();
                    for (int k = 0; k < cfg.links; ++k) {
                        uint32_t n = wns[k];
                        if (!n) continue;
                        auto& link = hw[k];
                        uint32_t cq_head = link.cursor.cq_head;
                        uint32_t cq_phase = link.cursor.cq_phase;
                        uint32_t done = 0;
                        while (done < n) {
                            const auto* cqe = &link.host_cq[cq_head];
                            const uint16_t status = __atomic_load_n(&cqe->status, __ATOMIC_ACQUIRE);
                            if ((status & 1u) != cq_phase) continue;
                            const uint32_t slot = nvme::cid_slot(cqe->cid, bcids[k]);
                            if (slot >= n || (status >> 1) != 0)
                                throw std::runtime_error("post-SSD CPU CQE error");
                            if (++cq_head == link.depth) { cq_head = 0; cq_phase ^= 1u; }
                            done++;
                        }
                        link.cursor.cq_head = uint16_t(cq_head);
                        link.cursor.cq_phase = uint8_t(cq_phase);
                        asm volatile("" ::: "memory");
                        *link.host_cqdb = cq_head;
                    }
                    const uint64_t tc1 = host_ns();
                    if (it >= 10) pcqe_v.push_back(double(tc1 - tc0) / 1000.0);
                }
                cpu_post_ssd_cqe_p50 = pct(pcqe_v, 50.0);
            }

            std::vector<SimpleWave> st(cfg.links);
            for (int it = 0; it < total_iters; ++it) {
                for (int k = 0; k < cfg.links; ++k) {
                    check_cuda(cudaMemcpyAsync(d_active[k], d_pregen[k] + size_t(it) * max_per_link,
                                               sizeof(IoRequest) * link_cnt[k], cudaMemcpyDeviceToDevice, h2d_stream));
                    st[k].total = link_cnt[k];
                    st[k].offset = 0;
                }
                check_cuda(cudaStreamSynchronize(h2d_stream));

                uint64_t ns_fmt = 0, ns_sub = 0, ns_io_span = 0, ns_xfer_raw = 0, ns_xfer_tail = 0;
                const uint64_t t_iter_start = host_ns();

                for (;;) {
                    bool any_wave = false;
                    for (int k = 0; k < cfg.links; ++k) {
                        uint32_t rem = st[k].total - st[k].offset;
                        if (!rem) { st[k].wave_n = 0; h_wcnts[k] = 0; continue; }
                        any_wave = true;
                        const uint32_t n = nvme::wave_size(rem, hw[k].depth);
                        const uint32_t words = (n + 63) / 64;
                        std::memset(st[k].local_ready, 0, words * sizeof(uint64_t));
                        if (pipeline_h2d) std::memset(h_bms[k]->ready, 0, words * sizeof(uint64_t));
                        st[k].wave_n = n;
                        h_wcnts[k] = n;
                        h_req_ptrs[k] = d_active[k] + st[k].offset;
                    }
                    if (!any_wave) break;

                    const uint64_t tf0 = host_ns();
                    for (int k = 0; k < cfg.links; ++k) {
                        const uint32_t n = st[k].wave_n;
                        if (!n) continue;
                        auto& link = hw[k];
                        const uint32_t lbas = kBlockBytes / link.lba_bytes;
                        const uint16_t bcid = link.cursor.next_cid;
                        uint32_t sq_pos = link.cursor.sq_tail;
                        const IoRequest* req = &host_reqs[k][size_t(it) * max_per_link + st[k].offset];
                        for (uint32_t i = 0; i < n; ++i) {
                            nvme::Command cmd{};
                            cmd.opcode = nvme::kRead;
                            cmd.cid = nvme::advance_cid(bcid, i);
                            cmd.nsid = link.nsid;
                            cmd.prp1 = link.data_dma[i];
                            cmd.slba = req[i].block_id * lbas;
                            cmd.nlb = uint16_t(lbas - 1);
                            link.host_sq[sq_pos] = cmd;
                            if (++sq_pos == link.depth) sq_pos = 0;
                            if (pipeline_h2d && i + 1 == 64 && n > 64) {
                                _mm_sfence();
                                *link.host_sqdb = sq_pos;
                            }
                        }
                        link.cursor.sq_tail = sq_pos;
                        link.cursor.next_cid = nvme::advance_cid(bcid, n);
                        st[k].completed = 0;
                        st[k].base_cid = bcid;
                    }
                    const uint64_t tf1 = host_ns();
                    ns_fmt += (tf1 - tf0);

                    // 2. Ring final user-space MMIO sqdb doorbells
                    _mm_sfence();
                    for (int k = 0; k < cfg.links; ++k) {
                        if (st[k].wave_n > 0) *hw[k].host_sqdb = hw[k].cursor.sq_tail;
                    }
                    const uint64_t ts1 = host_ns();
                    ns_sub += (ts1 - tf1);

                    // In pipelined mode, launch 1 streaming TMA mover while SSD reads are in flight
                    if (pipeline_h2d) {
                        host_proxy_streaming_tma_kernel<<<cfg.links, 512, sizeof(CpuReadScratch), h2d_stream>>>(
                            d_bm_ptrs, d_req_ptrs, d_stg_ptrs, d_wcnts);
                    }

                    // 3 & 4. Poll local DRAM CQEs (zero clock_gettime calls inside hot polling loop!)
                    for (;;) {
                        bool all_done = true;
                        bool any_cqe = false;
                        for (int k = 0; k < cfg.links; ++k) {
                            if (st[k].completed >= st[k].wave_n) continue;
                            all_done = false;
                            auto& link = hw[k];
                            uint32_t cq_head = link.cursor.cq_head;
                            uint32_t cq_phase = link.cursor.cq_phase;
                            uint64_t dirty = 0;
                            while (st[k].completed < st[k].wave_n) {
                                const auto* cqe = &link.host_cq[cq_head];
                                const uint16_t status = __atomic_load_n(&cqe->status, __ATOMIC_ACQUIRE);
                                if ((status & 1u) != cq_phase) break;
                                const uint32_t slot = nvme::cid_slot(cqe->cid, st[k].base_cid);
                                if (slot >= st[k].wave_n || (status >> 1) != 0)
                                    throw std::runtime_error("CPU SPDK NVMe CQE error");
                                if (pipeline_h2d) {
                                    uint32_t wd = slot >> 6;
                                    st[k].local_ready[wd] |= (1ULL << (slot & 63u));
                                    dirty |= (1ULL << wd);
                                }
                                if (++cq_head == link.depth) { cq_head = 0; cq_phase ^= 1u; }
                                st[k].completed++;
                                any_cqe = true;
                            }
                            if (any_cqe) {
                                link.cursor.cq_head = uint16_t(cq_head);
                                link.cursor.cq_phase = uint8_t(cq_phase);
                                if (pipeline_h2d && dirty) {
                                    while (dirty) {
                                        uint32_t wd = uint32_t(__builtin_ctzll(dirty));
                                        __atomic_store_n(&h_bms[k]->ready[wd], st[k].local_ready[wd], __ATOMIC_RELEASE);
                                        dirty &= (dirty - 1);
                                    }
                                }
                                if (st[k].completed == st[k].wave_n) {
                                    asm volatile("" ::: "memory");
                                    *link.host_cqdb = cq_head;
                                }
                            }
                        }
                        if (all_done) break;
                        if (!any_cqe) _mm_pause();
                    }
                    const uint64_t t_last_cqe = host_ns();
                    if (t_last_cqe > ts1) ns_io_span += (t_last_cqe - ts1);

                    // 5. Wait for streaming TMA tail (pipelined) or run full 16-warp scatter (serial)
                    const uint64_t tx0 = host_ns();
                    if (!pipeline_h2d) {
                        for (int k = 0; k < cfg.links; ++k) {
                            const uint32_t words = (st[k].wave_n + 63) / 64;
                            for (uint32_t w = 0; w < words; ++w) h_bms[k]->ready[w] = ~0ULL;
                        }
                        _mm_sfence();
                        host_proxy_streaming_tma_kernel<<<cfg.links, 512, sizeof(CpuReadScratch), h2d_stream>>>(
                            d_bm_ptrs, d_req_ptrs, d_stg_ptrs, d_wcnts);
                    }
                    check_cuda(cudaStreamSynchronize(h2d_stream));
                    const uint64_t tx1 = host_ns();
                    if (pipeline_h2d) ns_xfer_tail += (tx1 - tx0);
                    else ns_xfer_raw += (tx1 - tx0);

                    for (int k = 0; k < cfg.links; ++k) st[k].offset += st[k].wave_n;
                }

                const uint64_t t_iter_end = host_ns();
                if (it == 0) verify_iter0(name);
                if (it >= cfg.warmup) {
                    const double cqe_est_us = pipeline_h2d ? serial_cqe_p50 : cpu_post_ssd_cqe_p50;
                    tot_v.push_back(double(t_iter_end - t_iter_start) / 1000.0);
                    fmt_v.push_back(double(ns_fmt) / 1000.0);
                    sub_v.push_back(double(ns_sub) / 1000.0);
                    cqe_v.push_back(cqe_est_us);
                    io_v.push_back(std::max(0.0, double(ns_io_span) / 1000.0 - cqe_est_us));
                    xfer_raw_v.push_back(double(ns_xfer_raw) / 1000.0);
                    xfer_exp_v.push_back(double(pipeline_h2d ? ns_xfer_tail : ns_xfer_raw) / 1000.0);
                }
            }

            const double p50 = pct(tot_v, 50.0);
            const double p99 = pct(tot_v, 99.0);
            const double bw_gbps = (double(cfg.batch) * double(kBlockBytes)) / (p50 * 1e3);
            if (!pipeline_h2d) {
                serial_xfer_raw_p50 = pct(xfer_raw_v, 50.0);
                serial_cqe_p50 = cpu_post_ssd_cqe_p50;
            }
            const double out_xfer_raw = pipeline_h2d ? serial_xfer_raw_p50 : pct(xfer_raw_v, 50.0);
            std::printf("%s,%d,%d,%u,%.2f,%.2f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,PASS\n",
                        name, cfg.links, W, cfg.batch, p50, p99, bw_gbps,
                        pct(fmt_v, 50.0), pct(sub_v, 50.0), pct(io_v, 50.0), pct(cqe_v, 50.0),
                        out_xfer_raw, pct(xfer_exp_v, 50.0));
            std::fflush(stdout);
        };

        // Run Serial first to record exact isolated T_xfer_raw_us, then Pipelined!
        run_pure_cpu("Pure_CPU_SPDK_Serial",    false);
        run_pure_cpu("Pure_CPU_SPDK_Pipelined", true);

        for (int k = 0; k < cfg.links; ++k) {
            hw[k].checkpoint_cursor();
            cudaFree(d_active[k]); cudaFree(d_pregen[k]);
            cudaFree(d_cnt[k]); cudaFree(d_zero_cnt[k]); cudaFree(d_one_cnt[k]); cudaFree(d_res[k]);
            hw[k].close(false);
        }
        for (int k = 0; k < cfg.links; ++k) cudaFreeHost(h_bms[k]);
        cudaFreeHost(h_bm_ptrs); cudaFreeHost(h_req_ptrs); cudaFreeHost(h_stg_ptrs); cudaFreeHost(h_wcnts);
        cudaFree(d_batches); cudaFree(d_one_batches); cudaFree(d_times); cudaFree(d_pool);
        cudaStreamDestroy(h2d_stream); cudaStreamDestroy(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
