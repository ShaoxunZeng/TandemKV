#include "mflashkv/cpu_spdk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;

namespace {

__device__ __forceinline__ unsigned long long globaltimer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void mark_time_kernel(unsigned long long* times, unsigned idx) {
    if (threadIdx.x == 0) {
        times[idx] = globaltimer_ns();
    }
}

__global__ void lookahead_compute_kernel(unsigned long long* times, unsigned long long gap_ns) {
    if (threadIdx.x == 0) {
        const unsigned long long t1 = globaltimer_ns();
        times[1] = t1;
        if (gap_ns > 0) {
            while (globaltimer_ns() - t1 < gap_ns) {}
        }
        times[2] = globaltimer_ns();
    }
}

enum class BenchMode {
    AFused,
    APipelined,
    BCpuBatch,
    BCpuStream,
    BCpuDirectHbm,
    BCpuAsyncTma
};

const char* mode_name(BenchMode m) {
    switch (m) {
        case BenchMode::AFused:        return "A_GPU_NVMe_Fused";
        case BenchMode::APipelined:    return "A_GPU_NVMe_Pipelined";
        case BenchMode::BCpuBatch:     return "B_CPU_SPDK_Batch";
        case BenchMode::BCpuStream:    return "B_CPU_SPDK_Stream";
        case BenchMode::BCpuDirectHbm: return "B_CPU_SPDK_DirectHBM";
        case BenchMode::BCpuAsyncTma:  return "B_CPU_SPDK_AsyncTMA";
    }
    return "Unknown";
}

CpuFinishPolicy cpu_policy_of(BenchMode m) {
    if (m == BenchMode::BCpuAsyncTma) return CpuFinishPolicy::AsyncTma;
    if (m == BenchMode::BCpuDirectHbm) return CpuFinishPolicy::DirectHbm;
    if (m == BenchMode::BCpuStream) return CpuFinishPolicy::Streaming;
    return CpuFinishPolicy::Batch;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx));
    size_t hi = size_t(std::ceil(idx));
    double frac = idx - double(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double mean_val(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = std::accumulate(v.begin(), v.end(), 0.0);
    return s / double(v.size());
}

struct BenchConfig {
    std::string sock_path = std::getenv("MFLASHKV_QID_SOCK") ? std::getenv("MFLASHKV_QID_SOCK") : "/tmp/mflashkv_qid.sock";
    int gpu = 4;
    int numa_node = 1;
    int num_links = 1;
    int cpu_workers = 1;
    std::vector<int> cpu_cores = {56, 57, 58, 59};
    uint32_t total_batch = 150;
    uint64_t gap_us = 0;
    int warmup = 25;
    int samples = 150;
    uint64_t lba_span_blocks = 33554432ULL; // 128 GiB span per SSD
    uint64_t seed = 20261217ULL;
    bool verify_only = false;
    bool csv_header = false;
};

struct BenchHarness {
    BenchConfig cfg;
    std::vector<SharedNvmeLink> hw_links;
    std::vector<CpuSpdkLinkContext> cpu_ctxs;

    static constexpr size_t kHbmPoolPages = 16384; // 64 MiB scattered HBM KV page pool
    uint8_t* d_page_pool = nullptr;

    // Active device descriptors referenced by captured CUDA Graph
    std::vector<IoRequest*> d_active_items;
    std::vector<uint32_t*> d_counts;
    std::vector<IoStatus*> d_results;
    IoBatch* d_batches = nullptr;
    unsigned long long* d_times = nullptr;
    cudaStream_t stream = nullptr;

    // Pre-generated per-iteration request lists in device memory so graph replay needs no host generation
    // Layout: d_pregen_items[link][iter * link_cap + i]
    std::vector<IoRequest*> d_pregen_items;
    std::vector<uint32_t> link_counts;
    uint32_t max_per_link = 0;
    int total_iters = 0;

    void init(const BenchConfig& c) {
        cfg = c;
        check_cuda(cudaSetDevice(cfg.gpu));
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        hw_links.resize(cfg.num_links);
        cpu_ctxs.resize(cfg.num_links);
        for (int k = 0; k < cfg.num_links; ++k) {
            hw_links[k].open(cfg.sock_path.c_str(), uint32_t(k), cfg.gpu);
            cpu_ctxs[k].init(&hw_links[k], cfg.numa_node);
        }

        check_cuda(cudaMalloc(&d_page_pool, kHbmPoolPages * kBlockBytes));
        check_cuda(cudaMemset(d_page_pool, 0, kHbmPoolPages * kBlockBytes));
        check_cuda(cudaMalloc(&d_batches, sizeof(IoBatch) * cfg.num_links));
        check_cuda(cudaMalloc(&d_times, sizeof(unsigned long long) * 4));

        link_counts.resize(cfg.num_links);
        max_per_link = 0;
        for (int k = 0; k < cfg.num_links; ++k) {
            uint32_t cnt = (cfg.total_batch / uint32_t(cfg.num_links)) +
                           (uint32_t(k) < (cfg.total_batch % uint32_t(cfg.num_links)) ? 1u : 0u);
            link_counts[k] = cnt;
            max_per_link = std::max(max_per_link, std::max(1u, cnt));
        }

        total_iters = cfg.warmup + cfg.samples;
        d_active_items.resize(cfg.num_links, nullptr);
        d_counts.resize(cfg.num_links, nullptr);
        d_results.resize(cfg.num_links, nullptr);
        d_pregen_items.resize(cfg.num_links, nullptr);

        for (int k = 0; k < cfg.num_links; ++k) {
            check_cuda(cudaMalloc(&d_active_items[k], sizeof(IoRequest) * max_per_link));
            check_cuda(cudaMalloc(&d_counts[k], sizeof(uint32_t)));
            check_cuda(cudaMalloc(&d_results[k], sizeof(IoStatus) * max_per_link));
            check_cuda(cudaMalloc(&d_pregen_items[k], sizeof(IoRequest) * max_per_link * size_t(total_iters)));
            check_cuda(cudaMemcpy(d_counts[k], &link_counts[k], sizeof(uint32_t), cudaMemcpyHostToDevice));
        }

        pregenerate_workload();
    }

    void pregenerate_workload() {
        std::mt19937_64 rng(cfg.seed + cfg.total_batch * 1315423911ULL + cfg.num_links * 2654435761ULL);
        std::vector<uint32_t> hbm_slots(kHbmPoolPages);
        std::iota(hbm_slots.begin(), hbm_slots.end(), 0u);

        std::vector<std::vector<IoRequest>> host_pregen(cfg.num_links);
        for (int k = 0; k < cfg.num_links; ++k) {
            host_pregen[k].resize(size_t(max_per_link) * size_t(total_iters));
        }

        for (int it = 0; it < total_iters; ++it) {
            // Pick distinct scattered HBM destination slots for all total_batch pages in this step
            for (uint32_t i = 0; i < cfg.total_batch; ++i) {
                uint32_t j = i + uint32_t(rng() % (kHbmPoolPages - i));
                std::swap(hbm_slots[i], hbm_slots[j]);
            }
            uint32_t global_idx = 0;
            for (int k = 0; k < cfg.num_links; ++k) {
                const uint64_t max_blk = std::min(cfg.lba_span_blocks, hw_links[k].total_4k_blocks);
                IoRequest* dst = &host_pregen[k][size_t(it) * max_per_link];
                for (uint32_t i = 0; i < link_counts[k]; ++i) {
                    uint64_t blk = rng() % max_blk;
                    uint8_t* page_addr = d_page_pool + size_t(hbm_slots[global_idx++]) * kBlockBytes;
                    dst[i] = {blk, page_addr, 0};
                }
            }
        }

        for (int k = 0; k < cfg.num_links; ++k) {
            check_cuda(cudaMemcpy(d_pregen_items[k], host_pregen[k].data(),
                                  host_pregen[k].size() * sizeof(IoRequest), cudaMemcpyHostToDevice));
        }
        check_cuda(cudaDeviceSynchronize());
    }

    void bind_batches(bool use_cpu_driver) {
        std::vector<IoBatch> h_batches(cfg.num_links);
        for (int k = 0; k < cfg.num_links; ++k) {
            IoLinkDevice* link_ptr = use_cpu_driver
                ? static_cast<IoLinkDevice*>(cpu_ctxs[k].d_link)
                : static_cast<IoLinkDevice*>(hw_links[k].d_link);
            h_batches[k] = {
                link_ptr,
                {d_active_items[k], d_counts[k], max_per_link},
                d_results[k]
            };
        }
        check_cuda(cudaMemcpy(d_batches, h_batches.data(), sizeof(IoBatch) * cfg.num_links,
                              cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    // Bit-for-bit cross-verification across all 4 modes on iteration 0!
    void verify_all_modes_bit_exact() {
        std::vector<uint8_t> ref_pool(kHbmPoolPages * kBlockBytes);
        std::vector<uint8_t> got_pool(kHbmPoolPages * kBlockBytes);
        std::vector<IoStatus> h_status(max_per_link);

        BenchMode modes[4] = {
            BenchMode::APipelined,
            BenchMode::AFused,
            BenchMode::BCpuStream,
            BenchMode::BCpuAsyncTma
        };

        for (int m_idx = 0; m_idx < 4; ++m_idx) {
            BenchMode mode = modes[m_idx];
            const bool is_cpu = (mode != BenchMode::APipelined && mode != BenchMode::AFused);

            // Poison HBM destination pool with mode-distinct byte pattern before reading!
            check_cuda(cudaMemset(d_page_pool, 0x33 + m_idx * 0x22, kHbmPoolPages * kBlockBytes));
            for (int k = 0; k < cfg.num_links; ++k) {
                check_cuda(cudaMemcpy(d_active_items[k], d_pregen_items[k],
                                      sizeof(IoRequest) * link_counts[k], cudaMemcpyDeviceToDevice));
                check_cuda(cudaMemset(d_results[k], 0, sizeof(IoStatus) * max_per_link));
            }
            if (!is_cpu) {
                for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
            }
            bind_batches(is_cpu);

            CpuSpdkWorkerPool pool;
            std::vector<CpuSpdkLinkContext*> ptrs;
            if (is_cpu) {
                for (int k = 0; k < cfg.num_links; ++k) ptrs.push_back(&cpu_ctxs[k]);
                pool.start(ptrs, cfg.cpu_workers, cfg.cpu_cores, cpu_policy_of(mode));
            }

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            mark_time_kernel<<<1, 1, 0, stream>>>(d_times, 0);
            if (!is_cpu) {
                if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, stream, Operation::Read) != 0)
                    throw std::runtime_error("Group A submit failed");
            } else {
                auto pol = cpu_policy_of(mode);
                if (seasonzeng::cpu_driver::submit_batches(d_batches, cfg.num_links, stream, Operation::Read, pol) != 0)
                    throw std::runtime_error("Group B submit failed");
            }
            lookahead_compute_kernel<<<1, 32, 0, stream>>>(d_times, cfg.gap_us * 1000ULL);
            if (!is_cpu) {
                auto pol = (mode == BenchMode::APipelined) ? mflashkv::cuda::ReadPolicy::Pipelined
                                                           : mflashkv::cuda::ReadPolicy::Fused;
                if (mflashkv::cuda::finish_batches(d_batches, cfg.num_links, stream, pol) != 0)
                    throw std::runtime_error("Group A finish failed");
            } else {
                auto pol = cpu_policy_of(mode);
                if (seasonzeng::cpu_driver::finish_batches(d_batches, cfg.num_links, stream, pol) != 0)
                    throw std::runtime_error("Group B finish failed");
            }
            mark_time_kernel<<<1, 1, 0, stream>>>(d_times, 3);
            check_cuda(cudaStreamEndCapture(stream, &graph));
            check_cuda(cudaGraphInstantiate(&exec, graph, 0));

            check_cuda(cudaGraphLaunch(exec, stream));
            check_cuda(cudaStreamSynchronize(stream));

            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            if (is_cpu) {
                pool.stop();
            } else {
                for (int k = 0; k < cfg.num_links; ++k) hw_links[k].pull_cursor_from_gpu();
            }

            // Check every single IoStatus == Success
            for (int k = 0; k < cfg.num_links; ++k) {
                check_cuda(cudaMemcpy(h_status.data(), d_results[k],
                                      sizeof(IoStatus) * link_counts[k], cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < link_counts[k]; ++i) {
                    if (h_status[i].code != IoCode::Success) {
                        throw std::runtime_error(std::string(mode_name(mode)) +
                                                 " status != Success at link " + std::to_string(k) +
                                                 " item " + std::to_string(i));
                    }
                }
            }

            // Copy only the touched HBM slots or whole 64 MiB pool (64 MiB D2H takes 2 ms!)
            if (m_idx == 0) {
                check_cuda(cudaMemcpy(ref_pool.data(), d_page_pool, ref_pool.size(), cudaMemcpyDeviceToHost));
            } else {
                check_cuda(cudaMemcpy(got_pool.data(), d_page_pool, got_pool.size(), cudaMemcpyDeviceToHost));
                // Check every destination slot written in iteration 0!
                std::vector<IoRequest> h_reqs(max_per_link);
                for (int k = 0; k < cfg.num_links; ++k) {
                    check_cuda(cudaMemcpy(h_reqs.data(), d_active_items[k],
                                          sizeof(IoRequest) * link_counts[k], cudaMemcpyDeviceToHost));
                    for (uint32_t i = 0; i < link_counts[k]; ++i) {
                        size_t byte_off = size_t(h_reqs[i].address - d_page_pool);
                        if (std::memcmp(ref_pool.data() + byte_off, got_pool.data() + byte_off, kBlockBytes) != 0) {
                            throw std::runtime_error(std::string("BIT MISMATCH in ") + mode_name(mode) +
                                                     " link " + std::to_string(k) + " req " + std::to_string(i));
                        }
                    }
                }
            }
        }
    }

    void run_mode(BenchMode mode) {
        const bool is_cpu = (mode != BenchMode::APipelined && mode != BenchMode::AFused);
        if (!is_cpu) {
            for (int k = 0; k < cfg.num_links; ++k) hw_links[k].push_cursor_to_gpu();
        } else {
            for (int k = 0; k < cfg.num_links; ++k) cpu_ctxs[k].reset_telemetry();
        }
        bind_batches(is_cpu);

        CpuSpdkWorkerPool pool;
        std::vector<CpuSpdkLinkContext*> ptrs;
        if (is_cpu) {
            for (int k = 0; k < cfg.num_links; ++k) ptrs.push_back(&cpu_ctxs[k]);
            pool.start(ptrs, cfg.cpu_workers, cfg.cpu_cores, cpu_policy_of(mode));
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        mark_time_kernel<<<1, 1, 0, stream>>>(d_times, 0);
        if (!is_cpu) {
            if (mflashkv::cuda::submit_batches(d_batches, cfg.num_links, stream, Operation::Read) != 0)
                throw std::runtime_error("Group A submit_batches failed");
        } else {
            auto pol = cpu_policy_of(mode);
            if (seasonzeng::cpu_driver::submit_batches(d_batches, cfg.num_links, stream, Operation::Read, pol) != 0)
                throw std::runtime_error("Group B submit_batches failed");
        }
        lookahead_compute_kernel<<<1, 32, 0, stream>>>(d_times, cfg.gap_us * 1000ULL);
        if (!is_cpu) {
            auto pol = (mode == BenchMode::APipelined) ? mflashkv::cuda::ReadPolicy::Pipelined
                                                       : mflashkv::cuda::ReadPolicy::Fused;
            if (mflashkv::cuda::finish_batches(d_batches, cfg.num_links, stream, pol) != 0)
                throw std::runtime_error("Group A finish_batches failed");
        } else {
            auto pol = cpu_policy_of(mode);
            if (seasonzeng::cpu_driver::finish_batches(d_batches, cfg.num_links, stream, pol) != 0)
                throw std::runtime_error("Group B finish_batches failed");
        }
        mark_time_kernel<<<1, 1, 0, stream>>>(d_times, 3);
        check_cuda(cudaStreamEndCapture(stream, &graph));
        check_cuda(cudaGraphInstantiate(&exec, graph, 0));

        std::vector<double> issue_us, compute_us, finish_us, total_us, io_only_us;
        issue_us.reserve(cfg.samples);
        compute_us.reserve(cfg.samples);
        finish_us.reserve(cfg.samples);
        total_us.reserve(cfg.samples);
        io_only_us.reserve(cfg.samples);

        std::vector<IoStatus> h_status(max_per_link);

        for (int it = 0; it < total_iters; ++it) {
            if (it == cfg.warmup && is_cpu) {
                for (int k = 0; k < cfg.num_links; ++k) cpu_ctxs[k].reset_telemetry();
            }
            for (int k = 0; k < cfg.num_links; ++k) {
                const IoRequest* src = d_pregen_items[k] + size_t(it) * max_per_link;
                check_cuda(cudaMemcpyAsync(d_active_items[k], src,
                                           sizeof(IoRequest) * link_counts[k],
                                           cudaMemcpyDeviceToDevice, stream));
            }
            check_cuda(cudaGraphLaunch(exec, stream));
            unsigned long long marks[4]{};
            check_cuda(cudaMemcpyAsync(marks, d_times, sizeof(marks), cudaMemcpyDeviceToHost, stream));
            check_cuda(cudaStreamSynchronize(stream));

            // Spot-check completion status on first warmup, first sample, and last sample
            if (it == 0 || it == cfg.warmup || it + 1 == total_iters) {
                for (int k = 0; k < cfg.num_links; ++k) {
                    check_cuda(cudaMemcpy(h_status.data(), d_results[k],
                                          sizeof(IoStatus) * link_counts[k], cudaMemcpyDeviceToHost));
                    for (uint32_t i = 0; i < link_counts[k]; ++i) {
                        if (h_status[i].code != IoCode::Success) {
                            throw std::runtime_error(std::string(mode_name(mode)) +
                                                     " failed IoStatus at iter " + std::to_string(it));
                        }
                    }
                }
            }

            if (it >= cfg.warmup) {
                double iss = double(marks[1] - marks[0]) / 1000.0;
                double cmp = double(marks[2] - marks[1]) / 1000.0;
                double fin = double(marks[3] - marks[2]) / 1000.0;
                double tot = double(marks[3] - marks[0]) / 1000.0;
                issue_us.push_back(iss);
                compute_us.push_back(cmp);
                finish_us.push_back(fin);
                total_us.push_back(tot);
                io_only_us.push_back(iss + fin);
            }
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        if (is_cpu) {
            pool.stop();
        } else {
            for (int k = 0; k < cfg.num_links; ++k) hw_links[k].pull_cursor_from_gpu();
        }

        double cpu_sq_us = 0.0, cpu_nvme_us = 0.0;
        if (is_cpu) {
            uint64_t waves = 0, sq_ns = 0, nv_ns = 0;
            for (int k = 0; k < cfg.num_links; ++k) {
                waves += cpu_ctxs[k].total_waves;
                sq_ns += cpu_ctxs[k].sum_sq_submit_ns;
                nv_ns += cpu_ctxs[k].sum_nvme_complete_ns;
            }
            if (waves > 0) {
                cpu_sq_us = double(sq_ns) / double(waves) / 1000.0;
                cpu_nvme_us = double(nv_ns) / double(waves) / 1000.0;
            }
        }

        const double p50_tot = percentile(total_us, 50.0);
        const double bw_gbps = (double(cfg.total_batch) * double(kBlockBytes)) / (p50_tot * 1e3); // GB/s (1e9)
        const double kiops = (double(cfg.total_batch) / (p50_tot * 1e-6)) / 1e3;                  // kIOPS
        const int active_cores = is_cpu ? std::min(cfg.cpu_workers, cfg.num_links) : 0;

        // CSV output:
        // mode,links,cpu_cores,batch_blocks,gap_us,samples,issue_p50_us,finish_p50_us,finish_p95_us,finish_p99_us,total_p50_us,total_p99_us,total_mean_us,bw_gbps,kiops,cpu_sq_us,cpu_nvme_us
        std::printf("%s,%d,%d,%u,%llu,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.1f,%.2f,%.2f\n",
                    mode_name(mode), cfg.num_links, active_cores, cfg.total_batch,
                    (unsigned long long)cfg.gap_us, cfg.samples,
                    percentile(issue_us, 50.0),
                    percentile(finish_us, 50.0),
                    percentile(finish_us, 95.0),
                    percentile(finish_us, 99.0),
                    p50_tot,
                    percentile(total_us, 99.0),
                    mean_val(total_us),
                    bw_gbps, kiops, cpu_sq_us, cpu_nvme_us);
        std::fflush(stdout);
    }

    void close() {
        for (int k = 0; k < cfg.num_links; ++k) {
            if (d_active_items[k]) cudaFree(d_active_items[k]);
            if (d_counts[k]) cudaFree(d_counts[k]);
            if (d_results[k]) cudaFree(d_results[k]);
            if (d_pregen_items[k]) cudaFree(d_pregen_items[k]);
            cpu_ctxs[k].destroy();
            // hw_links[k].cursor is ALREADY up-to-date from either pull_cursor_from_gpu() or CPU worker!
            hw_links[k].close(false);
        }
        if (d_batches) cudaFree(d_batches);
        if (d_times) cudaFree(d_times);
        if (d_page_pool) cudaFree(d_page_pool);
        if (stream) cudaStreamDestroy(stream);
    }
};

} // namespace

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing arg after " + a);
            return argv[++i];
        };
        if (a == "--sock") cfg.sock_path = next();
        else if (a == "--gpu") cfg.gpu = std::stoi(next());
        else if (a == "--numa") cfg.numa_node = std::stoi(next());
        else if (a == "--links") cfg.num_links = std::stoi(next());
        else if (a == "--cpu-workers") cfg.cpu_workers = std::stoi(next());
        else if (a == "--cpu-cores") {
            cfg.cpu_cores.clear();
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) cfg.cpu_cores.push_back(std::stoi(tok));
        }
        else if (a == "--batch") cfg.total_batch = uint32_t(std::stoul(next()));
        else if (a == "--gap-us") cfg.gap_us = std::stoull(next());
        else if (a == "--warmup") cfg.warmup = std::stoi(next());
        else if (a == "--samples") cfg.samples = std::stoi(next());
        else if (a == "--span-blocks") cfg.lba_span_blocks = std::stoull(next());
        else if (a == "--verify-only") cfg.verify_only = true;
        else if (a == "--header") cfg.csv_header = true;
        else {
            std::fprintf(stderr, "Unknown flag: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.csv_header) {
        std::puts("mode,links,cpu_cores,batch_blocks,gap_us,samples,issue_p50_us,finish_p50_us,finish_p95_us,finish_p99_us,total_p50_us,total_p99_us,total_mean_us,bw_gbps,kiops,cpu_sq_us,cpu_nvme_us");
    }

    try {
        BenchHarness h;
        h.init(cfg);
        h.verify_all_modes_bit_exact();
        if (cfg.verify_only) {
            std::fprintf(stderr, "[VERIFY PASS] All 4 modes matched bit-for-bit on %u x 4KiB pages across %d links!\n",
                         cfg.total_batch, cfg.num_links);
            h.close();
            return 0;
        }
        h.run_mode(BenchMode::APipelined);
        h.run_mode(BenchMode::AFused);
        h.run_mode(BenchMode::BCpuStream);
        h.run_mode(BenchMode::BCpuAsyncTma);
        h.close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
