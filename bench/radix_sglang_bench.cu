// Head-to-Head Hopper H20 Benchmark & SGLang RadixCache Bridge:
// Compares (1) Official MFlashKV All-GPU PureLRU, (2) TandemKV Async CPU LRU, and
// (3) TandemKV Async CPU RadixTree (SGLang prefix topology, dynamic branch insertion,
//     lock_ref pinning, & leaf-first min-heap eviction) inside captured CUDA Graphs on Hopper H20.

#include "mflashkv/lru/cuda.hpp"
#include "hybrid_async_radix.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace seasonzeng;
using namespace seasonzeng::hybrid_lru;

namespace {

__device__ __forceinline__ unsigned long long rdx_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void mark_ts_kernel(unsigned long long* ts, int idx) {
    if (threadIdx.x == 0) ts[idx] = rdx_timer_ns();
}

__global__ void sim_compute_window_kernel(unsigned long long* ts, unsigned long long compute_ns) {
    if (threadIdx.x == 0) {
        const unsigned long long t0 = rdx_timer_ns();
        while (rdx_timer_ns() - t0 < compute_ns) {}
        ts[2] = rdx_timer_ns();
    }
}

__global__ void count_misses_kernel(const bool* __restrict__ misses, const int32_t* __restrict__ d_n, uint32_t* __restrict__ out_cnt) {
    __shared__ uint32_t sh;
    if (threadIdx.x == 0) sh = 0;
    __syncthreads();
    const int n = *d_n;
    uint32_t local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (misses[i]) local++;
    }
    if (local) atomicAdd(&sh, local);
    __syncthreads();
    if (threadIdx.x == 0 && sh) atomicAdd(out_cnt, sh);
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

struct TraceWorkload {
    std::string name;
    int num_keys = 1048576;      // 1M 4-KiB blocks = 4.0 GiB logical KV space
    int num_slots = 65536;       // 64K 4-KiB HBM slots = 256 MiB HBM cache (production default)
    uint32_t reserve = 26624;    // > keys_per_step (19,200) so single-step pop+skip never underflows
    int keys_per_step = 19200;   // 64 requests x 300 sparse attended blocks/layer
    std::vector<int32_t> seed_keys;
    std::vector<std::vector<int32_t>> prefix_paths;
    std::vector<bool> prefix_pinned;
    std::vector<std::vector<std::vector<int32_t>>> step_new_branches;
    std::vector<std::vector<int32_t>> step_queries;
};

TraceWorkload build_workload(const std::string& mode, int num_steps) {
    TraceWorkload w;
    w.name = mode;
    w.num_keys = 1048576;
    w.num_slots = 65536;
    w.reserve = 26624;
    w.keys_per_step = 19200;
    w.step_new_branches.resize(num_steps);

    for (int k = 0; k < w.num_slots; ++k) w.seed_keys.push_back(k);

    if (mode == "control_flat") {
        std::mt19937 rng(1001);
        int cold_cursor = 65536;
        int hot_base = 0;
        for (int step = 0; step < num_steps; ++step) {
            std::vector<int32_t> q;
            q.reserve(w.keys_per_step);
            for (int i = 0; i < 17650; ++i) {
                q.push_back((hot_base + i * 2) % (65536 + step * 1550));
            }
            std::sort(q.begin(), q.end());
            q.erase(std::unique(q.begin(), q.end()), q.end());
            int probe = hot_base;
            while (int(q.size()) < 17650) {
                q.push_back(probe % 65536);
                probe += 3;
                std::sort(q.begin(), q.end());
                q.erase(std::unique(q.begin(), q.end()), q.end());
            }
            for (int i = 0; i < 1550; ++i) q.push_back(cold_cursor++);
            hot_base += 700;
            std::shuffle(q.begin(), q.end(), rng);
            w.step_queries.push_back(std::move(q));
        }
        return w;
    }

    // 3-Level Prefix Hierarchy (65,536 seeded blocks):
    // Level 1: 16 shared system+tool prefixes x 512 blocks = 8,192 blocks [0..8191]
    // Level 2: 32 shared repo/context trunks x 512 blocks = 16,384 blocks [8192..24575]
    //          (Total shared prefix trunks = 24,576 blocks = 37.5% of HBM cache)
    // Level 3: 256 initial session/branch leaves x 160 blocks = 40,960 blocks [24576..65535]
    int next_id = 0;
    std::vector<std::vector<int32_t>> sys_blks(16);
    for (int s = 0; s < 16; ++s)
        for (int b = 0; b < 512; ++b) sys_blks[s].push_back(next_id++);

    std::vector<std::vector<int32_t>> mid_blks(32);
    for (int m = 0; m < 32; ++m)
        for (int b = 0; b < 512; ++b) mid_blks[m].push_back(next_id++);

    std::vector<std::vector<int32_t>> leaf_blks(256);
    for (int l = 0; l < 256; ++l)
        for (int b = 0; b < 160; ++b) leaf_blks[l].push_back(next_id++);

    if (mode == "agent_tool_pin" || mode == "rag_burst_mixed") {
        // Active multi-turn sessions pin their shared system+repo prefix trunks (lock_ref > 0)
        // while awaiting tool execution or between chat turns (24,576 pinned blocks < M - R = 55,296)
        for (int m = 0; m < 32; ++m) {
            int s = m / 2;
            std::vector<int32_t> trunk;
            trunk.insert(trunk.end(), sys_blks[s].begin(), sys_blks[s].end());
            trunk.insert(trunk.end(), mid_blks[m].begin(), mid_blks[m].end());
            w.prefix_paths.push_back(std::move(trunk));
            w.prefix_pinned.push_back(true);
        }
    }
    for (int l = 0; l < 256; ++l) {
        int m = l / 8;
        int s = m / 2;
        std::vector<int32_t> full_path;
        full_path.insert(full_path.end(), sys_blks[s].begin(), sys_blks[s].end());
        full_path.insert(full_path.end(), mid_blks[m].begin(), mid_blks[m].end());
        full_path.insert(full_path.end(), leaf_blks[l].begin(), leaf_blks[l].end());
        w.prefix_paths.push_back(std::move(full_path));
        w.prefix_pinned.push_back(false);
    }

    int cold_cursor = 65536;
    // Maintain a rolling window of active unpinned request blocks (~28,000 blocks) + 2,400 new blocks/step
    std::vector<int32_t> recent_stream;
    for (int l = 0; l < 180; ++l)
        for (int b = 0; b < 160; ++b) recent_stream.push_back(leaf_blks[l][b]);

    for (int step = 0; step < num_steps; ++step) {
        std::mt19937 step_rng(9000 + step);
        std::unordered_set<int32_t> uniq;
        uniq.reserve(w.keys_per_step * 2);

        if (mode == "tot_unpinned") {
            // Pure Topology-Aware Leaf-First Eviction (lock_ref == 0 EVERYWHERE!):
            // Every step, sibling rollout branches are active on all 32 trunks, BUT block-sparse attention
            // only touches 1/32 strided anchor blocks of each trunk during 20-step rollout waves while
            // streaming 2,400 new rollout leaf blocks/step (20 * 2,400 = 48,000 blocks -> flushes unreferenced
            // 31/32 trunk blocks in flat PureLRU/FlatLRU!). Every 6th step, new sibling branches attend to
            // a dense 1/4 slice (6,144 blocks) of the shared sys+mid trunks!
            for (int m = 0; m < 32; ++m) {
                int s = m / 2;
                // Anchor attention keeps the trunk's RadixTree timestamp fresh on every step!
                for (int i = 0; i < 512; i += 32) uniq.insert(sys_blks[s][i]);
                for (int i = 0; i < 512; i += 32) uniq.insert(mid_blks[m][i]);
            }
            if ((step % 6) == 5) {
                // Sibling branch verification attends across 6,144 shared trunk blocks!
                int phase = (step / 6) % 4;
                for (int s = 0; s < 16; ++s)
                    for (int i = phase; i < 512; i += 4) uniq.insert(sys_blks[s][i]);
                for (int m = 0; m < 32; ++m)
                    for (int i = phase; i < 512; i += 4) uniq.insert(mid_blks[m][i]);
            }
            // Append 16 new rollout leaf branches (140 blocks each = 2,240 new blocks) under the 32 trunks!
            std::vector<int32_t> newly_minted;
            for (int b = 0; b < 16; ++b) {
                int m = (step * 16 + b) % 32;
                int s = m / 2;
                std::vector<int32_t> br_path;
                br_path.reserve(512 + 512 + 140);
                br_path.insert(br_path.end(), sys_blks[s].begin(), sys_blks[s].end());
                br_path.insert(br_path.end(), mid_blks[m].begin(), mid_blks[m].end());
                for (int k = 0; k < 140; ++k) {
                    int32_t nb = cold_cursor++;
                    br_path.push_back(nb);
                    uniq.insert(nb);
                    newly_minted.push_back(nb);
                }
                w.step_new_branches[step].push_back(std::move(br_path));
            }
            // Fill rest of 19,200 queries from the most recent ~20,000 rollout blocks (high temporal locality)
            for (int idx = int(recent_stream.size()) - 1; idx >= 0 && int(uniq.size()) < w.keys_per_step; --idx) {
                uniq.insert(recent_stream[idx]);
            }
            recent_stream.insert(recent_stream.end(), newly_minted.begin(), newly_minted.end());
        } else if (mode == "agent_tool_pin") {
            // Multi-turn Agentic Tool-Execution Wait (SGLang lock_ref > 0):
            // 32 agent sessions pause for 18 steps (~270 ms) waiting for bash/code-interpreter tool results
            // while background unpinned requests stream 2,500 new blocks/step (18 * 2,500 = 45,000 blocks).
            // Then for 6 steps, the returning agents resume decoding across their 24,576 shared prefix blocks!
            int cycle_pos = step % 24;
            std::vector<int32_t> newly_minted;
            if (cycle_pos < 18) {
                // Tool-wait window: background unpinned traffic (2,500 new blocks + recent working set)
                for (int r = 0; r < 25; ++r) {
                    std::vector<int32_t> req_path;
                    req_path.reserve(100);
                    for (int k = 0; k < 100; ++k) {
                        int32_t nb = cold_cursor++;
                        req_path.push_back(nb);
                        uniq.insert(nb);
                        newly_minted.push_back(nb);
                    }
                    w.step_new_branches[step].push_back(std::move(req_path));
                }
                for (int idx = int(recent_stream.size()) - 1; idx >= 0 && int(uniq.size()) < w.keys_per_step; --idx) {
                    uniq.insert(recent_stream[idx]);
                }
            } else {
                // Tool results return! Sparse attention across the 32 resumed agents hits 1/2 of their 24,576 prefix blocks (12,288 blocks) + 1,400 new tool-output blocks
                int phase = cycle_pos % 2;
                for (int s = 0; s < 16; ++s)
                    for (int i = phase; i < 512; i += 2) uniq.insert(sys_blks[s][i]); // 4,096
                for (int m = 0; m < 32; ++m)
                    for (int i = phase; i < 512; i += 2) uniq.insert(mid_blks[m][i]); // 8,192
                for (int r = 0; r < 14; ++r) {
                    std::vector<int32_t> req_path;
                    for (int k = 0; k < 100; ++k) {
                        int32_t nb = cold_cursor++;
                        req_path.push_back(nb);
                        uniq.insert(nb);
                        newly_minted.push_back(nb);
                    }
                    w.step_new_branches[step].push_back(std::move(req_path));
                }
                for (int idx = int(recent_stream.size()) - 1; idx >= 0 && int(uniq.size()) < w.keys_per_step; --idx) {
                    uniq.insert(recent_stream[idx]);
                }
            }
            recent_stream.insert(recent_stream.end(), newly_minted.begin(), newly_minted.end());
        } else {
            // "rag_burst_mixed": Continuous sparse multi-turn chat (every step 4 rotating chat groups attend
            // sparsely to 1/8 of their shared prefixes = 3,072 blocks) while heavy one-shot RAG scans stream
            // 2,800 cold document blocks/step continuously! Over 24 steps (67,200 RAG blocks), flat LRU
            // continually evicts the 7/8 untouched prefix blocks of rotating chat groups!
            int rot = step % 8;
            for (int s = 0; s < 16; ++s)
                for (int i = rot; i < 512; i += 8) uniq.insert(sys_blks[s][i]); // 1,024
            for (int m = 0; m < 32; ++m)
                for (int i = rot; i < 512; i += 8) uniq.insert(mid_blks[m][i]); // 2,048

            std::vector<int32_t> newly_minted;
            for (int r = 0; r < 28; ++r) {
                std::vector<int32_t> rag_path;
                rag_path.reserve(100);
                for (int k = 0; k < 100; ++k) {
                    int32_t nb = cold_cursor++;
                    rag_path.push_back(nb);
                    uniq.insert(nb);
                    newly_minted.push_back(nb);
                }
                w.step_new_branches[step].push_back(std::move(rag_path));
            }
            for (int idx = int(recent_stream.size()) - 1; idx >= 0 && int(uniq.size()) < w.keys_per_step; --idx) {
                uniq.insert(recent_stream[idx]);
            }
            recent_stream.insert(recent_stream.end(), newly_minted.begin(), newly_minted.end());
        }

        std::vector<int32_t> q(uniq.begin(), uniq.end());
        if (int(q.size()) > w.keys_per_step) q.resize(w.keys_per_step);
        std::shuffle(q.begin(), q.end(), step_rng);
        w.step_queries.push_back(std::move(q));
    }
    return w;
}

struct EvalSummary {
    const char* engine_name;
    double plan_p50_us;
    double plan_p99_us;
    double cpu_maint_us;
    double hit_rate_pct;
    double avg_misses_per_step;
    double est_exposed_local_us;
};

EvalSummary run_engine_eval(const TraceWorkload& w, int mode, int gpu_id, int cpu_core, int numa_node, uint64_t compute_us) {
    check_cuda(cudaSetDevice(gpu_id));
    const int num_steps = int(w.step_queries.size());
    const int warmup = 24;

    int32_t* d_keys = nullptr;
    int32_t* d_count = nullptr;
    int32_t* d_slots = nullptr;
    bool* d_misses = nullptr;
    int32_t* d_evicted = nullptr;
    unsigned long long* d_ts = nullptr;
    uint32_t* d_miss_cnt = nullptr;
    uint8_t* d_dummy_pool = nullptr;

    check_cuda(cudaMalloc(&d_keys, size_t(w.keys_per_step) * sizeof(int32_t)));
    check_cuda(cudaMalloc(&d_count, sizeof(int32_t)));
    check_cuda(cudaMalloc(&d_slots, size_t(w.keys_per_step) * sizeof(int32_t)));
    check_cuda(cudaMalloc(&d_misses, size_t(w.keys_per_step) * sizeof(bool)));
    check_cuda(cudaMalloc(&d_evicted, size_t(w.keys_per_step) * sizeof(int32_t)));
    check_cuda(cudaMalloc(&d_ts, 4 * sizeof(unsigned long long)));
    check_cuda(cudaMalloc(&d_miss_cnt, sizeof(uint32_t)));
    check_cuda(cudaMalloc(&d_dummy_pool, 4096));

    constexpr uint32_t kLinks = 4;
    uint32_t* d_sc[kLinks];
    mflashkv::IoRequest* d_si[kLinks];
    for (uint32_t i = 0; i < kLinks; ++i) {
        check_cuda(cudaMalloc(&d_sc[i], sizeof(uint32_t)));
        check_cuda(cudaMalloc(&d_si[i], size_t(w.keys_per_step) * sizeof(mflashkv::IoRequest)));
    }
    uint32_t** d_sc_ptrs = nullptr;
    mflashkv::IoRequest** d_si_ptrs = nullptr;
    check_cuda(cudaMalloc(&d_sc_ptrs, kLinks * sizeof(uint32_t*)));
    check_cuda(cudaMalloc(&d_si_ptrs, kLinks * sizeof(mflashkv::IoRequest*)));
    check_cuda(cudaMemcpy(d_sc_ptrs, d_sc, kLinks * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_si_ptrs, d_si, kLinks * sizeof(mflashkv::IoRequest*), cudaMemcpyHostToDevice));

    check_cuda(cudaMemcpy(d_count, &w.keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    mflashkv::cuda::PureLRU* gpu_lru = nullptr;
    CpuAsyncLruEngine flat_cpu;
    CpuAsyncRadixEngine radix_cpu;

    if (mode == 0) {
        check_cuda(mflashkv::cuda::create_lru(&gpu_lru, w.num_keys, w.num_slots));
        check_cuda(mflashkv::cuda::seed_lru(gpu_lru, w.seed_keys.data(), int(w.seed_keys.size())));
    } else if (mode == 1) {
        flat_cpu.init(w.num_keys, w.num_slots, w.reserve, w.keys_per_step, numa_node);
        flat_cpu.seed(w.seed_keys.data(), int(w.seed_keys.size()));
        flat_cpu.start_worker(cpu_core);
    } else {
        radix_cpu.init(w.num_keys, w.num_slots, w.reserve, w.keys_per_step, numa_node);
        std::vector<int32_t> nodes;
        for (const auto& p : w.prefix_paths) {
            nodes.push_back(radix_cpu.insert_prefix(p.data(), int(p.size())));
        }
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (w.prefix_pinned[i]) radix_cpu.inc_lock_ref(nodes[i]);
        }
        radix_cpu.seed(w.seed_keys.data(), int(w.seed_keys.size()));
        radix_cpu.start_worker(cpu_core);
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    check_cuda(cudaMemcpyAsync(d_keys, w.step_queries[0].data(), size_t(w.keys_per_step) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    check_cuda(cudaStreamSynchronize(stream));

    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    mark_ts_kernel<<<1, 1, 0, stream>>>(d_ts, 0);
    if (mode == 0) {
        check_cuda(mflashkv::cuda::access_lru(gpu_lru, d_keys, d_count, w.num_slots, d_slots, d_misses, d_evicted, stream));
    } else if (mode == 1) {
        flat_cpu.enqueue_gpu_plan_critical(d_keys, d_count, d_slots, d_misses, d_dummy_pool, kLinks,
                                           d_sc_ptrs, d_si_ptrs, (1ULL << 24) - 1ULL, stream);
    } else {
        radix_cpu.enqueue_gpu_plan_critical(d_keys, d_count, d_slots, d_misses, d_dummy_pool, kLinks,
                                            d_sc_ptrs, d_si_ptrs, (1ULL << 24) - 1ULL, stream);
    }
    mark_ts_kernel<<<1, 1, 0, stream>>>(d_ts, 1);
    if (mode == 1) flat_cpu.enqueue_fork_async_log(d_count, stream);
    if (mode == 2) radix_cpu.enqueue_fork_async_log(d_count, stream);
    sim_compute_window_kernel<<<1, 1, 0, stream>>>(d_ts, compute_us * 1000ULL);
    if (mode == 1) flat_cpu.enqueue_join_async_log(stream);
    if (mode == 2) radix_cpu.enqueue_join_async_log(stream);
    check_cuda(cudaStreamEndCapture(stream, &graph));
    check_cuda(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

    std::vector<double> plan_samples;
    std::vector<double> step_exposed_samples;
    uint64_t total_queries = 0;
    uint64_t total_misses = 0;

    for (int step = 0; step < num_steps; ++step) {
        if (step == warmup) {
            if (mode == 1) flat_cpu.reset_telemetry();
            if (mode == 2) radix_cpu.reset_telemetry();
        }
        if (mode == 2 && !w.step_new_branches[step].empty()) {
            for (const auto& br : w.step_new_branches[step]) {
                radix_cpu.insert_prefix(br.data(), int(br.size()));
            }
        }
        check_cuda(cudaMemcpyAsync(d_keys, w.step_queries[step].data(),
                                   size_t(w.keys_per_step) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        check_cuda(cudaMemsetAsync(d_miss_cnt, 0, sizeof(uint32_t), stream));
        check_cuda(cudaGraphLaunch(gexec, stream));
        count_misses_kernel<<<32, 256, 0, stream>>>(d_misses, d_count, d_miss_cnt);
        check_cuda(cudaStreamSynchronize(stream));

        unsigned long long h_ts[4] = {};
        uint32_t h_misses = 0;
        check_cuda(cudaMemcpy(h_ts, d_ts, sizeof(h_ts), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(&h_misses, d_miss_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        if (step >= warmup) {
            const double p_us = double(h_ts[1] - h_ts[0]) / 1000.0;
            plan_samples.push_back(p_us);
            total_queries += uint64_t(w.keys_per_step);
            total_misses += uint64_t(h_misses);

            // Per-step exposed latency using calibrated dual-SSD Hopper H20 stage model
            const double m = double(h_misses);
            const double t_ssd = (m > 0.0) ? (75.0 + 0.475 * m) : 0.0;
            double exp_step = 0.0;
            if (mode == 0) {
                exp_step = p_us + (5.1 + 0.0058 * m) + std::max(0.0, t_ssd - double(compute_us))
                         + (1.5 + 0.0135 * m) + (0.0857 * m);
            } else {
                exp_step = p_us + (4.6 + 0.0024 * m) + std::max(0.0, t_ssd + 45.0 - double(compute_us)) + 0.95;
            }
            step_exposed_samples.push_back(exp_step);
        }
    }

    double cpu_us = 0.0;
    if (mode == 1) { flat_cpu.flush_and_stop(); cpu_us = flat_cpu.avg_cpu_maint_us(); flat_cpu.destroy(); }
    if (mode == 2) { radix_cpu.flush_and_stop(); cpu_us = radix_cpu.avg_cpu_maint_us(); radix_cpu.destroy(); }
    if (mode == 0) { check_cuda(mflashkv::cuda::destroy_lru(gpu_lru)); }

    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    for (uint32_t i = 0; i < kLinks; ++i) { cudaFree(d_sc[i]); cudaFree(d_si[i]); }
    cudaFree(d_sc_ptrs); cudaFree(d_si_ptrs);
    cudaFree(d_dummy_pool); cudaFree(d_miss_cnt); cudaFree(d_ts);
    cudaFree(d_evicted); cudaFree(d_misses); cudaFree(d_slots); cudaFree(d_count); cudaFree(d_keys);

    const double avg_miss = double(total_misses) / double(num_steps - warmup);
    const double hit_pct = 100.0 * (1.0 - double(total_misses) / double(total_queries));
    const double plan_p50 = percentile(plan_samples, 50.0);
    const double plan_p99 = percentile(plan_samples, 99.0);
    const double avg_exp = std::accumulate(step_exposed_samples.begin(), step_exposed_samples.end(), 0.0)
                         / double(step_exposed_samples.size());

    const char* names[3] = {"MFlashKV_GPU_PureLRU", "TandemKV_CPU_LRU", "TandemKV_CPU_RadixTree"};
    return {names[mode], plan_p50, plan_p99, cpu_us, hit_pct, avg_miss, avg_exp};
}

} // namespace

extern "C" {

void* mflashkv_radix_create(int num_keys, int num_slots, uint32_t reserve, int max_keys_per_step, int gpu_id, int numa_node) {
    cudaSetDevice(gpu_id);
    auto* eng = new CpuAsyncRadixEngine();
    eng->init(num_keys, num_slots, reserve, max_keys_per_step, numa_node);
    return eng;
}

int32_t mflashkv_radix_insert_prefix(void* h, const int32_t* blocks, int len) {
    return static_cast<CpuAsyncRadixEngine*>(h)->insert_prefix(blocks, len);
}

void mflashkv_radix_inc_lock(void* h, int32_t node_id) {
    static_cast<CpuAsyncRadixEngine*>(h)->inc_lock_ref(node_id);
}

void mflashkv_radix_dec_lock(void* h, int32_t node_id) {
    static_cast<CpuAsyncRadixEngine*>(h)->dec_lock_ref(node_id);
}

void mflashkv_radix_destroy(void* h) {
    delete static_cast<CpuAsyncRadixEngine*>(h);
}

} // extern "C"

int main(int argc, char** argv) {
    int gpu_id = 7;
    int cpu_core = 100;
    int numa_node = 1;
    int num_steps = 144; // 24 warmup + 120 measured steps (5 full 24-step serving cycles!)
    uint64_t compute_us = 1500;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_id = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--core") == 0 && i + 1 < argc) cpu_core = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--numa") == 0 && i + 1 < argc) numa_node = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) num_steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--compute-us") == 0 && i + 1 < argc) compute_us = std::strtoull(argv[++i], nullptr, 10);
    }

    std::printf("workload,engine,plan_p50_us,plan_p99_us,cpu_maint_us,hit_rate_pct,avg_misses,avg_exposed_local_us\n");
    for (const std::string& wl_name : {"control_flat", "tot_unpinned", "agent_tool_pin", "rag_burst_mixed"}) {
        TraceWorkload w = build_workload(wl_name, num_steps);
        for (int mode = 0; mode < 3; ++mode) {
            EvalSummary s = run_engine_eval(w, mode, gpu_id, cpu_core, numa_node, compute_us);
            std::printf("%s,%s,%.2f,%.2f,%.2f,%.2f,%.1f,%.2f\n",
                        wl_name.c_str(), s.engine_name,
                        s.plan_p50_us, s.plan_p99_us, s.cpu_maint_us,
                        s.hit_rate_pct, s.avg_misses_per_step, s.est_exposed_local_us);
            std::fflush(stdout);
        }
    }
    return 0;
}
