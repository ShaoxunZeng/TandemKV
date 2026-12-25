// Real Dual-SSD NVMe + MFlashKV Figure 8 Multi-Stream Public-Trace Benchmark for SGLang RadixTree vs Flat LRU:
//   1. MFlashKV_GPU_PureLRU        : Official GPU PureLRU + Official GPU-Direct NVMe (Pipelined)
//   2. TandemKV_CPU_FlatLRU        : Flat HBM Table + Async CPU Flat LRU + 1-core CPU SPDK + AsyncTMA
//   3. TandemKV_CPU_Radix_Unpinned : Flat HBM Table + Async CPU SGLang RadixTree (lock_ref = 0) + 1-core CPU SPDK + AsyncTMA
//   4. TandemKV_CPU_RadixTree      : Flat HBM Table + Async CPU SGLang RadixTree (lock_ref > 0) + 1-core CPU SPDK + AsyncTMA
//
// Replays three real open-source production KV-cache traces inside the exact 3-stream Figure 8 captured CUDA Graph
// (main_stream + sel_stream + kv_stream) over physical Dual-SSD NVMe queues (/tmp/mflashkv_qid.sock):
//   - mooncake_conv      : Moonshot AI Kimi online conversation trace (FAST'25, traces/conversation_trace.jsonl)
//   - mooncake_toolagent : Moonshot AI Kimi online tool & agent trace (FAST'25, traces/toolagent_trace.jsonl)
//   - bailian_qwencoder  : Alibaba Cloud Bailian Qwen online code-generation trace (ATC'25, traces/qwen_coder_blksz_16.jsonl)

#include "mflashkv/cpu_spdk.hpp"
#include "mflashkv/lru/cuda.hpp"
#include "hybrid_async_radix.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;
using namespace seasonzeng::hybrid_lru;

namespace {

__device__ __forceinline__ unsigned long long rx8_timer_ns() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__global__ void rx8_mark_kernel(unsigned long long* ts, int idx) {
    if (threadIdx.x == 0) ts[idx] = rx8_timer_ns();
}

__global__ void rx8_wait_ns_kernel(unsigned long long dur_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && dur_ns > 0) {
        const unsigned long long t0 = rx8_timer_ns();
        while (rx8_timer_ns() - t0 < dur_ns) {}
    }
}

__global__ void rx8_zero_counts_kernel(uint32_t num_links, uint32_t* const* counts) {
    if (threadIdx.x < num_links) *counts[threadIdx.x] = 0u;
}

__global__ void rx8_emit_stripes_kernel(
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

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

struct PublicTraceReq {
    double ts = 0.0;
    int in_len = 0;
    int out_len = 0;
    std::vector<int> hashes;
};

static double parse_num_field(const std::string& s, const char* key, double def_val = -1.0) {
    size_t p = s.find(key);
    if (p == std::string::npos) return def_val;
    p = s.find(':', p);
    if (p == std::string::npos) return def_val;
    ++p;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    return std::atof(s.c_str() + p);
}

static std::vector<PublicTraceReq> load_public_jsonl(const std::string& path, int max_lines) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open public trace file: " + path);
    }
    std::vector<PublicTraceReq> out;
    std::string line;
    while (int(out.size()) < max_lines && std::getline(in, line)) {
        if (line.size() < 10) continue;
        PublicTraceReq r;
        r.ts = parse_num_field(line, "\"timestamp\"", 0.0);
        r.in_len = int(parse_num_field(line, "\"input_length\"", 16));
        r.out_len = int(parse_num_field(line, "\"output_length\"", 32));
        size_t hp = line.find("\"hash_ids\"");
        if (hp == std::string::npos) continue;
        size_t lb = line.find('[', hp), rb = line.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) continue;
        const char* cur = line.c_str() + lb + 1;
        const char* end = line.c_str() + rb;
        while (cur < end) {
            while (cur < end && (*cur < '0' || *cur > '9') && *cur != '-') ++cur;
            if (cur >= end) break;
            char* nxt = nullptr;
            r.hashes.push_back(int(std::strtol(cur, &nxt, 10)));
            cur = nxt;
        }
        if (!r.hashes.empty()) out.push_back(std::move(r));
    }
    return out;
}

struct TraceWorkload {
    std::string name;
    int num_keys = 1048576;   // 1M 4-KiB blocks = 4.0 GiB logical KV address space (4 MiB flat HBM table)
    int num_slots = 65536;    // 64K 4-KiB HBM slots = 256 MiB HBM KV cache per layer
    uint32_t reserve = 26624; // > keys_per_step (19,200)
    int keys_per_step = 19200;
    size_t num_sessions = 0;
    size_t shared_blocks = 0;
    double avg_in_toks = 0.0;
    double avg_out_toks = 0.0;
    std::vector<int32_t> seed_keys;
    std::vector<std::vector<int32_t>> prefix_paths;
    std::vector<std::vector<int32_t>> step_queries;
};

struct PublicTraceSpec {
    std::string name;
    std::string rel_path;
    bool is_512_tok_block;
    int start_idx;
    int scan_reqs;
};

// Builds a 100% strictly causal (`j < i` only!) continuous-batching block-sparse decode replay from a public JSONL trace,
// then densely compacts all referenced 16-token (4 KiB) block IDs into [0 .. num_keys - 1].
TraceWorkload build_public_workload(const std::string& trace_dir, const PublicTraceSpec& spec, int num_steps) {
    const std::string full_path = trace_dir + "/" + spec.rel_path;
    auto raw_all = load_public_jsonl(full_path, spec.start_idx + spec.scan_reqs + 100);
    int end_idx = std::min(int(raw_all.size()), spec.start_idx + spec.scan_reqs);
    if (end_idx <= spec.start_idx + 100) {
        throw std::runtime_error("Insufficient requests in public trace: " + full_path);
    }
    std::vector<PublicTraceReq> pool(raw_all.begin() + spec.start_idx, raw_all.begin() + end_idx);

    std::unordered_map<uint64_t, int32_t> raw_id_map;
    raw_id_map.reserve(1 << 20);
    auto raw_gid = [&](uint32_t kind, uint32_t h, uint32_t s) -> int32_t {
        uint64_t key = (uint64_t(kind) << 48) | (uint64_t(h) << 16) | uint64_t(s);
        auto it = raw_id_map.find(key);
        if (it != raw_id_map.end()) return it->second;
        int32_t v = int32_t(raw_id_map.size());
        raw_id_map.emplace(key, v);
        return v;
    };

    TraceWorkload w;
    w.name = spec.name;

    std::unordered_map<int, int> past_freq; // Strictly causal: counts only requests j < i!
    std::unordered_set<int32_t> shared_blk_set;
    struct Session {
        std::vector<int32_t> trunk;
        std::vector<std::vector<int32_t>> turns;
        int avg_out_toks = 128;
    };
    std::unordered_map<int, size_t> anchor_to_sess;
    std::vector<Session> sessions;
    std::vector<std::vector<int32_t>> unshared_reqs;
    double sum_in = 0.0, sum_out = 0.0;

    for (size_t i = 0; i < pool.size(); ++i) {
        const PublicTraceReq& r = pool[i];
        sum_in += r.in_len;
        sum_out += r.out_len;
        const int nin = std::max(1, (r.in_len + 15) / 16);
        std::vector<int32_t> trunk_p, full_p, unsh_p;
        bool still_sh = true;
        int nonroot_sh = 0, anchor_h = -1;

        if (spec.is_512_tok_block) {
            for (size_t hi = 0; hi < r.hashes.size(); ++hi) {
                const int h = r.hashes[hi];
                if (past_freq[h] < 2) still_sh = false;
                if (still_sh && hi > 0) anchor_h = h;
                for (int s = 0; s < 32 && int(full_p.size()) < nin; ++s) {
                    const int32_t b = raw_gid(0, uint32_t(h), uint32_t(s));
                    full_p.push_back(b);
                    if (still_sh) {
                        trunk_p.push_back(b);
                        if (hi > 0) nonroot_sh++;
                    } else {
                        unsh_p.push_back(b);
                    }
                }
                if (int(full_p.size()) >= nin) break;
            }
        } else {
            for (size_t hi = 0; hi < r.hashes.size(); ++hi) {
                const int h = r.hashes[hi];
                if (past_freq[h] < 2) still_sh = false;
                if (still_sh && (hi % 16 == 15)) anchor_h = h;
                const int32_t b = raw_gid(0, uint32_t(h), 0);
                full_p.push_back(b);
                if (still_sh) {
                    trunk_p.push_back(b);
                    nonroot_sh++;
                } else {
                    unsh_p.push_back(b);
                }
            }
        }

        const int ng = std::max(2, (r.out_len + 15) / 16);
        for (int g = 0; g < ng; ++g) unsh_p.push_back(raw_gid(1, uint32_t(i), uint32_t(g)));

        if (nonroot_sh >= 32 && anchor_h >= 0) {
            auto it = anchor_to_sess.find(anchor_h);
            if (it == anchor_to_sess.end()) {
                int new_sh = 0;
                for (int32_t b : trunk_p) if (!shared_blk_set.count(b)) new_sh++;
                if (new_sh > 0 && int(shared_blk_set.size()) + new_sh <= 24576) {
                    for (int32_t b : trunk_p) shared_blk_set.insert(b);
                    anchor_to_sess[anchor_h] = sessions.size();
                    sessions.push_back({std::move(trunk_p), {std::move(full_p)}, r.out_len});
                }
            } else {
                sessions[it->second].turns.push_back(std::move(full_p));
            }
        } else if (!unsh_p.empty()) {
            unshared_reqs.push_back(std::move(unsh_p));
        }

        std::unordered_set<int> uh(r.hashes.begin(), r.hashes.end());
        for (int h : uh) past_freq[h]++;
    }

    for (size_t i = 0; i < pool.size(); ++i) {
        const int ng = std::max(4, (pool[i].out_len + 15) / 16);
        std::vector<int32_t> gp;
        for (int g = 0; g < ng; ++g) gp.push_back(raw_gid(4, uint32_t(i), uint32_t(g)));
        unshared_reqs.push_back(std::move(gp));
    }

    w.num_sessions = sessions.size();
    w.shared_blocks = shared_blk_set.size();
    w.avg_in_toks = sum_in / double(pool.size());
    w.avg_out_toks = sum_out / double(pool.size());

    std::vector<int32_t> raw_seed;
    raw_seed.reserve(w.num_slots);
    std::unordered_set<int32_t> ss;
    for (const auto& sg : sessions) {
        for (int32_t b : sg.trunk) {
            if (ss.insert(b).second && int(raw_seed.size()) < w.num_slots) raw_seed.push_back(b);
        }
    }
    size_t u_cur = 0;
    while (u_cur < unshared_reqs.size() && int(raw_seed.size()) < w.num_slots) {
        for (int32_t b : unshared_reqs[u_cur]) {
            if (!shared_blk_set.count(b) && ss.insert(b).second && int(raw_seed.size()) < w.num_slots)
                raw_seed.push_back(b);
        }
        u_cur++;
    }
    uint32_t fi = 0;
    while (int(raw_seed.size()) < w.num_slots) {
        int32_t b = raw_gid(2, fi++, 0);
        if (ss.insert(b).second) raw_seed.push_back(b);
    }

    std::vector<int32_t> active_win;
    for (int32_t b : raw_seed) if (!shared_blk_set.count(b)) active_win.push_back(b);

    std::vector<std::vector<int32_t>> raw_queries;
    raw_queries.reserve(num_steps);
    uint32_t gen_id = 0;

    for (int step = 0; step < num_steps; ++step) {
        std::unordered_set<int32_t> dedup_set;
        dedup_set.reserve(w.keys_per_step * 2);
        std::vector<int32_t> ql;
        ql.reserve(w.keys_per_step);
        auto addk = [&](int32_t k) {
            if (dedup_set.insert(k).second) ql.push_back(k);
        };

        // 1. Staggered per-session active sparse decode + multi-turn arrivals
        for (size_t si = 0; si < sessions.size(); ++si) {
            const auto& sg = sessions[si];
            const int period = 22 + (std::max(16, sg.avg_out_toks) % 17);
            const int local_s = (step + int(si) * 7) % period;

            if (local_s >= 4 && local_s < 16) {
                for (size_t j = 0; j < sg.trunk.size(); j += 32) addk(sg.trunk[j]);
            }
            if (local_s < 4) {
                const auto& turn_blks = sg.turns[(step / period) % sg.turns.size()];
                const int ph = local_s % 2;
                for (size_t j = ph; j < turn_blks.size() && int(ql.size()) < 11000; j += 2) {
                    if (shared_blk_set.count(turn_blks[j]) || (local_s == 0 && j % 4 == 0))
                        addk(turn_blks[j]);
                }
            }
        }

        // 2. Arriving unshared / single-turn decode blocks from the real public trace
        const int reqs_per_step = spec.is_512_tok_block ? 8 : 36;
        std::vector<int32_t> newly_arrived;
        for (int r = 0; r < reqs_per_step; ++r) {
            if (u_cur < unshared_reqs.size()) {
                for (int32_t b : unshared_reqs[u_cur]) {
                    if (!dedup_set.count(b) && !shared_blk_set.count(b)) {
                        addk(b);
                        newly_arrived.push_back(b);
                    }
                    if (int(newly_arrived.size()) >= 2100) break;
                }
                u_cur++;
            } else {
                for (int g = 0; g < 48 && int(newly_arrived.size()) < 2100; ++g) {
                    const int32_t nb = raw_gid(5, gen_id++, 0);
                    addk(nb);
                    newly_arrived.push_back(nb);
                }
            }
            if (int(newly_arrived.size()) >= 2100) break;
        }

        // 3. Active decode batch window fills up to 19,200 queried blocks/step
        for (int idx = int(active_win.size()) - 1; idx >= 0 && int(ql.size()) < w.keys_per_step; --idx)
            addk(active_win[idx]);
        active_win.insert(active_win.end(), newly_arrived.begin(), newly_arrived.end());

        if (int(ql.size()) > w.keys_per_step) ql.resize(w.keys_per_step);
        std::mt19937 rng(101000 + step);
        std::shuffle(ql.begin(), ql.end(), rng);
        raw_queries.push_back(std::move(ql));
    }

    // Densely remap only referenced block IDs into [0 .. compact_n - 1] (< 1,048,576 = 4 MiB HBM directory)
    std::unordered_map<int32_t, int32_t> compact_map;
    compact_map.reserve(350000);
    auto cmap = [&](int32_t old_k) -> int32_t {
        auto it = compact_map.find(old_k);
        if (it != compact_map.end()) return it->second;
        const int32_t nk = int32_t(compact_map.size());
        compact_map.emplace(old_k, nk);
        return nk;
    };

    w.seed_keys.reserve(raw_seed.size());
    for (int32_t k : raw_seed) w.seed_keys.push_back(cmap(k));

    w.prefix_paths.reserve(sessions.size());
    for (const auto& sg : sessions) {
        std::vector<int32_t> p;
        p.reserve(sg.trunk.size());
        for (int32_t k : sg.trunk) p.push_back(cmap(k));
        w.prefix_paths.push_back(std::move(p));
    }

    w.step_queries.reserve(raw_queries.size());
    for (const auto& rq : raw_queries) {
        std::vector<int32_t> cq;
        cq.reserve(rq.size());
        for (int32_t k : rq) cq.push_back(cmap(k));
        w.step_queries.push_back(std::move(cq));
    }

    if (int(compact_map.size()) > w.num_keys) {
        w.num_keys = 1;
        while (w.num_keys < int(compact_map.size())) w.num_keys <<= 1;
    }
    return w;
}

} // namespace

int main(int argc, char** argv) {
    std::string sock = "/tmp/mflashkv_qid.sock";
    std::string trace_dir = "traces";
    int gpu_id = 4, spdk_core = 56, lru_core = 58, numa_node = 1, num_steps = 96; // 24 warmup + 72 measured steps
    uint64_t gap_us = 1500, a2a_us = 100;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sock" && i + 1 < argc) sock = argv[++i];
        else if (a == "--trace-dir" && i + 1 < argc) trace_dir = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu_id = std::stoi(argv[++i]);
        else if (a == "--spdk-core" && i + 1 < argc) spdk_core = std::stoi(argv[++i]);
        else if (a == "--lru-core" && i + 1 < argc) lru_core = std::stoi(argv[++i]);
        else if (a == "--numa" && i + 1 < argc) numa_node = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) num_steps = std::stoi(argv[++i]);
        else if (a == "--gap-us" && i + 1 < argc) gap_us = std::stoull(argv[++i]);
        else if (a == "--a2a-us" && i + 1 < argc) a2a_us = std::stoull(argv[++i]);
    }

    try {
        // Bind coordinator thread to an isolated core away from spdk_core and lru_core
        {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            int coord_core = (spdk_core != 62 && lru_core != 62) ? 62 : 60;
            CPU_SET(coord_core, &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        }

        check_cuda(cudaSetDevice(gpu_id));
        constexpr int kLinks = 4;
        std::vector<SharedNvmeLink> hw_links(kLinks);
        std::vector<CpuSpdkLinkContext> spdk_ctxs(kLinks);
        uint64_t min_blocks = UINT64_MAX;
        for (int k = 0; k < kLinks; ++k) {
            hw_links[k].open(sock.c_str(), uint32_t(k), gpu_id);
            spdk_ctxs[k].init(&hw_links[k], numa_node);
            min_blocks = std::min(min_blocks, hw_links[k].total_4k_blocks);
        }
        uint64_t p2 = 1;
        while ((p2 << 1) <= std::min<uint64_t>(1ULL << 24, min_blocks)) p2 <<= 1;
        const uint64_t lba_mask = p2 - 1ULL;

        int least_p = 0, greatest_p = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_p, &greatest_p));
        cudaStream_t main_s, sel_s, kv_s;
        check_cuda(cudaStreamCreateWithPriority(&main_s, cudaStreamNonBlocking, least_p));
        check_cuda(cudaStreamCreateWithPriority(&sel_s, cudaStreamNonBlocking, greatest_p));
        check_cuda(cudaStreamCreateWithPriority(&kv_s, cudaStreamNonBlocking, greatest_p));

        cudaEvent_t ev_pre_moe, ev_l1_start, ev_pre_a2a, ev_plan, ev_kv;
        for (cudaEvent_t* ep : {&ev_pre_moe, &ev_l1_start, &ev_pre_a2a, &ev_plan, &ev_kv})
            check_cuda(cudaEventCreateWithFlags(ep, cudaEventDisableTiming));

        const uint64_t l2_moe_us = std::max<uint64_t>(200, uint64_t(0.60 * double(gap_us)));
        const uint64_t indexer_us = l2_moe_us - std::max<uint64_t>(35, a2a_us);
        const uint64_t l1_cmp_us = gap_us - a2a_us;

        uint8_t* d_hbm_pool = nullptr;
        check_cuda(cudaMalloc(&d_hbm_pool, 65536ULL * kBlockBytes));
        unsigned long long *d_mt = nullptr, *d_st = nullptr;
        check_cuda(cudaMalloc(&d_mt, 5 * sizeof(unsigned long long)));
        check_cuda(cudaMalloc(&d_st, 4 * sizeof(unsigned long long)));

        // Measure No-KV Main path baseline inside captured CUDA Graph
        double ref_full_us = 0.0;
        {
            cudaGraph_t g; cudaGraphExec_t ex;
            check_cuda(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeThreadLocal));
            rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 0);
            rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(l2_moe_us * 1000ULL);
            rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 1);
            rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(l1_cmp_us * 1000ULL);
            rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 2);
            rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(a2a_us * 1000ULL);
            rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 4);
            check_cuda(cudaStreamEndCapture(main_s, &g));
            check_cuda(cudaGraphInstantiate(&ex, g, 0));
            std::vector<double> fv;
            for (int s = 0; s < 40; ++s) {
                check_cuda(cudaGraphLaunch(ex, main_s));
                unsigned long long mt[5]{};
                check_cuda(cudaMemcpyAsync(mt, d_mt, sizeof(mt), cudaMemcpyDeviceToHost, main_s));
                check_cuda(cudaStreamSynchronize(main_s));
                if (s >= 10) fv.push_back(double(mt[4] - mt[0]) / 1000.0);
            }
            ref_full_us = pct(fv, 50.0);
            cudaGraphExecDestroy(ex); cudaGraphDestroy(g);
        }

        const std::vector<PublicTraceSpec> specs = {
            {"mooncake_conv",      "conversation_trace.jsonl", true,  500,   4500},
            {"mooncake_toolagent", "toolagent_trace.jsonl",    true,  18000, 4500},
            {"bailian_qwencoder",  "qwen_coder_blksz_16.jsonl", false, 0,    2330},
        };

        std::puts("workload,engine,plan_p50_us,cpu_maint_us,hit_rate_pct,avg_misses,avg_exposed_fig8_us,p50_exposed_fig8_us");

        for (const auto& spec : specs) {
            TraceWorkload w = build_public_workload(trace_dir, spec, num_steps);
            std::fprintf(stderr, "[Trace %s] sessions=%zu shared_4k_blocks=%zu avg_in=%.0f avg_out=%.0f num_keys=%d\n",
                         w.name.c_str(), w.num_sessions, w.shared_blocks, w.avg_in_toks, w.avg_out_toks, w.num_keys);
            const int warmup = 24;

            int32_t *d_keys = nullptr, *d_count = nullptr, *d_slots = nullptr, *d_evicted = nullptr;
            bool* d_misses = nullptr;
            check_cuda(cudaMalloc(&d_keys, size_t(w.keys_per_step) * sizeof(int32_t)));
            check_cuda(cudaMalloc(&d_count, sizeof(int32_t)));
            check_cuda(cudaMemcpy(d_count, &w.keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
            check_cuda(cudaMalloc(&d_slots, size_t(w.keys_per_step) * sizeof(int32_t)));
            check_cuda(cudaMalloc(&d_misses, size_t(w.keys_per_step) * sizeof(bool)));
            check_cuda(cudaMalloc(&d_evicted, size_t(w.keys_per_step) * sizeof(int32_t)));

            std::vector<IoRequest*> d_si(kLinks);
            std::vector<uint32_t*> d_sc(kLinks);
            std::vector<IoStatus*> d_sr(kLinks);
            for (int k = 0; k < kLinks; ++k) {
                check_cuda(cudaMalloc(&d_si[k], size_t(w.keys_per_step) * sizeof(IoRequest)));
                check_cuda(cudaMalloc(&d_sc[k], sizeof(uint32_t)));
                check_cuda(cudaMalloc(&d_sr[k], size_t(w.keys_per_step) * sizeof(IoStatus)));
            }
            IoRequest** d_si_ptrs = nullptr;
            uint32_t** d_sc_ptrs = nullptr;
            IoBatch* d_batches = nullptr;
            check_cuda(cudaMalloc(&d_si_ptrs, kLinks * sizeof(IoRequest*)));
            check_cuda(cudaMalloc(&d_sc_ptrs, kLinks * sizeof(uint32_t*)));
            check_cuda(cudaMalloc(&d_batches, kLinks * sizeof(IoBatch)));
            check_cuda(cudaMemcpy(d_si_ptrs, d_si.data(), kLinks * sizeof(IoRequest*), cudaMemcpyHostToDevice));
            check_cuda(cudaMemcpy(d_sc_ptrs, d_sc.data(), kLinks * sizeof(uint32_t*), cudaMemcpyHostToDevice));

            const char* names[4] = {
                "MFlashKV_GPU_PureLRU",
                "TandemKV_CPU_FlatLRU",
                "TandemKV_CPU_Radix_Unpinned",
                "TandemKV_CPU_RadixTree"
            };
            for (int mode = 0; mode < 4; ++mode) {
                const bool use_cpu = (mode > 0);
                const bool is_radix = (mode >= 2);
                const bool pin_sessions = (mode == 3);

                std::vector<IoBatch> hb(kLinks);
                for (int k = 0; k < kLinks; ++k) {
                    IoLinkDevice* lp = use_cpu
                        ? static_cast<IoLinkDevice*>(spdk_ctxs[k].d_link)
                        : static_cast<IoLinkDevice*>(hw_links[k].d_link);
                    hb[k] = {lp, {d_si[k], d_sc[k], uint32_t(w.keys_per_step)}, d_sr[k]};
                }
                check_cuda(cudaMemcpy(d_batches, hb.data(), kLinks * sizeof(IoBatch), cudaMemcpyHostToDevice));

                mflashkv::cuda::PureLRU* gpu_lru = nullptr;
                CpuAsyncLruEngine flat_cpu;
                CpuAsyncRadixEngine radix_cpu;

                if (mode == 0) {
                    check_cuda(mflashkv::cuda::create_lru(&gpu_lru, w.num_keys, w.num_slots));
                    check_cuda(mflashkv::cuda::seed_lru(gpu_lru, w.seed_keys.data(), w.num_slots));
                    for (int k = 0; k < kLinks; ++k) hw_links[k].push_cursor_to_gpu();
                } else if (mode == 1) {
                    flat_cpu.init(w.num_keys, w.num_slots, w.reserve, w.keys_per_step, numa_node);
                    flat_cpu.seed(w.seed_keys.data(), w.num_slots);
                    flat_cpu.start_worker(lru_core);
                } else {
                    radix_cpu.init(w.num_keys, w.num_slots, w.reserve, w.keys_per_step, numa_node);
                    std::vector<int32_t> nodes;
                    nodes.reserve(w.prefix_paths.size());
                    for (const auto& p : w.prefix_paths)
                        nodes.push_back(radix_cpu.insert_prefix(p.data(), int(p.size())));
                    if (pin_sessions) {
                        for (int32_t nid : nodes) radix_cpu.inc_lock_ref(nid);
                    }
                    radix_cpu.seed(w.seed_keys.data(), w.num_slots);
                    radix_cpu.start_worker(lru_core);
                }

                CpuSpdkWorkerPool spdk_pool;
                std::vector<CpuSpdkLinkContext*> spdk_ptrs;
                if (use_cpu) {
                    for (int k = 0; k < kLinks; ++k) {
                        spdk_ctxs[k].reset_telemetry();
                        spdk_ptrs.push_back(&spdk_ctxs[k]);
                    }
                    spdk_pool.start(spdk_ptrs, 1, {spdk_core}, CpuFinishPolicy::AsyncTma);
                }

                cudaGraph_t g; cudaGraphExec_t ex;
                check_cuda(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeThreadLocal));
                rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 0);
                check_cuda(cudaEventRecord(ev_pre_moe, main_s));

                check_cuda(cudaStreamWaitEvent(sel_s, ev_pre_moe, 0));
                rx8_wait_ns_kernel<<<1, 32, 0, sel_s>>>(indexer_us * 1000ULL);
                rx8_mark_kernel<<<1, 1, 0, sel_s>>>(d_st, 0);
                if (mode == 0) {
                    rx8_zero_counts_kernel<<<1, 32, 0, sel_s>>>(kLinks, d_sc_ptrs);
                    check_cuda(mflashkv::cuda::access_lru(gpu_lru, d_keys, d_count, w.num_slots, d_slots, d_misses, d_evicted, sel_s));
                    rx8_emit_stripes_kernel<<<64, 256, 0, sel_s>>>(d_keys, d_count, d_slots, d_misses, d_hbm_pool, kLinks, d_sc_ptrs, d_si_ptrs, lba_mask);
                } else if (mode == 1) {
                    flat_cpu.enqueue_gpu_plan_critical(d_keys, d_count, d_slots, d_misses, d_hbm_pool, kLinks, d_sc_ptrs, d_si_ptrs, lba_mask, sel_s);
                } else {
                    radix_cpu.enqueue_gpu_plan_critical(d_keys, d_count, d_slots, d_misses, d_hbm_pool, kLinks, d_sc_ptrs, d_si_ptrs, lba_mask, sel_s);
                }
                rx8_mark_kernel<<<1, 1, 0, sel_s>>>(d_st, 1);
                check_cuda(cudaEventRecord(ev_plan, sel_s));

                rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(l2_moe_us * 1000ULL);
                rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 1);
                check_cuda(cudaEventRecord(ev_l1_start, main_s));
                rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(l1_cmp_us * 1000ULL);
                rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 2);
                check_cuda(cudaEventRecord(ev_pre_a2a, main_s));
                rx8_wait_ns_kernel<<<1, 32, 0, main_s>>>(a2a_us * 1000ULL);
                rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 3);

                check_cuda(cudaStreamWaitEvent(kv_s, ev_plan, 0));
                check_cuda(cudaStreamWaitEvent(kv_s, ev_l1_start, 0));
                if (!use_cpu) mflashkv::cuda::submit_batches(d_batches, kLinks, kv_s, Operation::Read);
                else seasonzeng::cpu_driver::submit_batches(d_batches, kLinks, kv_s, Operation::Read, CpuFinishPolicy::AsyncTma);
                if (mode == 1) flat_cpu.enqueue_fork_async_log(d_count, kv_s);
                if (is_radix)  radix_cpu.enqueue_fork_async_log(d_count, kv_s);

                check_cuda(cudaStreamWaitEvent(kv_s, ev_pre_a2a, 0));
                if (!use_cpu) mflashkv::cuda::finish_batches(d_batches, kLinks, kv_s, mflashkv::cuda::ReadPolicy::Pipelined);
                else seasonzeng::cpu_driver::finish_batches(d_batches, kLinks, kv_s, CpuFinishPolicy::AsyncTma);
                check_cuda(cudaEventRecord(ev_kv, kv_s));

                check_cuda(cudaStreamWaitEvent(main_s, ev_kv, 0));
                rx8_mark_kernel<<<1, 1, 0, main_s>>>(d_mt, 4);
                if (mode == 1) flat_cpu.enqueue_join_async_log(main_s);
                if (is_radix)  radix_cpu.enqueue_join_async_log(main_s);
                check_cuda(cudaStreamEndCapture(main_s, &g));
                check_cuda(cudaGraphInstantiate(&ex, g, 0));

                std::vector<double> plan_v, exp_v;
                uint64_t tot_q = 0, tot_m = 0;
                for (int step = 0; step < num_steps; ++step) {
                    if (step == warmup) {
                        if (mode == 1) flat_cpu.reset_telemetry();
                        if (is_radix)  radix_cpu.reset_telemetry();
                    }
                    check_cuda(cudaMemcpyAsync(d_keys, w.step_queries[step].data(),
                                               size_t(w.keys_per_step) * sizeof(int32_t), cudaMemcpyHostToDevice, main_s));
                    check_cuda(cudaGraphLaunch(ex, main_s));
                    unsigned long long mt[5]{}, st[4]{};
                    check_cuda(cudaMemcpyAsync(mt, d_mt, sizeof(mt), cudaMemcpyDeviceToHost, main_s));
                    check_cuda(cudaMemcpyAsync(st, d_st, sizeof(st), cudaMemcpyDeviceToHost, main_s));
                    check_cuda(cudaStreamSynchronize(main_s));

                    if (step >= warmup) {
                        uint32_t sm = 0;
                        for (int k = 0; k < kLinks; ++k) {
                            uint32_t sc = 0;
                            check_cuda(cudaMemcpy(&sc, d_sc[k], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                            sm += sc;
                        }
                        tot_q += uint64_t(w.keys_per_step);
                        tot_m += uint64_t(sm);
                        plan_v.push_back(double(st[1] - st[0]) / 1000.0);
                        exp_v.push_back(std::max(0.0, double(mt[4] - mt[0]) / 1000.0 - ref_full_us));
                    }
                }

                double cpu_us = 0.0;
                if (use_cpu) spdk_pool.stop();
                else for (int k = 0; k < kLinks; ++k) { hw_links[k].pull_cursor_from_gpu(); hw_links[k].checkpoint_cursor(); }
                if (mode == 1) { flat_cpu.flush_and_stop(); cpu_us = flat_cpu.avg_cpu_maint_us(); flat_cpu.destroy(); }
                if (is_radix)  { radix_cpu.flush_and_stop(); cpu_us = radix_cpu.avg_cpu_maint_us(); radix_cpu.destroy(); }
                if (mode == 0) (void)mflashkv::cuda::destroy_lru(gpu_lru);
                cudaGraphExecDestroy(ex); cudaGraphDestroy(g);

                const double avg_m = double(tot_m) / double(num_steps - warmup);
                const double hit_pct = 100.0 * (1.0 - double(tot_m) / double(tot_q));
                const double avg_exp = std::accumulate(exp_v.begin(), exp_v.end(), 0.0) / double(exp_v.size());
                std::printf("%s,%s,%.2f,%.2f,%.2f,%.1f,%.2f,%.2f\n",
                            w.name.c_str(), names[mode], pct(plan_v, 50.0), cpu_us, hit_pct, avg_m,
                            avg_exp, pct(exp_v, 50.0));
                std::fflush(stdout);
            }

            for (int k = 0; k < kLinks; ++k) { cudaFree(d_si[k]); cudaFree(d_sc[k]); cudaFree(d_sr[k]); }
            cudaFree(d_si_ptrs); cudaFree(d_sc_ptrs); cudaFree(d_batches);
            cudaFree(d_evicted); cudaFree(d_misses); cudaFree(d_slots); cudaFree(d_count); cudaFree(d_keys);
        }

        for (int k = 0; k < kLinks; ++k) { spdk_ctxs[k].destroy(); hw_links[k].close(false); }
        cudaFree(d_hbm_pool); cudaFree(d_mt); cudaFree(d_st);
        for (cudaEvent_t e : {ev_pre_moe, ev_l1_start, ev_pre_a2a, ev_plan, ev_kv}) cudaEventDestroy(e);
        for (cudaStream_t s : {main_s, sel_s, kv_s}) cudaStreamDestroy(s);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
