#include "hybrid_async_lru.cuh"
#include <memory>
#include <vector>

namespace mflashkv::cpu_spdk {

enum class HostPolicyMirror : uint32_t { Batch = 0, Streaming = 1 };

struct CpuSpdkSession {
    std::vector<seasonzeng::SharedNvmeLink> hw_links;
    std::vector<seasonzeng::cpu_driver::CpuSpdkLinkContext> ctxs;
    seasonzeng::cpu_driver::CpuSpdkWorkerPool pool;
};

int create_session(CpuSpdkSession** out, const char* sock_or_direct_uri, int num_links,
                   int gpu_id, int numa_node, int spdk_workers,
                   const int* spdk_cores, seasonzeng::cpu_driver::CpuFinishPolicy policy) {
    if (!out || !sock_or_direct_uri || num_links <= 0 || spdk_workers <= 0 || !spdk_cores) return -22;
    try {
        auto s = std::make_unique<CpuSpdkSession>();
        s->hw_links.resize(size_t(num_links));
        s->ctxs.resize(size_t(num_links));
        std::vector<seasonzeng::cpu_driver::CpuSpdkLinkContext*> ptrs;
        for (int k = 0; k < num_links; ++k) {
            s->hw_links[size_t(k)].open(sock_or_direct_uri, uint32_t(k), gpu_id);
            s->ctxs[size_t(k)].init(&s->hw_links[size_t(k)], numa_node);
            ptrs.push_back(&s->ctxs[size_t(k)]);
        }
        std::vector<int> cores(spdk_cores, spdk_cores + spdk_workers);
        s->pool.start(ptrs, spdk_workers, cores, policy);
        *out = s.release();
        return 0;
    } catch (...) {
        return -5;
    }
}

mflashkv::IoLinkDevice* session_device_link(CpuSpdkSession* s, int link_idx) {
    if (!s || link_idx < 0 || size_t(link_idx) >= s->ctxs.size()) return nullptr;
    return s->ctxs[size_t(link_idx)].d_link;
}

uint64_t session_link_blocks(const CpuSpdkSession* s, int link_idx) {
    if (!s || link_idx < 0 || size_t(link_idx) >= s->hw_links.size()) return 0;
    return s->hw_links[size_t(link_idx)].total_4k_blocks;
}

int submit_batches_host(const mflashkv::IoBatch* d_batches, unsigned batch_count, cudaStream_t stream,
                        mflashkv::Operation op, seasonzeng::cpu_driver::CpuFinishPolicy policy) {
    return seasonzeng::cpu_driver::submit_batches(d_batches, batch_count, stream, op, policy);
}

int finish_batches_host(const mflashkv::IoBatch* d_batches, unsigned batch_count, cudaStream_t stream,
                        seasonzeng::cpu_driver::CpuFinishPolicy policy) {
    return seasonzeng::cpu_driver::finish_batches(d_batches, batch_count, stream, policy);
}

void destroy_session(CpuSpdkSession* s) {
    if (!s) return;
    s->pool.stop();
    for (size_t k = 0; k < s->ctxs.size(); ++k) {
        s->ctxs[k].destroy();
        s->hw_links[k].close(false);
    }
    delete s;
}

} // namespace mflashkv::cpu_spdk

namespace mflashkv::hybrid_lru {

struct HybridLruHandle {
    seasonzeng::hybrid_lru::CpuAsyncLruEngine engine;
};

int create_hybrid_lru(HybridLruHandle** out, int num_keys, int num_slots,
                      uint32_t target_reserve, int max_keys_per_step, int numa_node) {
    if (!out) return -22;
    try {
        auto h = std::make_unique<HybridLruHandle>();
        h->engine.init(num_keys, num_slots, target_reserve, max_keys_per_step, numa_node);
        *out = h.release();
        return 0;
    } catch (...) {
        return -5;
    }
}

int seed_hybrid_lru(HybridLruHandle* h, const int32_t* warm_keys, int seed_count) {
    if (!h) return -22;
    try {
        h->engine.seed(warm_keys, seed_count);
        return 0;
    } catch (...) {
        return -5;
    }
}

int start_hybrid_lru_worker(HybridLruHandle* h, int cpu_core) {
    if (!h) return -22;
    try {
        h->engine.start_worker(cpu_core);
        return 0;
    } catch (...) {
        return -5;
    }
}

int enqueue_plan_critical(HybridLruHandle* h, const int32_t* d_keys, const int32_t* d_count,
                          int32_t* d_out_slots, bool* d_out_misses,
                          uint8_t* hbm_pool, uint32_t num_links,
                          uint32_t* const* d_stripe_counts_ptrs,
                          mflashkv::IoRequest* const* d_stripe_items_ptrs,
                          uint64_t lba_mask, cudaStream_t main_stream) {
    if (!h) return -22;
    try {
        h->engine.enqueue_gpu_plan_critical(d_keys, d_count, d_out_slots, d_out_misses,
                                            hbm_pool, num_links, d_stripe_counts_ptrs,
                                            d_stripe_items_ptrs, lba_mask, main_stream);
        return 0;
    } catch (...) {
        return -5;
    }
}

int enqueue_fork_async_log(HybridLruHandle* h, const int32_t* d_count, cudaStream_t main_stream) {
    if (!h) return -22;
    try {
        h->engine.enqueue_fork_async_log(d_count, main_stream);
        return 0;
    } catch (...) {
        return -5;
    }
}

int enqueue_join_async_log(HybridLruHandle* h, cudaStream_t main_stream) {
    if (!h) return -22;
    try {
        h->engine.enqueue_join_async_log(main_stream);
        return 0;
    } catch (...) {
        return -5;
    }
}

double avg_cpu_maint_us(const HybridLruHandle* h) {
    return h ? h->engine.avg_cpu_maint_us() : 0.0;
}

void destroy_hybrid_lru(HybridLruHandle* h) {
    delete h;
}

} // namespace mflashkv::hybrid_lru
