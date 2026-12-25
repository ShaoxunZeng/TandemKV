#pragma once
// Public SDK header for ~35-line GPU Fast Directory Lookup + Lazy Cold-Slot Pop + CPU Async LRU Eviction.
// Designed to bridge zero-stall GPU CUDA Graph KV prefetching (< 10 us critical-path plan) with
// host-side eviction schedulers (e.g., SGLang / vLLM RadixCache, reference-counted prefix pinning).

#include "mflashkv/batch.hpp"
#include <cuda_runtime.h>
#include <cstdint>

#ifdef __CUDACC__
#include "../../src/cpu_spdk/hybrid_async_lru.cuh"

namespace mflashkv::hybrid_lru {
using HybridFreeEntry        = seasonzeng::hybrid_lru::HybridFreeEntry;
using HybridLruSharedChannel = seasonzeng::hybrid_lru::HybridLruSharedChannel;
using HybridLruDeviceState   = seasonzeng::hybrid_lru::HybridLruDeviceState;
using CpuAsyncLruEngine      = seasonzeng::hybrid_lru::CpuAsyncLruEngine;
} // namespace mflashkv::hybrid_lru

#else

namespace mflashkv::hybrid_lru {

struct HybridLruHandle;

int create_hybrid_lru(HybridLruHandle** out, int num_keys, int num_slots,
                      uint32_t target_reserve, int max_keys_per_step, int numa_node = 1);
int seed_hybrid_lru(HybridLruHandle* h, const int32_t* warm_keys, int seed_count);
int start_hybrid_lru_worker(HybridLruHandle* h, int cpu_core);
int enqueue_plan_critical(HybridLruHandle* h, const int32_t* d_keys, const int32_t* d_count,
                          int32_t* d_out_slots, bool* d_out_misses,
                          uint8_t* hbm_pool, uint32_t num_links,
                          uint32_t* const* d_stripe_counts_ptrs,
                          mflashkv::IoRequest* const* d_stripe_items_ptrs,
                          uint64_t lba_mask, cudaStream_t main_stream);
int enqueue_fork_async_log(HybridLruHandle* h, const int32_t* d_count, cudaStream_t main_stream);
int enqueue_join_async_log(HybridLruHandle* h, cudaStream_t main_stream);
double avg_cpu_maint_us(const HybridLruHandle* h);
void destroy_hybrid_lru(HybridLruHandle* h);

} // namespace mflashkv::hybrid_lru
#endif
