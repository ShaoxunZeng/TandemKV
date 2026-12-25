#pragma once

#include <cuda_runtime_api.h>

namespace mflashkv::cuda {

// One metadata pool on the current GPU. The application owns the slot payloads.
struct PureLRU;

// A borrowed, read-only view for device code. Queries do not change recency.
struct LruView {
    const int2* directory;
#ifdef __CUDACC__
    __device__ int operator[](int key) const { return directory[key].y; } // -1 if absent
#endif
};

[[nodiscard]] cudaError_t create_lru(PureLRU** out, int num_keys, int num_slots);
[[nodiscard]] cudaError_t destroy_lru(PureLRU* lru);
LruView lru_view(const PureLRU* lru);

// Replace the pool contents from host arrays. keys[i] occupies slot i.
// Nonempty keys must be distinct and in [0, num_keys).
// By default slots [0, count) are dense, oldest first. For sparse seeds use
// -1 for holes and supply a permutation of all slots, empty first, then LRU to MRU.
// Pass nullptr and count 0 to clear the pool. Creation and seeding are synchronous.
[[nodiscard]] cudaError_t seed_lru(PureLRU* lru, const int* keys, int count, const int* order = nullptr);

// All arrays and count are on the GPU. The first *count keys must be distinct
// and in [0, num_keys). *count must fit both capacity and the pool. Hits keep
// their slots. Misses take the oldest unreferenced slots. Input order defines
// recency, last key newest. Concurrent misses can take those slots in any
// order. Optional evicted_keys gets -1 if no key was evicted for that input.
// Serialize operations on one pool and retire its graphs before destroying it.
[[nodiscard]] cudaError_t access_lru(PureLRU* lru, const int* keys, const int* count, int capacity,
                                     int* slots, bool* misses, int* evicted_keys, cudaStream_t stream);

} // namespace mflashkv::cuda
