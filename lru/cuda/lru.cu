#include <mflashkv/lru/cuda.hpp>
#include "lru.cuh"

#include <algorithm>
#include <climits>
#include <memory>
#include <new>

namespace mflashkv::cuda {
using namespace lru_detail;

struct PureLRU {
    Pool pool{};
    int num_keys, num_slots, max_ctas;
};

namespace {

// Empty slots precede the seeded keys. A permutation preserves physical
// placement when the caller has already filled noncontiguous slots.
__global__ void seed_pool(Pool p, int slots, int count, bool ordered) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = (slots + kBlockSize - 1) / kBlockSize;
    if (i < slots) {
        int slot = ordered ? p.block_slots[i] : i + count;
        if (slot >= slots)
            slot -= slots;
        p.block_slots[i] = slot;
        if (slot < count && p.slot_key[slot] >= 0)
            p.directory[p.slot_key[slot]] = make_int2(i, slot);
        else
            p.slot_key[slot] = -1;
    } else {
        p.block_slots[i] = -1;
    }
    if (i < p.num_descriptors) {
        p.block_counts[i] = min(kBlockSize, max(0, slots - i * kBlockSize));
        p.order[i] = i;
        p.free_blocks[i] = active + i;
    }
    if (i < kHeaderSize)
        p.scratch[i] = 0;
    if (i < kCountBuckets)
        p.scratch[kHeaderSize + p.num_descriptors + i] = -1;
    if (!i) {
        p.control[0] = active;
        p.control[1] = p.num_descriptors - active;
        p.control[2] = p.control[3] = 0;
    }
}

} // namespace

cudaError_t seed_lru(PureLRU* lru, const int* keys, int count, const int* order) {
    if (count < 0 || count > lru->num_slots)
        return cudaErrorInvalidValue;
    const Pool& p = lru->pool;
    auto rc = cudaMemset(p.directory, 0xff, lru->num_keys * sizeof(int2));
    if (rc != cudaSuccess)
        return rc;
    if (count) {
        rc = cudaMemcpy(p.slot_key, keys, count * sizeof(int), cudaMemcpyHostToDevice);
        if (rc != cudaSuccess)
            return rc;
    }
    if (order) {
        rc = cudaMemcpy(p.block_slots, order, lru->num_slots * sizeof(int), cudaMemcpyHostToDevice);
        if (rc != cudaSuccess)
            return rc;
    }
    seed_pool<<<p.num_descriptors, kBlockSize>>>(p, lru->num_slots, count, order != nullptr);
    rc = cudaGetLastError();
    return rc == cudaSuccess ? cudaStreamSynchronize(nullptr) : rc;
}

cudaError_t create_lru(PureLRU** out, int num_keys, int num_slots) {
    // The directory stores a signed 32-bit position in the descriptor array.
    const int64_t blocks = (int64_t(num_slots) + kBlockSize - 1) / kBlockSize;
    if (num_keys <= 0 || num_slots <= 0 || (4 * blocks + 8) * kBlockSize > INT_MAX)
        return cudaErrorInvalidValue;

    int dev, sms, occupancy;
    auto rc = cudaGetDevice(&dev);
    if (rc != cudaSuccess)
        return rc;
    rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (rc != cudaSuccess)
        return rc;
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, counted_access_kernel, kThreads, 0);
    if (rc != cudaSuccess)
        return rc;

    std::unique_ptr<PureLRU> lru(new (std::nothrow) PureLRU);
    if (!lru)
        return cudaErrorMemoryAllocation;
    lru->num_keys = num_keys;
    lru->num_slots = num_slots;
    lru->max_ctas = std::min(kMaxCtas, sms * occupancy);

    // Descriptors cover the cold order, its fragmentation and the new hot batch.
    // Keep the int2 merge queue aligned by placing the reverse map last.
    auto& p = lru->pool;
    const int d = 4 * blocks + 8;
    const size_t scratch = kHeaderSize + d + kCountBuckets + num_slots;
    const size_t words = 2 * size_t(num_keys) + d * kBlockSize + 4 * d + 4 + scratch + num_slots;
    rc = cudaMalloc(&p.directory, words * sizeof(int));
    if (rc != cudaSuccess)
        return rc;
    p.block_slots = reinterpret_cast<int*>(p.directory + num_keys);
    p.block_counts = p.block_slots + d * kBlockSize;
    p.order = p.block_counts + d;
    p.free_blocks = p.order + 2 * d;
    p.control = p.free_blocks + d;
    p.scratch = p.control + 4;
    p.slot_key = p.scratch + scratch;
    p.num_descriptors = d;
    rc = seed_lru(lru.get(), nullptr, 0);
    if (rc != cudaSuccess) {
        cudaFree(p.directory);
        return rc;
    }
    *out = lru.release();
    return cudaSuccess;
}

cudaError_t destroy_lru(PureLRU* lru) {
    if (!lru)
        return cudaSuccess;
    auto rc = cudaFree(lru->pool.directory);
    delete lru;
    return rc;
}

LruView lru_view(const PureLRU* lru) {
    return {lru->pool.directory};
}

cudaError_t access_lru(PureLRU* lru, const int* keys, const int* count, int capacity, int* slots,
                       bool* misses, int* evicted_keys, cudaStream_t stream) {
    Pool p = lru->pool;
    p.evicted_keys = evicted_keys;
    int limit = std::min(lru->num_slots, capacity);
    const int ctas = std::min(lru->max_ctas,
                              std::max((limit + kThreads - 1) / kThreads, (p.num_descriptors + 4095) / 4096));
    void* args[] = {&p, &keys, &slots, &misses, &limit, &count};
    return cudaLaunchCooperativeKernel(counted_access_kernel, ctas, kThreads, args, 0, stream);
}
} // namespace mflashkv::cuda
