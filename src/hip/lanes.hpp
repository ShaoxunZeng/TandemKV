#pragma once
// Lane coordination shared by the HIP device transports.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace mflashkv::hip::detail {
inline constexpr uint32_t kLanes = 32;
// Block-shared words the lanes of one link use to agree on a value.
struct Scratch {
    uint32_t flag;
    uint32_t prefix;
    uint32_t errors;
    uint64_t wide;
};
// One block of lanes serves one link. Lane 0 leads: it alone rings doorbells.
struct Lanes {
    uint32_t rank, size;
    Scratch* shared;
};
__device__ inline Lanes group(Scratch* shared) {
    return {threadIdx.x, blockDim.x, shared};
}
// Every lane of the block reaches each barrier: the callers branch only on
// values that are identical across the block.
__device__ inline void sync() {
    __syncthreads();
}
__device__ inline bool any(const Lanes& L, bool value) {
    if (!L.rank)
        L.shared->flag = 0;
    sync();
    if (value)
        atomicOr(&L.shared->flag, 1u);
    sync();
    const bool result = L.shared->flag != 0;
    sync();
    return result;
}
// The leader's value, on every lane.
__device__ inline uint64_t bcast(const Lanes& L, uint64_t value) {
    if (!L.rank)
        L.shared->wide = value;
    sync();
    const uint64_t result = L.shared->wide;
    sync();
    return result;
}
__device__ inline uint32_t umin(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}
// Split so the multiply cannot overflow 64 bits at any counter value.
__device__ inline uint64_t now_ns(uint64_t wall_clock_hz) {
    const uint64_t ticks = wall_clock64();
    return ticks / wall_clock_hz * 1000000000ULL + ticks % wall_clock_hz * 1000000000ULL / wall_clock_hz;
}
} // namespace mflashkv::hip::detail
