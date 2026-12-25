#pragma once
#include "mflashkv/cuda_link.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace mflashkv::cuda::detail {
// Each CTA dedicates a warp to one link; its leader updates the queue doorbells.
struct Lanes {
    unsigned mask;
    uint32_t rank, size, leader;
};
__device__ __forceinline__ Lanes group() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const uint32_t size = blockDim.x >= 32 ? 32u : blockDim.x;
    return {size == 32 ? 0xffffffffu : (1u << size) - 1u, lane, size, 0u};
}
__device__ __forceinline__ void sync(const Lanes& L) {
    __syncwarp(L.mask);
}
// A broadcast is also a memory barrier among the lanes: the leader's queue
// updates that precede it are visible to the others afterwards (a shuffle
// alone orders execution, not memory).
__device__ __forceinline__ int bcast(const Lanes& L, int v) {
    sync(L);
    return __shfl_sync(L.mask, v, L.leader);
}
__device__ __forceinline__ uint64_t bcast(const Lanes& L, uint64_t v) {
    sync(L);
    return __shfl_sync(L.mask, (unsigned long long)v, L.leader);
}
__device__ inline uint64_t now_ns() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

__device__ inline nvme::Command block_command(const DeviceLink* q, Operation op, uint32_t slot,
                                              uint64_t block) {
    const auto& nv = q->remote.nvme;
    nvme::Command cmd{};
    nvme::fill_rw(cmd, op == Operation::Write ? nvme::kWrite : nvme::kRead,
                  nvme::advance_cid(q->state.nvme.next_cid, slot), nv.nsid, q->remote.memory.data_dma[slot],
                  nv.first_block + block, kBlockBytes / nv.lba_bytes);
    return cmd;
}

enum class WaveResult { Success, NvmeError, TransportError };

// Consume the valid prefix of this snapshot. CIDs, including wrapped ones,
// identify request slots independently of completion order.
template <class Load, class OnSuccess>
__device__ inline bool consume_cq(DeviceLink* q, const Lanes& L, const SubmitState& wave, uint32_t* seen,
                                  IoStatus* results, uint32_t& completed, uint32_t& errors, Load load,
                                  OnSuccess on_success) {
    auto& state = q->state.nvme;
    const uint32_t depth = q->remote.nvme.depth, head = state.cq_head, phase = state.cq_phase;
    uint32_t advance = 0;
    const uint32_t span = wave.count - completed;
    for (uint32_t round = 0; round < span; round += L.size) {
        const uint32_t pos = round + L.rank;
        uint64_t cqe = 0;
        if (pos < span)
            cqe = load(pos);
        const uint32_t status = cqe >> 48;
        const unsigned live =
            __ballot_sync(L.mask, pos < span && (status & 1) == (phase ^ (head + pos >= depth)));
        const unsigned prefix = ~live ? __ffs(~live) - 1 : 32u;
        const bool take = L.rank < prefix;
        const uint32_t i = nvme::cid_slot(uint16_t(cqe >> 32), wave.base_cid);
        bool bad = take &&
                   (uint16_t(cqe >> 16) != q->remote.nvme.qid || uint16_t(cqe) >= depth || i >= wave.count);
        if (take && !bad) {
            const uint32_t bit = 1u << (i % 32);
            bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
        }
        if (__any_sync(L.mask, bad)) {
            sync(L);
            return false;
        }
        if (take && (status >> 1))
            results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
        on_success(i, take && !(status >> 1));
        errors += __popc(__ballot_sync(L.mask, take && (status >> 1)));
        advance += prefix;
        if (prefix < L.size)
            break;
    }
    completed += advance;
    sync(L);
    if (!L.rank) {
        state.cq_head = nvme::ring_advance(head, advance, depth);
        state.cq_phase = phase ^ (head + advance >= depth);
    }
    sync(L);
    return true;
}

} // namespace mflashkv::cuda::detail
