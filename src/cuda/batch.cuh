#pragma once
#include "rdma.cuh"

namespace mflashkv::cuda::detail {
// Each group of at most kReadSge pages uses a control segment, a remote address
// and one local data segment per page.
__device__ inline uint32_t scatter_blocks(uint32_t n) {
    const uint32_t full = n / kReadSge, tail = n % kReadSge;
    return full * ((2 + kReadSge + 3) / 4) + (tail ? (2 + tail + 3) / 4 : 0);
}

__device__ inline void scatter_pages(DeviceLink* q, const Lanes& L, const IoRequest* req, uint32_t begin,
                                     uint32_t end, bool write) {
    uint64_t pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
    for (uint32_t j = begin; j < end; j += kReadSge) {
        const uint32_t n = min(kReadSge, end - j);
        pi += prepare_sgl(L, q, pi, req, j, n, !write && j + n == end, write, !write && j == begin);
    }
    sync(L);
    if (!L.rank) {
        q->state.nic.sq_pending_blocks = uint32_t(pi - q->state.nic.sq_reclaim_index);
        if (!write)
            q->statistics.data_reads += end - begin;
    }
    sync(L);
}

// On rejection no command or payload has been posted. Write block uniqueness is
// a caller invariant. Each request's address and lkey refer to the same registration.
__device__ inline bool post_roce(DeviceLink* q, const Lanes& L, Operation op, const IoRequest* req,
                                   uint32_t n, IoStatus* results, uint32_t tail) {
    const bool write = op == Operation::Write;
    bool bad = false, contiguous = true;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        bad |= req[i].block_id >= q->remote.nvme.block_count;
        if (write)
            contiguous &= req[i].lkey == req[0].lkey &&
                          uintptr_t(req[i].address) - uintptr_t(req[0].address) == uint64_t(i) * kBlockBytes;
    }
    if (__any_sync(L.mask, bad) || q->state.fault)
        return false;
    contiguous = write && __all_sync(L.mask, contiguous);
    const auto& nvme = q->remote.nvme;
    const auto& nic = q->remote.connection->nic;
    const auto& state = q->state.nvme;
    const uint32_t first = min(n, nvme.depth - state.sq_tail);
    const uint32_t sq_writes = 1 + (first < n), cq_reads = 1 + (n > nvme.depth - state.cq_head);
    const uint32_t required = sq_writes + 2 + cq_reads + (contiguous ? 1 : scatter_blocks(n)) + mcst_blocks();
    if (required + q->state.nic.sq_pending_blocks > min(uint32_t(nic.sq_wqe_num), nic.cq_sq.cqe_num))
        return false;
    if (contiguous)
        enqueue(q, L, true, q->remote.memory.data, 0, req[0].address, req[0].lkey, n * kBlockBytes, false);
    else if (write)
        scatter_pages(q, L, req, 0, n, true);
    for (uint32_t i = L.rank; i < n; i += L.size) {
        q->local.storage->nvme_sq_staging[i] = block_command(q, op, i, req[i].block_id);
        results[i] = {IoCode::Pending};
    }
    if (!L.rank)
        q->local.storage->sq_doorbell_value = tail;
    sync(L);
    auto* sq = reinterpret_cast<unsigned char*>(q->local.storage->nvme_sq_staging);
    publish_nvme_sq(q, L, sq, n, first);
    return true;
}

__device__ inline bool ready(const uint32_t* seen, const IoStatus* results, uint32_t i) {
    return (seen[i / 32] & (1u << (i % 32))) && results[i].code == IoCode::Pending;
}

// CQ-first completion. Group contiguous ready remote slots, bounding each
// submission by the available WQEBBs; each local address/key is independent.
__device__ inline bool fetch_ready(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                   const IoRequest* req, IoStatus* results, const uint32_t* seen) {
    const auto& nic = q->remote.connection->nic;
    const uint32_t room = min(uint32_t(nic.sq_wqe_num), nic.cq_sq.cqe_num) - mcst_blocks();
    uint32_t i = 0;
    while (i < wave.count && !ready(seen, results, i))
        ++i;
    while (i < wave.count) {
        const uint32_t begin = i, budget = room - q->state.nic.sq_pending_blocks;
        uint32_t used = 0, pages = 0;
        uint64_t pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
        do {
            const uint32_t limit = min(kReadSge, (budget - used) * 4 - 2);
            const uint32_t first = i++;
            while (i < wave.count && i - first < limit && ready(seen, results, i))
                ++i;
            const uint32_t n = i - first;
            while (i < wave.count && !ready(seen, results, i))
                ++i;
            used += prepare_sgl(L, q, pi + used, req, first, n,
                                i == wave.count || used + scatter_blocks(n) == budget, false);
            pages += n;
        } while (i < wave.count && used < budget);
        sync(L);
        if (!L.rank) {
            q->state.nic.sq_pending_blocks += used;
            q->statistics.data_reads += pages;
        }
        if (!complete_reads(q, L, wave))
            return false;
        for (uint32_t j = begin + L.rank; j < i; j += L.size)
            if (ready(seen, results, j))
                results[j] = {IoCode::Success, 0, 0, 0};
        sync(L);
    }
    return true;
}

template <bool Pipelined>
__device__ inline WaveResult finish_roce(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                         const IoRequest* req, IoStatus* results, uint32_t* seen) {
    const bool read = wave.op == Operation::Read, pipelined = Pipelined && read;
    for (uint32_t i = L.rank; i < (wave.count + 31) / 32; i += L.size)
        seen[i] = 0;
    sync(L);
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        if (bcast(L, now_ns()) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t span = wave.count - completed, head = q->state.nvme.cq_head;
        const uint32_t first = min(span, q->remote.nvme.depth - head);
        auto* cq = reinterpret_cast<char*>(q->local.storage->nvme_cq_snapshot);
        const bool cq_only = !read || pipelined;
        enqueue(q, L, false, q->remote.memory.cq, head * 16, cq, q->local.lkey, first * 16,
                cq_only && first == span);
        if (first < span)
            enqueue(q, L, false, q->remote.memory.cq, 0, cq + first * 16, q->local.lkey, (span - first) * 16,
                    cq_only);
        sync(L);
        if (!cq_only) {
            uint32_t begin = 0, end = wave.count;
            if (completed) {
                begin = wave.count;
                end = 0;
                for (uint32_t j = 0; j < wave.count; j += L.size) {
                    const uint32_t i = j + L.rank;
                    const unsigned pending =
                        __ballot_sync(L.mask, i < wave.count && results[i].code == IoCode::Pending);
                    if (pending) {
                        begin = min(begin, j + uint32_t(__ffs(pending) - 1));
                        end = max(end, j + uint32_t(32 - __clz(pending)));
                    }
                }
            }
            scatter_pages(q, L, req, begin, end, false);
        }
        if (!L.rank)
            ++q->statistics.cq_reads;
        if (!complete_reads(q, L, wave) ||
            !consume_cq(q, L, wave, seen, results, completed, errors, [&](uint32_t pos) {
                const auto* entry = q->local.storage->nvme_cq_snapshot + pos;
                return reinterpret_cast<const volatile uint64_t*>(entry)[1];
            }, [&](uint32_t slot, bool success) {
                if (success && !pipelined)
                    results[slot] = {IoCode::Success};
            }))
            return WaveResult::TransportError;
        if (pipelined && !fetch_ready(q, L, wave, req, results, seen))
            return WaveResult::TransportError;
    }
    const auto& nic = q->remote.connection->nic;
    const bool ack = errors == wave.count ||
                     min(uint32_t(nic.sq_wqe_num), nic.cq_sq.cqe_num) <= q->state.nic.sq_pending_blocks;
    if (!L.rank) {
        q->local.storage->cq_doorbell_value = q->state.nvme.cq_head;
        ++q->statistics.cq_doorbells;
    }
    enqueue(q, L, true, q->remote.memory.cqdb, 0, &q->local.storage->cq_doorbell_value, q->local.lkey, 4,
            ack);
    ring(q, L);
    if (ack && !await_nic(q, L, wave.deadline_ns))
        return WaveResult::TransportError;
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::cuda::detail
