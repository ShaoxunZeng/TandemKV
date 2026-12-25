#pragma once
#include "rdma.hpp"

namespace mflashkv::hip::detail {
// On rejection no command or payload has been posted. Write block uniqueness is
// a caller invariant. Each request's address and lkey refer to the same registration.
__device__ inline bool submit_wave(DeviceLink* q, const Lanes& L, Operation op, const IoRequest* req,
                                   uint32_t n, IoStatus* results) {
    const bool write = op == Operation::Write;
    const auto& nvme = q->remote.nvme;
    bool bad = false, scattered = false;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        bad |= req[i].block_id >= nvme.block_count;
        if (write)
            scattered |= req[i].lkey != req[0].lkey ||
                         uintptr_t(req[i].address) - uintptr_t(req[0].address) != uint64_t(i) * kBlockBytes;
    }
    if (any(L, bad) || q->state.fault)
        return false;
    const bool contiguous = write && !any(L, scattered);
    const uint32_t lbas = kBlockBytes / nvme.lba_bytes, sq_tail = q->state.nvme.sq_tail;
    const uint16_t cid = q->state.nvme.next_cid;
    auto* storage = q->local.storage;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        nvme::Command cmd{};
        nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, nvme::advance_cid(cid, i), nvme.nsid,
                      q->remote.memory.data_dma[i], nvme.first_block + req[i].block_id, lbas);
        storage->nvme_sq_staging[i] = cmd;
        results[i] = {IoCode::Pending, 0, 0, 0};
    }
    sync();
    if (!L.rank) {
        const auto& memory = q->remote.memory;
        const uint32_t key = q->local.lkey;
        if (contiguous)
            rma(q, true, memory.data, 0, req[0].address, req[0].lkey, n * kBlockBytes);
        else if (write)
            for (uint32_t i = 0; i < n; ++i)
                rma(q, true, memory.data, uint64_t(i) * kBlockBytes, req[i].address, req[i].lkey,
                    kBlockBytes);
        auto* sq = reinterpret_cast<unsigned char*>(storage->nvme_sq_staging);
        const uint32_t first = umin(n, nvme.depth - sq_tail);
        rma(q, true, memory.sq, uint64_t(sq_tail) * 64, sq, key, first * 64);
        if (n > first)
            rma(q, true, memory.sq, 0, sq + first * 64, key, (n - first) * 64);
        drain(q);
        // The small Read is the PCIe ordering round trip: the SSD must see the
        // payload and the commands before its doorbell.
        const uint32_t last = (sq_tail + n - 1) % nvme.depth;
        rma(q, false, memory.sq, uint64_t(last) * 64, &storage->ordering_scratch, key,
            sizeof(storage->ordering_scratch));
        drain(q);
        const uint32_t tail = nvme::ring_advance(sq_tail, n, nvme.depth);
        storage->sq_doorbell_value = tail;
        // Not awaited: the SSD works on this wave until finish drains the NIC.
        rma(q, true, memory.sqdb, 0, &storage->sq_doorbell_value, key, 4);
        ring(q);
        q->state.nvme.next_cid = nvme::advance_cid(cid, n);
        q->state.nvme.sq_tail = tail;
        q->state.submit = {n, cid, op, now_ns(q->wall_clock_hz) + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    sync();
    return true;
}

__device__ inline bool ready(const uint32_t* seen, const IoStatus* results, uint32_t i) {
    return (seen[i / 32] & (1u << (i % 32))) && results[i].code == IoCode::Pending;
}

enum class WaveResult { Success, NvmeError, TransportError };

// CQ-first completion. CIDs, including wrapped ones, identify request slots
// independently of completion order.
__device__ inline WaveResult finish_wave(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                         const IoRequest* req, IoStatus* results, uint32_t* seen) {
    const bool read = wave.op == Operation::Read;
    const auto& nvme = q->remote.nvme;
    const auto& memory = q->remote.memory;
    const uint32_t depth = nvme.depth, key = q->local.lkey;
    auto* storage = q->local.storage;
    const volatile nvme::Completion* snapshot = storage->nvme_cq_snapshot;
    for (uint32_t i = L.rank; i < (wave.count + 31) / 32; i += L.size)
        seen[i] = 0;
    if (!L.rank)
        L.shared->errors = 0;
    sync();
    uint32_t completed = 0;
    while (completed < wave.count) {
        if (bcast(L, now_ns(q->wall_clock_hz)) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t span = wave.count - completed;
        const uint32_t head = q->state.nvme.cq_head, phase = q->state.nvme.cq_phase;
        if (!L.rank) {
            auto* cq = reinterpret_cast<char*>(storage->nvme_cq_snapshot);
            const uint32_t first = umin(span, depth - head);
            rma(q, false, memory.cq, uint64_t(head) * 16, cq, key, first * 16);
            if (first < span)
                rma(q, false, memory.cq, 0, cq + first * 16, key, (span - first) * 16);
            drain(q);
            ++q->statistics.cq_reads;
            L.shared->prefix = span;
        }
        sync();
        // The valid prefix of this snapshot ends at the first stale phase tag.
        uint32_t stale = span;
        for (uint32_t pos = L.rank; pos < span; pos += L.size)
            if ((snapshot[pos].status & 1u) != (phase ^ (head + pos >= depth))) {
                stale = pos;
                break;
            }
        atomicMin(&L.shared->prefix, stale);
        sync();
        const uint32_t prefix = L.shared->prefix;
        sync();
        bool bad = false;
        for (uint32_t pos = L.rank; pos < prefix && !bad; pos += L.size) {
            const uint16_t status = snapshot[pos].status;
            const uint32_t i = nvme::cid_slot(snapshot[pos].cid, wave.base_cid);
            bad = snapshot[pos].sq_id != nvme.qid || snapshot[pos].sq_head >= depth || i >= wave.count;
            if (bad)
                break;
            const uint32_t bit = 1u << (i % 32);
            bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
            if (bad)
                break;
            if (status >> 1) {
                results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
                atomicAdd(&L.shared->errors, 1u);
            } else if (!read)
                results[i] = {IoCode::Success, 0, 0, 0};
        }
        if (any(L, bad))
            return WaveResult::TransportError;
        if (!L.rank) {
            q->state.nvme.cq_head = nvme::ring_advance(head, prefix, depth);
            q->state.nvme.cq_phase = phase ^ (head + prefix >= depth);
            if (read && prefix) {
                // Request i's page is in target slot i once its CQE reports success.
                for (uint32_t i = 0; i < wave.count; ++i)
                    if (ready(seen, results, i)) {
                        rma(q, false, memory.data, uint64_t(i) * kBlockBytes, req[i].address, req[i].lkey,
                            kBlockBytes);
                        ++q->statistics.data_reads;
                    }
                drain(q);
                for (uint32_t i = 0; i < wave.count; ++i)
                    if (ready(seen, results, i))
                        results[i] = {IoCode::Success, 0, 0, 0};
            }
        }
        completed += prefix;
        sync();
    }
    if (!L.rank) {
        storage->cq_doorbell_value = q->state.nvme.cq_head;
        rma(q, true, memory.cqdb, 0, &storage->cq_doorbell_value, key, 4);
        // Leaves the RNIC SQ empty and the doorbell value free for the next wave.
        drain(q);
        ++q->statistics.cq_doorbells;
    }
    sync();
    const uint32_t errors = L.shared->errors;
    sync();
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::hip::detail
