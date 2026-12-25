#pragma once
#include "queue.hpp"

#if defined(__CCE_AICORE__)
#define MFLASH_QUEUE_FN __aicore__
#define MFLASH_QUEUE_GM __gm__
#else
#define MFLASH_QUEUE_FN
#define MFLASH_QUEUE_GM
#endif

namespace mflashkv::ascend::protocol {
MFLASH_QUEUE_FN inline void set_status(MFLASH_QUEUE_GM Status& s, Result code, uint16_t raw = 0) {
    s.code = code;
    s.nvme_sct = (raw >> 9) & 7;
    s.nvme_sc = uint8_t(raw >> 1);
    s.reserved = 0;
}
MFLASH_QUEUE_FN inline void fill_status(MFLASH_QUEUE_GM Status* s, unsigned n, Result code) {
    for (unsigned i = 0; i < n; ++i)
        set_status(s[i], code);
}

// Each transfer group returns after local completion. A transport failure faults the link.
template <class Transport>
MFLASH_QUEUE_FN inline bool publish(Transport& xfer, MFLASH_QUEUE_GM Link* l,
                                    MFLASH_QUEUE_GM const Request* r, MFLASH_QUEUE_GM Status* s, unsigned n,
                                    uint8_t op) {
    const unsigned lbas = page_bytes / l->geometry.lba_bytes;
    const unsigned tail = l->tail;
    for (unsigned i = 0; i < n; ++i) {
        const uint64_t block = r[i].block_id;
        if (block >= l->geometry.block_count)
            return false;
        nvme::fill_rw(l->staging[i], op, nvme::advance_cid(l->next_cid, i), l->geometry.nsid,
                      l->geometry.slot_dma[i], l->geometry.first_block + block, lbas);
    }
    if (op == nvme::kWrite) {
        for (unsigned i = 0; i < n; ++i) {
            if (!xfer.write_page(i, uintptr_t(r[i].address))) {
                l->fault = 1;
                return false;
            }
        }
    }
    const unsigned first = n < depth - tail ? n : depth - tail;
    l->doorbell.value = nvme::ring_advance(tail, n, depth);
    // The SQ readback orders the command and payload before the doorbell.
    if (!xfer.write_sq(tail, l->staging, first) ||
        (n > first && !xfer.write_sq(0, l->staging + first, n - first)) ||
        !xfer.read_sq_word(nvme::ring_advance(tail, n - 1, depth), &l->ordering_word) ||
        !xfer.ring(true, &l->doorbell)) {
        l->fault = 1;
        return false;
    }
    l->tail = l->doorbell.value;
    l->base_cid = l->next_cid;
    l->next_cid = nvme::advance_cid(l->next_cid, n);
    l->count = n;
    l->opcode = op;
    fill_status(s, n, Result::Pending);
    return true;
}

template <class Transport>
MFLASH_QUEUE_FN inline bool retire(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned max_polls) {
    bool nvme_error = false;
    uint32_t seen[(depth + 31) / 32]{};
    uint16_t pages[depth];
    unsigned done = 0, stale = 0;
    while (done < l->count && stale < max_polls) {
        // Read a contiguous CQ prefix, stopping at wrap so its entries share one phase.
        const unsigned left = l->count - done;
        const unsigned n = left < depth - l->head ? left : depth - l->head;
        if (!xfer.read_cq(l->head, l->snapshot, n))
            break;

        unsigned ready = 0, page_count = 0;
        bool invalid = false;
        for (; ready < n; ++ready) {
            const auto& c = l->snapshot[ready];
            if ((c.status & 1u) != l->phase) {
                ++stale;
                break;
            }
            const unsigned slot = nvme::cid_slot(c.cid, l->base_cid);
            const uint32_t bit = 1u << (slot % 32);
            if (c.sq_id != l->geometry.qid || c.sq_head >= depth || slot >= l->count ||
                (seen[slot / 32] & bit)) {
                invalid = true;
                break;
            }
            seen[slot / 32] |= bit;
            if (c.status >> 1) {
                set_status(s[slot], Result::NvmeError, c.status);
                nvme_error = true;
            } else if (l->opcode == nvme::kRead) {
                pages[page_count++] = slot;
            } else {
                set_status(s[slot], Result::Success);
            }
        }

        if (!xfer.read_pages(r, pages, page_count))
            break;
        for (unsigned i = 0; i < page_count; ++i)
            set_status(s[pages[i]], Result::Success);
        if (invalid)
            break;
        done += ready;
        l->head += ready;
        if (l->head == depth) {
            l->head = 0;
            l->phase ^= 1;
        }
    }
    l->doorbell.value = l->head;
    if (done != l->count || !xfer.ring(false, &l->doorbell)) {
        l->fault = 1;
        for (unsigned i = 0; i < l->count; ++i)
            if (s[i].code == Result::Pending)
                set_status(s[i], Result::TransportError);
    }
    l->count = 0;
    return !nvme_error && !l->fault;
}

template <class Transport>
MFLASH_QUEUE_FN inline void submit(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned n, unsigned capacity, uint8_t op) {
    l->count = 0;
    l->batch_count = n;
    if (!n)
        return;
    if (l->fault || n > capacity || (op != nvme::kRead && op != nvme::kWrite)) {
        fill_status(s, n < capacity ? n : capacity, l->fault ? Result::TransportError : Result::NotCompleted);
        return;
    }
    const unsigned wave = nvme::wave_size(n, depth);
    if (!publish(xfer, l, r, s, wave, op))
        fill_status(s, wave, l->fault ? Result::TransportError : Result::NotCompleted);
    fill_status(s + wave, n - wave, Result::NotCompleted);
}

template <class Transport>
MFLASH_QUEUE_FN inline void finish(Transport& xfer, MFLASH_QUEUE_GM Link* l, MFLASH_QUEUE_GM const Request* r,
                                   MFLASH_QUEUE_GM Status* s, unsigned max_polls) {
    unsigned begin = 0;
    while (l->count) {
        const unsigned next = begin + l->count;
        if (!retire(xfer, l, r + begin, s + begin, max_polls) || next == l->batch_count)
            break;
        begin = next;
        const unsigned wave = nvme::wave_size(l->batch_count - begin, depth);
        if (!publish(xfer, l, r + begin, s + begin, wave, l->opcode) && l->fault)
            fill_status(s + begin, wave, Result::TransportError);
    }
    l->batch_count = 0;
}
} // namespace mflashkv::ascend::protocol
#undef MFLASH_QUEUE_FN
#undef MFLASH_QUEUE_GM
