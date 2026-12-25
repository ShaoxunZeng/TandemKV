#include "kernel_operator.h"
#include "shmem.h"
#include "gm2gm/engine/shmemi_device_udma.h"
#include "mflashkv/ascend.hpp"
#include "udma.hpp"
#include "queue_protocol.hpp"
#include <cerrno>

namespace mflashkv::ascend {
// One AIV owns the dedicated HCCP jetty from publication through retirement.
class UdmaTransfers {
    __gm__ UdmaEndpoint& endpoint_;
    static constexpr uint32_t completion = 1u << 5;
    static constexpr uint32_t control_flags = 2u | (1u << 3) | completion;

    __aicore__ void prepare(uint32_t head, bool write, unsigned region, unsigned offset,
                             __gm__ void* local, unsigned bytes, uint32_t flags) {
        auto& q = endpoint_.queue;
        const auto& r = endpoint_.regions[region];
        auto* wqe = (__gm__ uint64_t*)(q.sq + (head % q.sq_depth) * 64);

        const uint32_t dw0 = (flags << 16) | (1u << 28) | (1u << 29);
        const uint32_t dw1 = (write ? 3u : 6u) << 8;
        const uint32_t dw2 = endpoint_.tpn | (1u << 24);
        wqe[0] = uint64_t(dw0) | (uint64_t(dw1) << 32);
        wqe[1] = uint64_t(dw2) | (uint64_t(r.tid) << 32);
        wqe[2] = r.eid[0];
        wqe[3] = r.eid[1];
        wqe[4] = r.token;
        wqe[5] = r.address + offset;
        wqe[6] = bytes;
        wqe[7] = (uint64_t)local;
    }

    // Only the last WQE requests a completion. A successful checkpoint retires the group.
    __aicore__ bool submit_and_wait(uint32_t head) {
        auto& q = endpoint_.queue;
        q.head = head;
        dcci_cacheline((GM_ADDR)&q.head);
        st_dev(head, (__gm__ uint32_t*)q.sqdb, 0);

        const uint32_t tail = q.tail;
        auto* cqe = (__gm__ volatile uint32_t*)(q.cq + (tail % q.cq_depth) * 64);
        for (unsigned retry = 0; retry < 1000000; ++retry) {
            dcci_cacheline((GM_ADDR)cqe);
            const uint32_t word = cqe[0];
            if (((word >> 2) & 1) == ((tail / q.cq_depth) & 1))
                continue;
            if (word >> 16)
                return false;
            q.tail = tail + 1;
            st_dev(q.tail & 0xffffff, (__gm__ uint32_t*)q.cqdb, 0);
            dcci_cacheline((GM_ADDR)&q.tail);
            return true;
        }
        return false;
    }

    __aicore__ bool transfer(bool write, unsigned region, unsigned offset, __gm__ void* local,
                             unsigned bytes) {
        const uint32_t head = endpoint_.queue.head;
        prepare(head, write, region, offset, local, bytes, control_flags);
        // The SDK range includes the cache line containing addr + length.
        dcci_cachelines((GM_ADDR)local, bytes - 1);
        const auto& q = endpoint_.queue;
        dcci_cacheline((GM_ADDR)(q.sq + (head % q.sq_depth) * 64));
        if (!submit_and_wait(head + 1))
            return false;
        if (!write)
            dcci_cachelines((GM_ADDR)local, bytes - 1);
        return true;
    }

  public:
    __aicore__ explicit UdmaTransfers(__gm__ UdmaEndpoint& endpoint) : endpoint_(endpoint) {}
    __aicore__ bool write_page(unsigned slot, uintptr_t address) {
        return transfer(true, MFLASHKV_URMA_DATA, slot * page_bytes, (__gm__ void*)address, page_bytes);
    }
    __aicore__ bool read_pages(__gm__ const Request* requests, const uint16_t* slots, unsigned n) {
        if (!n)
            return true;
        if (n == 1)
            return transfer(false, MFLASHKV_URMA_DATA, slots[0] * page_bytes, requests[slots[0]].address,
                            page_bytes);
        const uint32_t head = endpoint_.queue.head;
        for (unsigned i = 0; i < n; ++i) {
            const unsigned slot = slots[i];
            prepare(head + i, false, MFLASHKV_URMA_DATA, slot * page_bytes, requests[slot].address,
                    page_bytes, i + 1 == n ? completion : 0);
        }
        // Clean this AIV's WQEs and destination lines before DMA, then discard
        // cached data after completion. The pages may span separate allocations.
        dcci_entire_cache();
        if (!submit_and_wait(head + n))
            return false;
        dcci_entire_cache();
        return true;
    }
    __aicore__ bool write_sq(unsigned tail, __gm__ nvme::Command* src, unsigned n) {
        return transfer(true, MFLASHKV_URMA_SQ, tail * sizeof(*src), src, n * sizeof(*src));
    }
    __aicore__ bool read_sq_word(unsigned slot, __gm__ uint32_t* dst) {
        return transfer(false, MFLASHKV_URMA_SQ, slot * sizeof(nvme::Command), dst, sizeof(*dst));
    }
    __aicore__ bool read_cq(unsigned head, __gm__ nvme::Completion* dst, unsigned n) {
        return transfer(false, MFLASHKV_URMA_CQ, head * sizeof(*dst), dst, n * sizeof(*dst));
    }
    __aicore__ bool ring(bool sq, __gm__ Doorbell* value) {
        return transfer(true, sq ? MFLASHKV_URMA_SQDB : MFLASHKV_URMA_CQDB, 0, &value->value, 4);
    }
};

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_submit_kernel(GM_ADDR batches,
                                                                                       uint8_t op) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    UdmaTransfers xfer(dev->endpoint);
    const uint32_t n = *b.requests.count;
    protocol::submit(xfer, &dev->link, b.requests.items, b.results, n, b.requests.capacity, op);
}
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void udma_finish_kernel(GM_ADDR batches) {
    const auto& b = ((__gm__ const IoBatch*)batches)[AscendC::GetBlockIdx()];
    auto* dev = static_cast<__gm__ DeviceLink*>(b.link);
    UdmaTransfers xfer(dev->endpoint);
    protocol::finish(xfer, &dev->link, b.requests.items, b.results, dev->max_polls);
}

// Use the same registered Bisheng symbol as a kernel launch expression. The
// explicit ACL calls return the lookup and enqueue errors for this invocation.
static int launch(const void* symbol, uint32_t blocks, aclrtStream stream, void** args) {
    aclrtFuncHandle fn;
    if (aclrtGetFuncBySymbol(symbol, &fn) != ACL_SUCCESS)
        return -EIO;
    return aclrtLaunchKernelWithArgsArray(fn, blocks, stream, nullptr, args) == ACL_SUCCESS ? 0 : -EIO;
}

int submit_batches(const IoBatch* batches, uint32_t n, aclrtStream stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    uint8_t opcode = op == Operation::Read ? nvme::kRead : nvme::kWrite;
    void* args[] = {&batches, &opcode};
    return launch(reinterpret_cast<const void*>(udma_submit_kernel), n, stream, args);
}
int finish_batches(const IoBatch* batches, uint32_t n, aclrtStream stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    void* args[] = {&batches};
    return launch(reinterpret_cast<const void*>(udma_finish_kernel), n, stream, args);
}
} // namespace mflashkv::ascend
