#include "batch.muh"
#include <cerrno>

namespace mflashkv::musa {
using namespace detail;
namespace {
__global__ void issue(const IoBatch* batches, Operation op) {
    auto b = batches[blockIdx.x];
    auto& d = *static_cast<DeviceLink*>(b.link);
    if (leader()) {
        const unsigned total = *b.requests.count;
        d.count = 0;
        for (unsigned i = 0; i < total && i < b.requests.capacity; ++i)
            b.results[i] = {d.state.fault ? IoCode::TransportError : IoCode::NotCompleted};
        d.op = op;
        sh.word = total && total <= b.requests.capacity && !d.state.fault;
    }
    __syncthreads();
    bool posted = true;
    if (sh.word)
        posted = issue_wave(d, b.requests.items, b.results, *b.requests.count);
    // A false return after count is recorded means a WQE was refused. An
    // out-of-range wave returns earlier and leaves count at zero.
    if (!posted && d.count) {
        fail(d);
        if (leader()) {
            fail_pending(b.results, d.count);
            d.count = 0;
        }
    }
}
__global__ void finish(const IoBatch* batches, ReadPolicy policy) {
    auto b = batches[blockIdx.x];
    auto& d = *static_cast<DeviceLink*>(b.link);
    if (leader()) {
        d.policy = policy;
        sh.word = d.count;
    }
    __syncthreads();
    unsigned first = 0;
    PendingReads pending{d.local->pending_slots};
    while (sh.word) {
        const unsigned count = d.count; // stable until the leader clears it below
        const bool final = first + count >= *b.requests.count;
        bool nvme_error = false, error = false;
        if (!finish_wave(d, b.requests.items + first, b.results + first, pending, nvme_error, final)) {
            fail(d);
            if (leader()) {
                pending.settle(IoCode::TransportError); // may belong to the preceding wave
                fail_pending(b.results + first, count);
            }
            error = true;
        }
        first += count;
        if (leader()) {
            d.count = 0;
            sh.word = !error && !nvme_error && first < *b.requests.count;
        }
        __syncthreads();
        if (!sh.word)
            break; // an NVMe error ends the batch after draining its wave
        const bool posted =
            issue_wave(d, b.requests.items + first, b.results + first, *b.requests.count - first);
        if (!posted) {
            if (d.count) {
                fail(d);
                if (leader())
                    fail_pending(b.results + first, d.count);
            } else {
                // Validation rejected the next wave before posting anything.
                // Retire the preceding wave's unsignaled ACK and page reads.
                const bool ok = enqueue_one(d, false, d.cq, 0, &d.local->scratch, d.key, 4, 0x80) && flush(d);
                if (!ok)
                    fail(d);
                if (leader() && ok)
                    pending.settle(IoCode::Success);
            }
            if (leader()) {
                pending.settle(IoCode::TransportError);
                d.count = 0;
            }
        }
        if (leader())
            sh.word = d.count;
        __syncthreads();
    }
}
// The kernels read the batch array themselves, so it must live in device memory.
__host__ bool on_device(const void* p) {
    musaPointerAttributes a{};
    return musaPointerGetAttributes(&a, p) == musaSuccess && a.type == musaMemoryTypeDevice;
}
} // namespace
int submit_batches(const IoBatch* b, uint32_t n, musaStream_t s, Operation op) {
    if (!n)
        return 0;
    if (!on_device(b) || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, kLanes, 0, s>>>(b, op);
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}
int finish_batches(const IoBatch* b, uint32_t n, musaStream_t s, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!on_device(b) || (policy != ReadPolicy::Fused && policy != ReadPolicy::Pipelined))
        return -EINVAL;
    // The policy is a kernel argument, so capture keeps the value read at enqueue.
    finish<<<n, kLanes, 0, s>>>(b, policy);
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}
} // namespace mflashkv::musa
