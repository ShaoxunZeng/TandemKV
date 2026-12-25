#include "mflashkv/hip.hpp"
#include "batch.hpp"
#include <hip/hip_runtime.h>

namespace mflashkv::hip {
namespace {
__global__ void issue(const IoBatch* batches, Operation op) {
    __shared__ detail::Scratch scratch;
    const auto b = batches[blockIdx.x];
    const auto lanes = detail::group(&scratch);
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    const uint32_t limit = detail::umin(count, b.requests.capacity);
    if (!lanes.rank)
        q->state.submit.count = 0;
    detail::sync();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        detail::submit_wave(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < limit; i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

__global__ void finish(const IoBatch* batches) {
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    __shared__ detail::Scratch scratch;
    const auto b = batches[blockIdx.x];
    const auto lanes = detail::group(&scratch);
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status = detail::finish_wave(q, lanes, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (!lanes.rank) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!detail::submit_wave(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    detail::sync();
    if (!lanes.rank)
        q->state.submit.count = 0;
}

int launch_status(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    if (e == hipErrorStreamCaptureInvalidated || e == hipErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, detail::kLanes, 0, stream>>>(batches, op);
    return launch_status(hipGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches || (policy != ReadPolicy::Fused && policy != ReadPolicy::Pipelined))
        return -EINVAL;
    finish<<<n, detail::kLanes, 0, stream>>>(batches);
    return launch_status(hipGetLastError());
}
} // namespace mflashkv::hip
