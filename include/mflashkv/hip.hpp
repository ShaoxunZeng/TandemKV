#pragma once
#include "hip_link.hpp"
#include <hip/hip_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

// AMD GPU initiator. The transport is the same RoCEv2 path to a verbs target as
// mflashkv::cuda, driven through the GPU-resident queue pair of ROCm/rocm-xio's
// rdma-ep, so any NIC provider rocm-xio supports can carry it.
namespace mflashkv::hip {
// Kept for source parity with mflashkv::cuda. Both policies fetch a page after
// its successful NVMe CQE: rocm-xio completions are awaited on the GPU, so
// posting payload Reads speculatively with the CQ Read gains nothing.
enum class ReadPolicy : uint32_t { Fused, Pipelined };

namespace detail {
struct BufferResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr;      // local RDMA device; rocm-xio selects its port 1 RoCE GID
    const char* provider = nullptr; // "bnxt", "mlx5", "ionic" or "rocm-ernic"; nullptr probes
    uint64_t timeout_ns = 5000000000ULL;
    uint32_t rd_atomic = 16; // target must use the same limit
    uint32_t traffic_class = 0;
    uint32_t nic_queue_depth = 256; // RNIC SQ and CQ entries
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
};

// Borrowed GPU memory, registered in the same IoContext/PD as the link.
// The caller uses this range and its lkey to construct individual requests.
struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// Registration only: the allocation remains owned by the caller.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

// Host calls on one context are serialized by the caller. Return 0 / -errno.
// A context owns one rocm-xio queue pair, so it carries one link in its
// lifetime; open one context per link.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Keep the allocation alive until successful unregister_buffer/close_context.
// Complete all DMA before unregistering.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Call only after the target has acknowledged peer connection.
[[nodiscard]] int activate_link(IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);

// Stop all submissions first. Isolates the NIC QP before HIP cleanup. A
// successful close invalidates every child IoLink and IoBuffer. On error
// resources remain owned and the call can be retried.
[[nodiscard]] int close_context(IoContext**);

// One block of 32 lanes per device descriptor. The caller exclusively owns each
// link through finish and keeps descriptors, inputs, outputs and every
// referenced registration live.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv::hip
