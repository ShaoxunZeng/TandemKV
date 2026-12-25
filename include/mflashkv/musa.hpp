#pragma once
#include "musa_link.hpp"
#include <musa_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

namespace mflashkv::musa {
namespace detail {
struct BufferResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr;
    int gid_index = -1;
    uint32_t rd_atomic = 16; // target must use the same limit
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes; zero uses the port's active MTU
    uint32_t traffic_class = 0;
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
    uint32_t max_polls = 10000000; // RNIC completion polls per wave
};

struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// Registration only: the caller owns the GPU allocation.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

// Serialize host calls on one context. Return 0 or a negative errno.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Keep payloads live until unregister_buffer or close_context succeeds.
// Retire graph references and complete all DMA before unregistering.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Activate only after the target acknowledges connection.
[[nodiscard]] int activate_link(IoLink*);
// Host lifecycle only. Check device->state.fault after stream synchronization.
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);

// Stop submissions and retire graphs first. The context tracks partial setup
// and isolates all QPs before releasing registrations. Success invalidates all
// child descriptors. Retain memory and retry on error except for -EOWNERDEAD.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_context(IoContext**);

// Keep device descriptors, registrations and each link exclusive through finish.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, musaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, musaStream_t stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv::musa
