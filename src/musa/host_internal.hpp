#pragma once
#include "mflashkv/musa.hpp"
#include <infiniband/verbs.h>

namespace mflashkv::musa {
namespace detail {
struct Mapping {
    void* base{};
    void* device{};
    size_t bytes{};
    unsigned refs{};
    bool mmio{};
    Mapping* next{};
};
struct LinkResources {
    IoContext* ctx{};
    LinkResources* next{};
    ibv_qp* qp{};
    ibv_cq* cq{};
    ibv_td* td{};
    ibv_pd* parent{};
    Mapping* mappings[5]{};
    unsigned nmaps{};
    ibv_mr* mr{};
    LocalStorage* local{};
    DeviceLink* device{};
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    bool isolated{}, connected{};
    uint32_t peer_qpn{};
    ibv_gid peer_gid{};
};
struct BufferResources {
    BufferResources* next{};
    ibv_mr* mr{};
};
} // namespace detail

struct IoContext {
    ContextOptions options{};
    ibv_context* nic{};
    ibv_pd* pd{};
    detail::LinkResources* links{};
    detail::BufferResources* buffers{};
    detail::Mapping* maps{};
    uint64_t next_link_id = 1;
    bool closing{}, process_exit_required{};
};
} // namespace mflashkv::musa
