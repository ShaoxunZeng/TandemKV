#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include "target_uapi.h"

struct ibv_mr;

#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::musa {
struct IoContext;
inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
#if defined(__MUSACC__)
__host__ __device__
#endif
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
static_assert(valid_queue_depth(kQueueDepth), "DEPTH must be 256, 512, 1024 or 2048");

enum class ReadPolicy : uint32_t { Fused, Pipelined };
enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
struct LinkStatistics {
    uint64_t nvme_submitted = 0, cq_reads = 0, data_reads = 0;
    uint64_t sq_doorbells = 0, cq_doorbells = 0, rdma_ops = 0, batches = 0, failures = 0;
};
struct RemoteNvme {
    uint32_t ssd_id = 0, nsid = 0, qid = 0, lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint32_t depth = 0, buffer_slots = 0;
    uint64_t first_block = 0, block_count = 0;
};
struct RemoteMemory {
    mflashkv_region sq{}, cq{}, data{}, sqdb{}, cqdb{};
    uint64_t data_dma[kQueueDepth]{};
    uint32_t buffer_kind = 0;
};
struct NicPeer {
    uint32_t qpn = 0;
    uint8_t gid[16]{};
};
namespace detail {
// Two control segments plus six payload segments fit in two 64-byte blocks.
inline constexpr unsigned kMaxSge = 6;
struct LinkResources;
struct Queue {
    volatile uint32_t* sq;
    volatile uint8_t* cq;
    volatile uint32_t *send_db, *cq_db;
    volatile uint64_t* uar;
    uint32_t sq_size, cq_size, qpn;
    // producer counts 64-byte blocks, consumer counts CQEs; pending blocks are
    // posted and not yet reclaimed by a completion.
    uint32_t producer, consumer, pending;
    uint32_t signal; // NIC block of the WQE that requests the next completion
    uint32_t bf_stride, bf_offset;
};
} // namespace detail
struct alignas(4096) LocalStorage {
    nvme::Command cmd[kQueueDepth];
    nvme::Completion cqe[kQueueDepth];
    uint32_t sq_tail, cq_head, scratch;
    uint8_t seen[kQueueDepth];
    uint16_t pending_slots[kQueueDepth];
    uint64_t dma[kQueueDepth];
};
struct LinkStateDevice {
    uint32_t fault = 0;
};
struct DeviceLink : IoLinkDevice {
    uint64_t link_id;
    detail::Queue nic;
    LocalStorage* local;
    uint32_t key, qid, nsid, lbas, depth, ssd_id;
    const uint64_t* dma;
    mflashkv_region sq, cq, data, sqdb, cqdb;
    uint64_t first, blocks;
    uint32_t max_polls, polls;
    uint32_t tail, head, phase, count;
    uint16_t cid, base;
    Operation op;
    ReadPolicy policy;
    LinkStateDevice state{};
    LinkStatistics statistics{};
};

struct LinkLocal {
    LocalStorage* storage = nullptr;
    ibv_mr* mr = nullptr; // control storage registration, not payload
};
struct LinkConnection {
    NicPeer peer{}, self{};
    uint32_t path_mtu = 0;
};
struct LinkRemote {
    LinkConnection connection{};
    RemoteNvme nvme{};
    RemoteMemory memory{};
};
// Inspectable host descriptor. The context owns the underlying resources.
struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    LinkLocal local{};
    LinkRemote remote{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::musa
