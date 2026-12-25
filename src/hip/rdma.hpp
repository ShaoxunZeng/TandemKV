#pragma once
// Device-side RDMA transport for the HIP backend, on rocm-xio's rdma-ep.
#include "lanes.hpp"
#include "mflashkv/hip_link.hpp"
#include <queue-pair.hpp>

namespace mflashkv::hip::detail {
// WQEs written between NIC doorbells. rocm-xio waits for a free SQ entry
// before writing one, so unrung WQEs must stay well below the RNIC SQ depth.
inline constexpr uint32_t kRingBatch = 16;

// IoLink stores native-order keys; rocm-xio's mlx5 path writes its QP keys
// to the wire unswapped.
__device__ inline uint32_t wire_key(const xio::rdma_ep::QueuePair* qp, uint32_t key) {
    return qp->provider_ == xio::rdma_ep::Provider::MLX5 ? __builtin_bswap32(key) : key;
}
// Leader only.
__device__ inline void ring(DeviceLink* q) {
    if (q->state.nic.unrung) {
        q->remote.connection->ring_doorbell_single();
        q->state.nic.unrung = 0;
    }
}
// Leader only: every posted WQE has completed on return. rocm-xio polls its
// CQ without a deadline, so a dead NIC blocks here.
__device__ inline void drain(DeviceLink* q) {
    ring(q);
    q->remote.connection->quiet_single();
    q->state.nic.reads_in_flight = 0;
}
// Leader only: one RDMA Write or Read of `bytes` between a target region and
// registered local memory. The link owns the QP exclusively, so its key
// fields carry this request's keys.
__device__ inline void rma(DeviceLink* q, bool write, mflashkv_region r, uint64_t off, void* local,
                           uint32_t key, uint32_t bytes) {
    auto* qp = q->remote.connection;
    qp->rkey_ = wire_key(qp, r.rkey);
    qp->lkey_ = wire_key(qp, key);
    auto* remote = reinterpret_cast<void*>(r.addr + off);
    if (write)
        qp->put_nbi_single(remote, local, bytes, false);
    else
        qp->get_nbi_single(local, remote, bytes, false);
    ++q->statistics.rdma_ops;
    if (++q->state.nic.unrung >= kRingBatch)
        ring(q);
    // The target accepts rd_atomic outstanding Reads; rocm-xio advertises more.
    if (!write && ++q->state.nic.reads_in_flight >= q->rd_atomic)
        drain(q);
}
} // namespace mflashkv::hip::detail
