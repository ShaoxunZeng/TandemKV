#pragma once
#include "mflashkv/cuda_link.hpp"
#include <doca_gpunetio_verbs_def.h>

namespace mflashkv::cuda::detail {
inline constexpr uint32_t kReadSge = 16;
// RNIC SQ/CQ entries per link, sized for the deepest queue this build accepts:
// a full batch's issue chain and first finish chain are reserved together
// (its scatter payload or return SGE WQEs, two SQ Writes, the ordering Read,
// the doorbell and two CQ Reads), beside the previous batch's CQ head update
// and the MCST Dump WQE that a pre-Hopper GPU appends to the finish chain.
inline constexpr uint32_t kRnicRing = kQueueDepth < 128 ? 128 : kQueueDepth;
static_assert((kMaxWaveRequests / kReadSge + 1) * ((2 + kReadSge + 3) / 4) + 2 + 2 + 2 + 1 + 1 <= kRnicRing);
// Private destination for the ordering Read. Its value is never inspected;
// the NIC fences the following NVMe doorbell on completion of this Read.
struct alignas(4096) RdmaQueue {
    doca_gpu_dev_verbs_qp nic{};
    uint64_t ordering_scratch = 0;
    uint32_t lkey = 0;
};
} // namespace mflashkv::cuda::detail
