#pragma once
#include "batch.hpp"
#include "urma_uapi.h"
#include <acl/acl_rt.h>
#include <cerrno>
#include <cstddef>

namespace mflashkv::ascend {
struct Connection;

struct LinkOptions {
    unsigned physical_device = 0;     // physical NPU ID used by HCCP
    const char* cpu_device = nullptr; // local CPU URMA device exporting the target
    const char* source_eid = nullptr; // NPU source EID, in IPv6 text form
    uint64_t first_block = 0;
    uint64_t block_count = 0;         // zero selects the remainder of the namespace
    uint32_t max_polls = 100000;      // stale NVMe CQ polls per wave
};

struct IoLink {
    IoLinkDevice* device = nullptr;   // store in IoBatch::link
    Connection* connection = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};

// The caller initializes ACLSHMEM and selects the corresponding ACL device.
// Each link borrows link_storage_bytes() bytes of 64-byte-aligned symmetric
// HBM until close_link succeeds. Payload pages also come from symmetric HBM.
// The target and CPU URMA device must be on this host. Calls return 0 / -errno.
size_t link_storage_bytes();
[[nodiscard]] int open_link(const LinkOptions&, const mflashkv_urma_endpoint&,
                            void* registered_link_storage, IoLink*);
// Complete device work and retire graph references before closing.
// -EIO from close_link retains CPU URMA resources for a retry. If open_link
// fails with link.connection set, use close_link to finish cleanup.
// kProcessExitRequired from open_link or close_link means HCCP teardown failed.
// Keep symmetric HBM and the target registrations alive until process exit.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_link(IoLink*);

// One AIV worker per link. Use the same ordered stream for submit and finish.
// A read transfers each payload after its successful NVMe completion.
[[nodiscard]] int submit_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream, Operation op);
[[nodiscard]] int finish_batches(const IoBatch* batches, uint32_t num_batches,
                                 aclrtStream stream);
} // namespace mflashkv::ascend
