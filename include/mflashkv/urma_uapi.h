#pragma once
#include "target_uapi.h"

#define MFLASHKV_URMA_ABI 1
#define MFLASHKV_URMA_DATA_CHUNKS (MFLASHKV_DATA_BYTES / MFLASHKV_DATA_CHUNK_BYTES)
enum mflashkv_urma_region_id {
    MFLASHKV_URMA_SQ, MFLASHKV_URMA_CQ, MFLASHKV_URMA_SQDB,
    MFLASHKV_URMA_CQDB, MFLASHKV_URMA_DATA,
    MFLASHKV_URMA_REGIONS = MFLASHKV_URMA_DATA + MFLASHKV_URMA_DATA_CHUNKS
};
/* Segment extent is page granular. addr/bytes name the logical subregion.
 * token is a capability: exchange only with the owner of this NVMe link. */
struct mflashkv_urma_region {
    __u8 eid[16];
    __u64 va, len;
    __u32 attr, token_id, token, reserved;
    __u64 addr;
    __u32 bytes, reserved2;
};
struct mflashkv_urma_endpoint {
    __u32 abi, data_chunks;
    /* Shared NVMe geometry and SSD DMA addresses. RoCE qpn/gid/rkey fields
     * are unused; the region descriptors below carry UDMA capabilities. */
    struct mflashkv_endpoint nvme;
    struct mflashkv_urma_region regions[MFLASHKV_URMA_REGIONS];
};
struct mflashkv_urma_request {
    __u32 index, qid, state, registered_segments;
    struct mflashkv_urma_endpoint endpoint;
};
#define MFLASHKV_URMA_PREPARE _IOC(_IOC_READ | _IOC_WRITE, 'G', 6, 0)
