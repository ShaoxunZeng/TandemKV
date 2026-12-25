#pragma once
#include <linux/types.h>
#include <linux/ioctl.h>
#define MFLASHKV_ABI 6
/* RoCE path MTU in bytes. PREPARE offers a maximum; CONNECT returns the selection. */
static inline int mflashkv_valid_path_mtu(__u32 bytes)
{
    return bytes >= 256 && bytes <= 4096 && !(bytes & (bytes - 1));
}
#define MFLASHKV_MAX_TARGETS 8
#define MFLASHKV_QPS 160
/* Largest actual queue depth (256, 512, 1024 or 2048 per QID); the endpoint
 * carries one slot DMA address per entry of the largest depth. */
#define MFLASHKV_DEPTH 2048
/* DRAM payload pools are allocated in chunks of at most this many bytes. */
#define MFLASHKV_DATA_CHUNK_BYTES (1024U * 1024U)
#define MFLASHKV_SQ_BYTES (MFLASHKV_DEPTH * 64U)
#define MFLASHKV_CQ_BYTES (MFLASHKV_DEPTH * 16U)
#define MFLASHKV_QUEUE_BYTES (MFLASHKV_SQ_BYTES + MFLASHKV_CQ_BYTES)
#define MFLASHKV_DATA_BYTES (MFLASHKV_DEPTH * 4096U)
#define MFLASHKV_HBM_BYTES (MFLASHKV_QUEUE_BYTES + MFLASHKV_DATA_BYTES)
#define MFLASHKV_HBM_PAGES (MFLASHKV_HBM_BYTES / 4096U)
/* Snapshot only: a connected QP may fail immediately after QUERY returns. */
enum mflashkv_target_state {
    MFLASHKV_NVME_READY=0, MFLASHKV_PREPARED=1, MFLASHKV_CONNECTED=2, MFLASHKV_FAULTED=3
};
struct mflashkv_region { __u64 addr; __u32 rkey, bytes; };
enum mflashkv_buffer_kind { MFLASHKV_BUFFER_DRAM=0, MFLASHKV_BUFFER_HBM=1 };
struct mflashkv_endpoint {
    __u32 abi, qpn;
    __u8 gid[16];
    struct mflashkv_region sq, cq, data, sqdb, cqdb;
    /* SSD DMA addresses, not CUDA pointers or RNIC IOVAs. */
    __u64 data_dma[MFLASHKV_DEPTH], ns_blocks;
    __u32 lba_bytes, db_stride;
    __u32 qid, depth, buffer_slots, nsid;
    __u32 buffer_kind, path_mtu;
};
struct mflashkv_hbm_request {
    __u32 index, qid;
    __s32 dma_buf_fd;
    __u32 reserved;
};
struct mflashkv_request {
    __u32 index, qid, state, registered_mrs;
    __u32 setup_wrs, created_qps, initialized_qps, reserved;
    struct mflashkv_endpoint endpoint;
};
/* struct mflashkv_request exceeds the 14-bit ioctl size field: the numbers carry
 * no size and both sides copy sizeof(struct mflashkv_request). */
#define MFLASHKV_QUERY   _IOC(_IOC_READ | _IOC_WRITE, 'G', 1, 0)
#define MFLASHKV_PREPARE _IOC(_IOC_READ | _IOC_WRITE, 'G', 2, 0)
#define MFLASHKV_CONNECT _IOC(_IOC_READ | _IOC_WRITE, 'G', 3, 0)
#define MFLASHKV_STOP    _IOC(_IOC_WRITE, 'G', 4, 0)
#define MFLASHKV_SET_HBM _IOW('G', 5, struct mflashkv_hbm_request)
