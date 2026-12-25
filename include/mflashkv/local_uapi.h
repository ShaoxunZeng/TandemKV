#pragma once
#include "target_uapi.h"

struct mflashkv_local_ipc { __u8 gpu_uuid[16], ipc_handle[64]; };
struct mflashkv_local_hbm { struct mflashkv_hbm_request target; struct mflashkv_local_ipc ipc; };
struct mflashkv_local_claim { struct mflashkv_request target; struct mflashkv_local_ipc ipc; };

#define MFLASHKV_LOCAL_CLAIM   _IOC(_IOC_READ | _IOC_WRITE, 'G', 7, 0)
#define MFLASHKV_LOCAL_SET_HBM _IOW('G', 8, struct mflashkv_local_hbm)
/* Same buffer as CLAIM. QUERY returns geometry and the HBM owner's GPU UUID.
 * Only CLAIM consumes the QID and exports its IPC handle. */
#define MFLASHKV_LOCAL_QUERY   _IOC(_IOC_READ | _IOC_WRITE, 'G', 9, 0)
/* File offsets for the claimed QID. sqdb/cqdb.addr are offsets into the
 * doorbell mapping and sqdb.bytes is its length. DATA maps the whole DRAM slot pool. */
#define MFLASHKV_LOCAL_DB_OFFSET    0U
#define MFLASHKV_LOCAL_QUEUE_OFFSET MFLASHKV_DATA_CHUNK_BYTES
#define MFLASHKV_LOCAL_DATA_OFFSET  (2U * MFLASHKV_DATA_CHUNK_BYTES)
#define MFLASHKV_LOCAL_RETIRED      4U
