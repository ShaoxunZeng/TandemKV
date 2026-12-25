#pragma once
#include "mflashkv/local_uapi.h"
#include <cstdint>

namespace seasonzeng {

inline constexpr uint32_t kQidOpAcquire    = 1;
inline constexpr uint32_t kQidOpRelease    = 2;
inline constexpr uint32_t kQidOpStatus     = 3;
inline constexpr uint32_t kQidOpCheckpoint = 4;

struct QidNvmeCursor {
    uint32_t sq_tail = 0;
    uint32_t cq_head = 0;
    uint32_t cq_phase = 1;
    uint16_t next_cid = 0;
    uint16_t reserved = 0;
};

struct QidDaemonReq {
    uint32_t op = 0;
    uint32_t slot = 0;
    QidNvmeCursor cursor{};
};

struct QidDaemonResp {
    int32_t status = 0;
    uint32_t ssd_index = 0;
    uint32_t qid = 0;
    QidNvmeCursor cursor{};
    mflashkv_local_claim claim{};
};

} // namespace seasonzeng
