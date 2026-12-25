#pragma once
#include "queue.hpp"
#include "mflashkv/urma_uapi.h"

namespace mflashkv::ascend {
struct UdmaRegion {
    uint64_t eid[2], address;
    uint32_t tid, token;
};
struct UdmaOwnedQueue {
    uint64_t sq, cq, sqdb, cqdb;
    uint32_t sq_depth, cq_depth, head, tail;
};
struct UdmaEndpoint {
    UdmaRegion regions[MFLASHKV_URMA_DATA + 1];
    UdmaOwnedQueue queue;
    uint32_t tpn;
};
struct DeviceLink : IoLinkDevice {
    Link link;
    UdmaEndpoint endpoint;
    uint32_t max_polls;
};
int initialize_udma_link(Link& link, UdmaEndpoint& device_endpoint, const mflashkv_urma_endpoint& endpoint,
                         uint64_t first_block, uint64_t block_count, uint16_t first_cid = 0);
} // namespace mflashkv::ascend
