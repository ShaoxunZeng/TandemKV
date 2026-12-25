#include "udma.hpp"
#include <ub/umdk/urma/urma_types.h>
#include <ub/urma/udma/udma_abi.h>
#include <cerrno>
#include <cstring>

namespace mflashkv::ascend {
int initialize_udma_link(Link& link, UdmaEndpoint& endpoint, const mflashkv_urma_endpoint& wire,
                         uint64_t first, uint64_t count, uint16_t first_cid)
{
    const auto& n = wire.nvme;
    if (wire.abi != MFLASHKV_URMA_ABI || n.abi != MFLASHKV_ABI || n.depth != depth ||
        n.buffer_slots != depth || wire.data_chunks != 1 || n.qid > MFLASHKV_QPS ||
        n.buffer_kind != MFLASHKV_BUFFER_DRAM)
        return -EPROTO;
    if (!n.lba_bytes || page_bytes % n.lba_bytes)
        return -EINVAL;
    const auto blocks = n.ns_blocks / (page_bytes / n.lba_bytes);
    if (first >= blocks || count > blocks - first)
        return -ERANGE;
    Geometry g{};
    g.first_block = first;
    g.block_count = count ? count : blocks - first;
    g.nsid = n.nsid;
    g.qid = n.qid;
    g.lba_bytes = n.lba_bytes;
    for (unsigned i = 0; i < depth; ++i) {
        if (!n.data_dma[i] || n.data_dma[i] % page_bytes)
            return -EINVAL;
        g.slot_dma[i] = n.data_dma[i];
    }
    int rc = initialize_link(link, g, first_cid);
    if (rc)
        return rc;

    constexpr unsigned sizes[] = {depth * sizeof(nvme::Command), depth * sizeof(nvme::Completion),
                                  4, 4, depth * page_bytes};
    endpoint = {};
    for (unsigned i = 0; i <= MFLASHKV_URMA_DATA; ++i) {
        const auto& r = wire.regions[i];
        urma_seg_attr_t attr{};
        attr.value = r.attr;
        const unsigned access = i == MFLASHKV_URMA_CQ ? URMA_ACCESS_READ : URMA_ACCESS_READ | URMA_ACCESS_WRITE;
        if (r.bytes != sizes[i] || !r.va || r.len < r.bytes || r.addr < r.va ||
            r.addr - r.va > r.len - r.bytes || r.len > UINT64_MAX - r.va ||
            (r.token_id >> UDMA_TID_SHIFT) > 0xfffff || (r.token_id & ((1u << UDMA_TID_SHIFT) - 1)) ||
            std::memcmp(r.eid, wire.regions[0].eid, sizeof(r.eid)) ||
            attr.bs.access != access || attr.bs.token_policy != URMA_TOKEN_PLAIN_TEXT)
            return -EPROTO;

        auto& out = endpoint.regions[i];
        // UDMA WQEs store the target EID in reverse byte order.
        auto* eid = reinterpret_cast<uint8_t*>(out.eid);
        for (size_t j = 0; j < sizeof(r.eid); ++j)
            eid[j] = r.eid[sizeof(r.eid) - 1 - j];
        out.address = r.addr;
        out.tid = r.token_id >> UDMA_TID_SHIFT;
        out.token = r.token;
    }
    return 0;
}
} // namespace mflashkv::ascend
