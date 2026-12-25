#include "mflashkv/ascend.hpp"
#include "udma.hpp"
#include "host_device/shmemi_host_device_constant.h"
#include <hccp_ctx.h>
#include <hccp_async_ctx.h>
#include <hccp_async.h>
#include <ub/umdk/urma/urma_api.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <memory>
#include <new>

namespace mflashkv::ascend {
// A context, private NPU SQ/CQ, and imported CTP belong to this link.
struct Connection {
    urma_context_t* cpu = nullptr;
    urma_jfc_t* cq = nullptr;
    urma_jfr_t* rq = nullptr;
    urma_jetty_t* jetty = nullptr;
    void* ra = nullptr;
    void* npu_cq = nullptr;
    void* npu_jetty = nullptr;
    void* imported = nullptr;
    bool process_exit_required = false;
};

namespace {
int find_source(const LinkOptions& options, HccpDevEidInfo& source)
{
    HccpEid eid{};
    if (inet_pton(AF_INET6, options.source_eid, eid.raw) != 1)
        return -EINVAL;
    RaInfo info{NETWORK_OFFLINE, options.physical_device};
    unsigned count = 0;
    if (RaGetDevEidInfoNum(info, &count))
        return -EIO;
    if (!count)
        return -ENODEV;
    std::unique_ptr<HccpDevEidInfo[]> entries(new (std::nothrow) HccpDevEidInfo[count]);
    if (!entries)
        return -ENOMEM;
    if (RaGetDevEidInfoList(info, entries.get(), &count))
        return -EIO;
    for (unsigned i = 0; i < count; ++i) {
        if (!std::memcmp(entries[i].eid.raw, eid.raw, sizeof(eid.raw))) {
            source = entries[i];
            return 0;
        }
    }
    return -ENODEV;
}

int open_cpu(Connection& c, const char* device_name, const uint8_t* target_eid)
{
    auto* device = urma_get_device_by_name(const_cast<char*>(device_name));
    if (!device)
        return -ENODEV;
    uint32_t count = 0;
    auto* eids = urma_get_eid_list(device, &count);
    if (!eids)
        return -ENODEV;
    uint32_t index = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        if (!std::memcmp(eids[i].eid.raw, target_eid, sizeof(eids[i].eid.raw))) {
            index = eids[i].eid_index;
            break;
        }
    }
    urma_free_eid_list(eids);
    if (index == UINT32_MAX)
        return -ENODEV;
    c.cpu = urma_create_context(device, index);
    if (!c.cpu)
        return -EIO;

    urma_jfc_cfg_t cq{};
    cq.depth = 64;
    c.cq = urma_create_jfc(c.cpu, &cq);
    if (!c.cq)
        return -EIO;
    urma_jfr_cfg_t rq{};
    rq.depth = 32;
    rq.trans_mode = URMA_TM_RM;
    rq.jfc = c.cq;
    rq.max_sge = 1;
    c.rq = urma_create_jfr(c.cpu, &rq);
    if (!c.rq)
        return -EIO;
    urma_jetty_cfg_t jetty{};
    jetty.flag.bs.share_jfr = 1;
    jetty.shared.jfr = c.rq;
    jetty.jfs_cfg.depth = 32;
    jetty.jfs_cfg.trans_mode = URMA_TM_RM;
    jetty.jfs_cfg.max_sge = jetty.jfs_cfg.max_rsge = 1;
    jetty.jfs_cfg.jfc = c.cq;
    c.jetty = urma_create_jetty(c.cpu, &jetty);
    return c.jetty ? 0 : -EIO;
}

int open_npu(Connection& c, unsigned physical_device, const HccpDevEidInfo& source,
             UdmaOwnedQueue& queue)
{
    CtxInitCfg cfg{};
    cfg.mode = NETWORK_OFFLINE;
    CtxInitAttr attr{};
    attr.phyId = physical_device;
    attr.ub.eidIndex = source.eidIndex;
    attr.ub.eid = source.eid;
    if (RaCtxInit(&cfg, &attr, &c.ra))
        return -EIO;

    CqInfoT cq{};
    cq.in.depth = shm::UDMA_CQ_DEPTH_DEFAULT;
    cq.in.ub.mode = JFC_MODE_USER_CTL_NORMAL;
    if (RaCtxCqCreate(c.ra, &cq, &c.npu_cq))
        return -EIO;
    QpCreateAttr qp{};
    qp.scqHandle = qp.rcqHandle = qp.srqHandle = c.npu_cq;
    qp.rqDepth = shm::UDMA_RQ_DEPTH_DEFAULT;
    // A full NVMe wave uses at most depth - 1 one-block payload WQEs.
    static_assert(shm::UDMA_SQ_DEPTH_DEFAULT >= depth);
    qp.sqDepth = shm::UDMA_SQ_DEPTH_DEFAULT;
    qp.transportMode = CONN_RM;
    qp.ub.mode = JETTY_MODE_USER_CTL_NORMAL;
    qp.ub.flag.bs.shareJfr = 1;
    qp.ub.jfsFlag.bs.errorSuspend = 1;
    qp.ub.rnrRetry = 7;
    qp.ub.errTimeout = 16;
    QpCreateInfo info{};
    if (RaCtxQpCreate(c.ra, &qp, &info, &c.npu_jetty))
        return -EIO;
    if (info.ub.wqebbSize != 64 || cq.out.cqeSize != 64)
        return -EPROTO;
    queue.sq = info.ub.sqBuffVa;
    queue.cq = cq.out.bufAddr;
    queue.sqdb = info.ub.dbAddr;
    queue.cqdb = cq.out.swdbAddr;
    // HCCP sizes the SQ in work requests; its producer index counts 64-byte basic blocks.
    queue.sq_depth = qp.sqDepth * shm::UDMA_MAX_SQE_BB_NUM;
    queue.cq_depth = cq.in.depth;
    return 0;
}

int import_target(Connection& c, const HccpDevEidInfo& source, uint32_t& tpn)
{
    GetTpCfg npu_cfg{};
    npu_cfg.flag.bs.ctp = 1;
    npu_cfg.transMode = CONN_RM;
    npu_cfg.localEid = source.eid;
    const auto& target = c.jetty->jetty_id;
    std::memcpy(npu_cfg.peerEid.raw, target.eid.raw, sizeof(target.eid.raw));
    HccpTpInfo npu_tp{};
    unsigned npu_count = 1;
    void* request = nullptr;
    if (RaGetTpInfoListAsync(c.ra, &npu_cfg, &npu_tp, &npu_count, &request))
        return -EIO;
    AsyncReqResult result{};
    int poll;
    while ((poll = RaGetAsyncReqResult(request, &result)) == OTHERS_EAGAIN)
        usleep(1000);
    if (poll || result.reqResult)
        return -EIO;

    urma_get_tp_cfg_t cpu_cfg{};
    cpu_cfg.flag.bs.ctp = 1;
    cpu_cfg.trans_mode = URMA_TM_RM;
    cpu_cfg.local_eid = target.eid;
    std::memcpy(cpu_cfg.peer_eid.raw, source.eid.raw, sizeof(source.eid.raw));
    urma_tp_info_t cpu_tp{};
    uint32_t cpu_count = 1;
    if (urma_get_tp_list(c.cpu, &cpu_cfg, &cpu_count, &cpu_tp))
        return -EIO;
    if (!npu_count || !cpu_count)
        return -ENETUNREACH;

    struct ImportKey {
        urma_jetty_id_t jetty;
        urma_transport_mode_t mode;
    } key{target, URMA_TM_RM};
    QpImportInfoT qp{};
    static_assert(sizeof(key) <= sizeof(qp.in.key.value));
    std::memcpy(qp.in.key.value, &key, sizeof(key));
    qp.in.key.size = sizeof(key);
    qp.in.ub.mode = JETTY_IMPORT_MODE_EXP;
    qp.in.ub.type = TARGET_TYPE_JETTY;
    qp.in.ub.tpType = URMA_CTP;
    auto& route = qp.in.ub.expImportCfg;
    route.tpHandle = npu_tp.tpHandle;
    route.peerTpHandle = cpu_tp.tp_handle;
    route.txPsn = route.rxPsn = 1;
    if (RaCtxQpImport(c.ra, &qp, &c.imported))
        return -EIO;
    tpn = qp.out.ub.tpn;
    return 0;
}

template<class T, class Destroy>
bool release_cpu(T*& handle, Destroy destroy)
{
    if (handle && destroy(handle))
        return false;
    handle = nullptr;
    return true;
}
} // namespace

size_t link_storage_bytes()
{
    return sizeof(DeviceLink);
}

int open_link(const LinkOptions& options, const mflashkv_urma_endpoint& wire,
              void* storage, IoLink* out)
{
    if (!out || out->connection || !storage || reinterpret_cast<uintptr_t>(storage) % alignof(DeviceLink) ||
        !options.cpu_device || !options.source_eid || !options.max_polls)
        return -EINVAL;
    DeviceLink image{};
    int rc = initialize_udma_link(image.link, image.endpoint, wire, options.first_block, options.block_count);
    if (rc)
        return rc;
    HccpDevEidInfo source{};
    rc = find_source(options, source);
    if (rc)
        return rc;

    auto* c = new (std::nothrow) Connection;
    if (!c)
        return -ENOMEM;
    out->connection = c;
    rc = open_cpu(*c, options.cpu_device, wire.regions[0].eid);
    if (!rc)
        rc = open_npu(*c, options.physical_device, source, image.endpoint.queue);
    if (!rc)
        rc = import_target(*c, source, image.endpoint.tpn);
    image.max_polls = options.max_polls;
    if (!rc && aclrtMemcpy(storage, sizeof(image), &image, sizeof(image), ACL_MEMCPY_HOST_TO_DEVICE))
        rc = -EIO;
    if (rc) {
        const int cleanup = close_link(out);
        return cleanup ? cleanup : rc;
    }
    out->device = static_cast<DeviceLink*>(storage);
    return 0;
}

int close_link(IoLink* link)
{
    if (!link)
        return -EINVAL;
    auto* c = link->connection;
    if (!c)
        return 0;
    if (c->process_exit_required)
        return kProcessExitRequired;
    link->device = nullptr;
    // HCCP can consume its handle even when the underlying destroy fails.
    // Stop here on error: dependencies and memory stay live until process exit.
    if ((c->imported && RaCtxQpUnimport(c->ra, c->imported)) ||
        (c->npu_jetty && RaCtxQpDestroy(c->npu_jetty)) ||
        (c->npu_cq && RaCtxCqDestroy(c->ra, c->npu_cq)) ||
        (c->ra && RaCtxDeinit(c->ra))) {
        c->process_exit_required = true;
        return kProcessExitRequired;
    }
    c->imported = c->npu_jetty = c->npu_cq = c->ra = nullptr;
    if (!release_cpu(c->jetty, urma_delete_jetty) || !release_cpu(c->rq, urma_delete_jfr) ||
        !release_cpu(c->cq, urma_delete_jfc) || !release_cpu(c->cpu, urma_delete_context))
        return -EIO;
    delete c;
    link->connection = nullptr;
    return 0;
}
} // namespace mflashkv::ascend
