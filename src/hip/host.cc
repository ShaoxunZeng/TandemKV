#include "mflashkv/hip.hpp"
#include <hip/hip_runtime.h>
// rocm-xio's rdma-ep: it owns the verbs objects and the GPU-resident queue pair.
#include <gda-backend.hpp>
#include <ibv-wrapper.hpp>
#include <queue-pair.hpp>
#include <rdma-common.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace xrdma = xio::rdma_ep;

namespace mflashkv::hip::detail {
struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};
struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    GpuAllocation storage{};
    ibv_mr* storage_mr = nullptr;
    NicPeer self{}, peer{};
};
struct BufferResources {
    ibv_mr* mr = nullptr;
};
} // namespace mflashkv::hip::detail

namespace mflashkv::hip {
struct IoContext {
    ContextOptions options{};
    std::string hca, provider;
    // One Backend is one verbs context, PD, CQ and RC QP.
    std::unique_ptr<xrdma::Backend> backend;
    uint32_t active_mtu = 0;
    uint64_t wall_clock_hz = 0;
    bool closing = false, connected = false;
    uint64_t next_link_id = 1;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::hip

namespace mflashkv::hip::detail {
static bool known_link(const IoContext* c, const LinkResources* r) {
    return c && r &&
           std::any_of(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; });
}
static bool known_buffer(const IoContext* c, const BufferResources* r) {
    return c && r &&
           std::any_of(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; });
}
static int hip_failure(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    fprintf(stderr, "mflashkv HIP: %s\n", hipGetErrorString(e));
    return e == hipErrorOutOfMemory ? -ENOMEM : -EIO;
}
// Stops the NIC from touching GPU memory before that memory is released.
static int isolate_qp(IoContext* c) {
    auto* qp = c->backend ? c->backend->get_ibv_qp() : nullptr;
    if (!qp || !c->connected)
        return 0;
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_ERR;
    if (xrdma::modify_qp_dispatch(c->backend->get_provider(), qp, &attr, IBV_QP_STATE)) {
        fprintf(stderr, "mflashkv QP isolation failed\n");
        return -EIO;
    }
    return 0;
}
static int release_buffer(BufferResources* r) {
    if (r->mr) {
        if (xrdma::ibv.dereg_mr(r->mr))
            return -EIO;
        r->mr = nullptr;
    }
    // Borrowed GPU allocations are never freed here.
    return 0;
}
static int allocate_gpu(GpuAllocation& a, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - 4095)
        return -EINVAL;
    if (int rc = hip_failure(hipMalloc(&a.base, bytes + 4095)))
        return rc;
    a.address = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.base) + 4095) & ~uintptr_t(4095));
    a.bytes = bytes;
    return 0;
}
static int free_gpu(GpuAllocation& a) {
    if (!a.base)
        return 0;
    if (int rc = hip_failure(hipFree(a.base)))
        return rc;
    a = {};
    return 0;
}
// Each successful step commits immediately, so a failed release can be retried.
static int release_link(LinkResources* r) {
    if (r->storage_mr) {
        if (xrdma::ibv.dereg_mr(r->storage_mr))
            return -EIO;
        r->storage_mr = nullptr;
    }
    if (int rc = free_gpu(r->storage))
        return rc;
    if (r->device) {
        if (int rc = hip_failure(hipFree(r->device)))
            return rc;
        r->device = nullptr;
    }
    return 0;
}
static bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.rkey && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}
static int import_endpoint(const LinkOptions& options, DeviceLink& q) {
    const auto& e = options.endpoint;
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) || !e.qpn || !e.qid ||
        e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) || e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        e.buffer_kind > MFLASHKV_BUFFER_HBM || !valid_region(e.sq, uint64_t(e.depth) * 64) ||
        !valid_region(e.cq, uint64_t(e.depth) * 16) || !valid_region(e.data, uint64_t(e.depth) * kBlockBytes) ||
        !valid_region(e.sqdb, 4) || !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (options.first_block >= total || options.block_count > total - options.first_block)
        return -EINVAL;
    auto& n = q.remote.nvme;
    n = {options.ssd_id,
         e.nsid,
         e.qid,
         e.lba_bytes,
         e.ns_blocks,
         e.depth,
         e.buffer_slots,
         options.first_block,
         options.block_count ? options.block_count : total - options.first_block};
    auto& m = q.remote.memory;
    m.sq = e.sq;
    m.cq = e.cq;
    m.data = e.data;
    m.sqdb = e.sqdb;
    m.cqdb = e.cqdb;
    m.buffer_kind = e.buffer_kind;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
        m.data_dma[i] = e.data_dma[i];
    }
    return 0;
}
} // namespace mflashkv::hip::detail

namespace mflashkv::hip {
int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.hca || !*options.hca || options.gpu < 0 || options.traffic_class > 255 ||
        !options.timeout_ns || options.timeout_ns > INT64_MAX || !options.rd_atomic ||
        options.rd_atomic > 16 || options.nic_queue_depth < 128 || options.nic_queue_depth > 32768 ||
        (options.nic_queue_depth & (options.nic_queue_depth - 1)))
        return -EINVAL;
    auto provider = xrdma::Provider::UNKNOWN; // probes every provider rocm-xio was built with
    if (options.provider && *options.provider) {
        provider = xrdma::provider_from_string(options.provider);
        if (provider == xrdma::Provider::UNKNOWN)
            return -EINVAL;
    }
    if (!xrdma::ibv.is_initialized)
        return -ENOSYS;
    std::unique_ptr<IoContext> owner;
    try {
        owner = std::make_unique<IoContext>();
        owner->hca = options.hca;
        if (options.provider)
            owner->provider = options.provider;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* c = owner.get();
    c->options = options;
    c->options.hca = c->hca.c_str();
    c->options.provider = options.provider ? c->provider.c_str() : nullptr;
    if (hipSetDevice(options.gpu) != hipSuccess)
        return -EINVAL;
    int rate = 0;
    if (int rc = detail::hip_failure(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, options.gpu)))
        return rc;
    if (rate <= 0)
        return -ENOTSUP;
    c->wall_clock_hz = uint64_t(rate) * 1000; // HIP reports kHz

    xrdma::BackendConfig config{};
    config.provider = provider;
    config.gpu_device_id = options.gpu;
    config.sq_depth = int(options.nic_queue_depth);
    config.cq_depth = int(options.nic_queue_depth);
    config.traffic_class = int(options.traffic_class);
    config.loopback = false;
    config.hca_list = c->options.hca;
    try {
        c->backend = std::make_unique<xrdma::Backend>(config);
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    // rocm-xio aborts the process when the device cannot be opened.
    if (c->backend->init())
        return -EIO;
    // Without a device-verbs provider there is no GPU-resident queue pair.
    if (!c->backend->get_gpu_qp() || !c->backend->get_ibv_qp() || !c->backend->get_pd())
        return -ENOTSUP;
    ibv_port_attr port{};
    if (xrdma::ibv.query_port(c->backend->get_context(), 1, &port))
        return -EIO;
    c->active_mtu = 128U << port.active_mtu;
    if (!mflashkv_valid_path_mtu(c->active_mtu))
        return -ENOTSUP;
    *out = owner.release();
    return 0;
}

int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* buffer) {
    if (!c || !address || !buffer || buffer->context || buffer->resources || bytes < kBlockBytes)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    if (int rc = detail::hip_failure(hipSetDevice(c->options.gpu)))
        return rc;
    try {
        auto owner = std::make_unique<detail::BufferResources>();
        auto* r = owner.get();
        // rocm-xio registers GPU memory through its DMA-BUF export.
        r->mr = xrdma::ibv.reg_mr(c->backend->get_pd(), address, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!r->mr)
            return -EIO;
        c->buffers.push_back(std::move(owner));
        buffer->context = c;
        buffer->resources = r;
        buffer->view = {static_cast<uint8_t*>(address), bytes, r->mr->lkey};
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
}

int unregister_buffer(IoBuffer* buffer) {
    if (!buffer)
        return -EINVAL;
    if (!buffer->context && !buffer->resources)
        return 0;
    auto* c = buffer->context;
    auto* r = buffer->resources;
    if (!detail::known_buffer(c, r))
        return -EINVAL;
    if (int rc = detail::hip_failure(hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(hipDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_buffer(r))
        return rc;
    c->buffers.erase(
        std::find_if(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; }));
    buffer->context = nullptr;
    buffer->resources = nullptr;
    buffer->view = {};
    return 0;
}

int prepare_link(IoContext* c, const LinkOptions& options, IoLink* link, mflashkv_endpoint* peer) {
    if (!c || !link || !peer || link->resources || link->context)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    // The context's single queue pair cannot be reconnected to another target.
    if (c->connected)
        return -EBUSY;
    auto initial = std::make_unique<DeviceLink>();
    if (int rc = detail::import_endpoint(options, *initial))
        return rc;
    // rocm-xio connects at the port's active MTU and cannot be told to go lower.
    if (options.endpoint.path_mtu < c->active_mtu) {
        fprintf(stderr, "mflashkv: target path MTU %u is below the local active MTU %u\n",
                options.endpoint.path_mtu, c->active_mtu);
        return -ENOTSUP;
    }
    if (int rc = detail::hip_failure(hipSetDevice(c->options.gpu)))
        return rc;
    detail::LinkResources* r = nullptr;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        r = owner.get();
        c->links.push_back(std::move(owner)); // ledger owns every subsequent allocation
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    r->context = c;
    r->id = c->next_link_id++;
    r->peer.qpn = options.endpoint.qpn;
    memcpy(r->peer.gid, options.endpoint.gid, 16);
    const auto fail = [&](int rc) {
        if (!detail::release_link(r))
            c->links.pop_back();
        return rc;
    };
    if (int rc = detail::allocate_gpu(r->storage, sizeof(LocalStorage)))
        return fail(rc);
    if (int rc = detail::hip_failure(hipMemset(r->storage.address, 0, r->storage.bytes)))
        return fail(rc);
    r->storage_mr = xrdma::ibv.reg_mr(c->backend->get_pd(), r->storage.address, r->storage.bytes,
                                     IBV_ACCESS_LOCAL_WRITE);
    if (!r->storage_mr)
        return fail(-EIO);
    initial->link_id = r->id;
    initial->timeout_ns = c->options.timeout_ns;
    initial->wall_clock_hz = c->wall_clock_hz;
    initial->rd_atomic = c->options.rd_atomic;
    initial->local = {static_cast<LocalStorage*>(r->storage.address), r->storage_mr->lkey};
    initial->remote.connection = c->backend->get_gpu_qp();
    void* device = nullptr;
    if (int rc = detail::hip_failure(hipMalloc(&device, sizeof(DeviceLink))))
        return fail(rc);
    r->device = static_cast<DeviceLink*>(device);
    if (int rc = detail::hip_failure(
            hipMemcpy(r->device, initial.get(), sizeof(DeviceLink), hipMemcpyHostToDevice)))
        return fail(rc);

    xrdma::DestInfo remote{};
    remote.qpn = int(options.endpoint.qpn);
    memcpy(remote.gid.raw, options.endpoint.gid, 16);
    c->connected = true; // from here on the QP may hold state and is isolated on close
    if (c->backend->connect_to_peer(remote)) {
        c->closing = true;
        return -EIO;
    }
    const xrdma::DestInfo self = c->backend->get_local_dest_info();
    r->self.qpn = uint32_t(self.qpn);
    memcpy(r->self.gid, self.gid.raw, 16);
    // The caller can launch the first batch on a nonblocking stream.
    if (int rc = detail::hip_failure(hipDeviceSynchronize())) {
        c->closing = true;
        return rc;
    }
    r->lifecycle = LinkLifecycle::Prepared;
    link->context = c;
    link->resources = r;
    link->link_id = r->id;
    link->local = {initial->local.storage, r->storage_mr};
    link->remote = {{r->peer, r->self}, initial->remote.nvme, initial->remote.memory};
    link->device = r->device;
    *peer = {};
    peer->abi = MFLASHKV_ABI;
    peer->path_mtu = c->active_mtu;
    peer->qid = options.endpoint.qid;
    peer->qpn = r->self.qpn;
    memcpy(peer->gid, r->self.gid, 16);
    return 0;
}

int activate_link(IoLink* link) {
    if (!link || !detail::known_link(link->context, link->resources))
        return -EINVAL;
    if (link->context->closing)
        return -ESHUTDOWN;
    if (link->resources->lifecycle != LinkLifecycle::Prepared)
        return -EINVAL;
    link->resources->lifecycle = LinkLifecycle::Ready;
    return 0;
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    if (!link->context && !link->resources) {
        *out = LinkLifecycle::Empty;
        return 0;
    }
    if (!detail::known_link(link->context, link->resources))
        return -EINVAL;
    *out = link->context->closing ? LinkLifecycle::RecoveryRequired : link->resources->lifecycle;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    if (!link->resources && !link->context)
        return 0;
    auto* c = link->context;
    auto* r = link->resources;
    if (!detail::known_link(c, r))
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = detail::isolate_qp(c))
        return rc;
    if (int rc = detail::hip_failure(hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(hipDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_link(r))
        return rc;
    c->links.erase(
        std::find_if(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; }));
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->local = {};
    link->remote = {};
    link->link_id = 0;
    return 0;
}

int close_context(IoContext** holder) {
    if (!holder)
        return -EINVAL;
    auto* c = *holder;
    if (!c)
        return 0;
    c->closing = true;
    if (int rc = detail::isolate_qp(c))
        return rc;
    if (int rc = detail::hip_failure(hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(hipDeviceSynchronize()))
        return rc;
    while (!c->links.empty()) {
        if (int rc = detail::release_link(c->links.back().get()))
            return rc;
        c->links.pop_back();
    }
    while (!c->buffers.empty()) {
        if (int rc = detail::release_buffer(c->buffers.back().get()))
            return rc;
        c->buffers.pop_back();
    }
    c->backend.reset(); // destroys the QP, CQ and PD and closes the device
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv::hip
