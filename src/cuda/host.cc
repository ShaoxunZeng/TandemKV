#include "host_internal.hpp"
#include "rdma_queue.hpp"
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <doca_verbs_bridge.h>
#include <endian.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace mflashkv::cuda::detail {
// Attribute objects carry no live transport resources. QP/CQ/PD/context
// ownership stays in the retryable resource ledger below.
template <typename T, doca_error_t (*Destroy)(T*)> struct VerbsAttribute {
    T* value = nullptr;
    ~VerbsAttribute() {
        if (value)
            (void)Destroy(value);
    }
    VerbsAttribute() = default;
    VerbsAttribute(const VerbsAttribute&) = delete;
    VerbsAttribute& operator=(const VerbsAttribute&) = delete;
};
static int isolate_qp(doca_verbs_qp* qp) {
    VerbsAttribute<doca_verbs_qp_attr, doca_verbs_qp_attr_destroy> a;
    auto error = doca_verbs_qp_attr_create(&a.value);
    if (error == DOCA_SUCCESS)
        error = doca_verbs_qp_attr_set_next_state(a.value, DOCA_VERBS_QP_STATE_ERR);
    if (error == DOCA_SUCCESS)
        error = doca_verbs_qp_modify(qp, a.value, DOCA_VERBS_QP_ATTR_NEXT_STATE);
    if (error != DOCA_SUCCESS) {
        fprintf(stderr, "mflashkv QP isolation: %s\n", doca_error_get_descr(error));
        return -EIO;
    }
    return 0;
}
static bool known_link(const IoContext* c, const LinkResources* r) {
    return c && r &&
           std::any_of(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; });
}
static bool known_buffer(const IoContext* c, const BufferResources* r) {
    return c && r &&
           std::any_of(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; });
}
static int release_buffer(BufferResources* r) {
    if (r->mr) {
        if (ibv_dereg_mr(r->mr))
            return -EIO;
        r->mr = nullptr;
    }
    // Borrowed GPU allocations are never freed here.
    return 0;
}
static int isolate_context(IoContext* c) {
    int result = 0;
    // Always attempt every QP, even when one fails or CUDA is unusable.
    for (const auto& r : c->links)
        if (r->qp) {
            if (isolate_qp(r->qp))
                result = -EIO;
        }
    return result;
}
static int cuda_failure(IoContext* c, cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated)
        return -ECANCELED;
    c->closing = true;
    if (cuda_process_exit_required(e))
        c->process_exit_required = true;
    (void)isolate_context(c);
    fprintf(stderr, "mflashkv CUDA: %s; resources retained%s\n", cudaGetErrorString(e),
            c->process_exit_required ? "; process exit required" : "; close the context");
    return c->process_exit_required ? kProcessExitRequired : -EIO;
}
static int allocate_gpu(IoContext* c, GpuAllocation& a, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - 4095)
        return -EINVAL;
    const int rc = cuda_failure(c, cudaMalloc(&a.base, bytes + 4095));
    if (rc)
        return rc;
    a.address = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.base) + 4095) & ~uintptr_t(4095));
    a.bytes = bytes;
    return 0;
}
static int free_gpu(IoContext* c, GpuAllocation& a) {
    if (!a.base)
        return 0;
    const int rc = cuda_failure(c, cudaFree(a.base));
    if (!rc)
        a = {};
    return rc;
}
static int check_gpu_range(IoContext* c, const void* ptr, size_t bytes, size_t alignment = 1) {
    const auto begin = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || !bytes || begin % alignment || bytes > UINTPTR_MAX - begin)
        return -EINVAL;
    cudaPointerAttributes attr{};
    auto e = cudaPointerGetAttributes(&attr, ptr);
    if (e == cudaErrorInvalidValue) {
        (void)cudaGetLastError();
        return -EINVAL;
    }
    if (int rc = cuda_failure(c, e))
        return rc;
    if (attr.type != cudaMemoryTypeDevice || attr.device != c->options.gpu)
        return -EINVAL;
    CUdeviceptr base = 0;
    size_t size = 0;
    if (cuMemGetAddressRange(&base, &size, CUdeviceptr(ptr)) != CUDA_SUCCESS)
        return -EINVAL;
    return begin >= base && begin - base <= size && bytes <= size - (begin - base) ? 0 : -EINVAL;
}
static void require(bool ok, int error = EIO) {
    if (!ok)
        throw -error;
}
static void verbs_checked(doca_error_t error) {
    if (error != DOCA_SUCCESS) {
        fprintf(stderr, "mflashkv DOCA verbs: %s\n", doca_error_get_descr(error));
        throw error == DOCA_ERROR_NOT_SUPPORTED ? -ENOTSUP : -EIO;
    }
}
static void checked(IoContext* c, cudaError_t e) {
    if (int rc = cuda_failure(c, e))
        throw rc;
}
static void* map_gpu(LinkResources* r, void* ptr, size_t bytes, bool mmio = false) {
    auto* c = r->context;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    require(bytes && address <= UINTPTR_MAX - bytes - 4095, EINVAL);
    const uintptr_t begin = address & ~uintptr_t(4095), end = (address + bytes + 4095) & ~uintptr_t(4095);
    r->mappings.reserve(r->mappings.size() + (end - begin) / 4096);
    uintptr_t first_gpu = 0;
    for (uintptr_t page = begin; page < end; page += 4096) {
        void* host = reinterpret_cast<void*>(page);
        auto inserted = c->mappings.emplace(page, HostMapping{});
        auto& m = inserted.first->second;
        if (inserted.second) {
            auto e = cudaHostRegister(host, 4096, cudaHostRegisterMapped | (mmio ? cudaHostRegisterIoMemory : 0));
            if (e != cudaSuccess) {
                c->mappings.erase(inserted.first);
                checked(c, e);
            }
            m.mmio = mmio;
        } else
            require(m.mmio == mmio, EINVAL);
        // Record ownership before the next CUDA call, which can fail.
        ++m.references;
        r->mappings.push_back({host, 4096, true});
        if (!m.gpu)
            checked(c, cudaHostGetDevicePointer(&m.gpu, host, 0));
        const auto gpu = reinterpret_cast<uintptr_t>(m.gpu);
        if (page == begin)
            first_gpu = gpu;
        require(gpu == first_gpu + page - begin, ENOTSUP);
    }
    return reinterpret_cast<void*>(first_gpu + address - begin);
}
static int release_link(LinkResources* r) {
    auto* c = r->context;
    // Unmap before libmlx5 frees its backing pages. Shared pages stay mapped
    // until the last QP releases them. Each successful step commits immediately.
    while (!r->mappings.empty()) {
        void* host = r->mappings.back().host;
        auto it = c->mappings.find(reinterpret_cast<uintptr_t>(host));
        if (it == c->mappings.end() || !it->second.references)
            return -EIO;
        if (it->second.references == 1) {
            if (int rc = cuda_failure(c, cudaHostUnregister(host)))
                return rc;
            c->mappings.erase(it);
        } else
            --it->second.references;
        r->mappings.pop_back();
    }
    if (r->qp) {
        if (doca_verbs_qp_destroy(r->qp) != DOCA_SUCCESS)
            return -EIO;
        r->qp = nullptr;
    }
    if (r->cq) {
        if (doca_verbs_cq_destroy(r->cq) != DOCA_SUCCESS)
            return -EIO;
        r->cq = nullptr;
    }
    if (r->storage_mr) {
        if (ibv_dereg_mr(r->storage_mr))
            return -EIO;
        r->storage_mr = nullptr;
    }
    if (r->backend_mr) {
        if (ibv_dereg_mr(r->backend_mr))
            return -EIO;
        r->backend_mr = nullptr;
    }
    if (int rc = free_gpu(c, r->storage))
        return rc;
    if (int rc = free_gpu(c, r->backend))
        return rc;
    if (r->device) {
        if (int rc = cuda_failure(c, cudaFree(r->device)))
            return rc;
        r->device = nullptr;
    }
    return 0;
}

static void configure_nic(LinkResources* r, RdmaQueue& backend, uint32_t path_mtu) {
    auto* c = r->context;
    VerbsAttribute<doca_verbs_cq_attr, doca_verbs_cq_attr_destroy> cq_attr;
    verbs_checked(doca_verbs_cq_attr_create(&cq_attr.value));
    verbs_checked(doca_verbs_cq_attr_set_external_datapath_en(cq_attr.value, 1));
    // Even a full scatter Write, its SQ publication, and an outstanding CQ
    // head update fit without draining the NIC inside issue.
    const uint32_t entries = kRnicRing;
    verbs_checked(doca_verbs_cq_attr_set_cq_size(cq_attr.value, entries));
    verbs_checked(doca_verbs_cq_create(c->verbs, cq_attr.value, &r->cq));
    VerbsAttribute<doca_verbs_qp_init_attr, doca_verbs_qp_init_attr_destroy> init;
    verbs_checked(doca_verbs_qp_init_attr_create(&init.value));
    verbs_checked(doca_verbs_qp_init_attr_set_pd(init.value, c->verbs_pd));
    verbs_checked(doca_verbs_qp_init_attr_set_send_cq(init.value, r->cq));
    verbs_checked(doca_verbs_qp_init_attr_set_receive_cq(init.value, r->cq));
    verbs_checked(doca_verbs_qp_init_attr_set_qp_type(init.value, DOCA_VERBS_QP_TYPE_RC));
    verbs_checked(doca_verbs_qp_init_attr_set_external_datapath_en(init.value, 1));
    verbs_checked(doca_verbs_qp_init_attr_set_sq_wr(init.value, entries));
    verbs_checked(doca_verbs_qp_init_attr_set_rq_wr(init.value, 1));
    verbs_checked(doca_verbs_qp_init_attr_set_send_max_sges(init.value, kReadSge));
    verbs_checked(doca_verbs_qp_init_attr_set_receive_max_sges(init.value, 1));
    // GPU_SM_DB updates the send DBREC before ringing the NIC.
    verbs_checked(
        doca_verbs_qp_init_attr_set_send_dbr_mode(init.value, DOCA_VERBS_QP_SEND_DBR_MODE_DBR_VALID));
    if (c->ooo_reads)
        verbs_checked(doca_verbs_qp_init_attr_set_ordering_semantic(init.value,
                                                                    DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW));
    verbs_checked(doca_verbs_qp_create(c->verbs, init.value, &r->qp));
    VerbsAttribute<doca_verbs_qp_attr, doca_verbs_qp_attr_destroy> attr;
    verbs_checked(doca_verbs_qp_attr_create(&attr.value));
    auto* a = attr.value;
    verbs_checked(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_INIT));
    verbs_checked(doca_verbs_qp_attr_set_port_num(a, c->options.port));
    verbs_checked(doca_verbs_qp_attr_set_pkey_index(a, 0));
    verbs_checked(doca_verbs_qp_attr_set_allow_remote_read(a, 1));
    verbs_checked(doca_verbs_qp_attr_set_allow_remote_write(a, 1));
    verbs_checked(doca_verbs_qp_modify(
        r->qp, a,
        DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_PORT_NUM | DOCA_VERBS_QP_ATTR_PKEY_INDEX |
            DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE));
    ibv_gid gid{};
    require(!ibv_query_gid(c->nic, c->options.port, c->options.gid_index, &gid));
    r->self.qpn = doca_verbs_qp_get_qpn(r->qp);
    memcpy(r->self.gid, gid.raw, 16);
    VerbsAttribute<doca_verbs_ah_attr, doca_verbs_ah_attr_destroy> ah;
    verbs_checked(doca_verbs_ah_attr_create(c->verbs, &ah.value));
    const uint8_t ipv4_prefix[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255};
    const bool ipv4 = !memcmp(r->peer.gid, ipv4_prefix, sizeof(ipv4_prefix));
    doca_verbs_gid remote_gid{};
    memcpy(remote_gid.raw, r->peer.gid, 16);
    verbs_checked(doca_verbs_ah_attr_set_addr_type(ah.value, ipv4 ? DOCA_VERBS_ADDR_TYPE_IPv4
                                                                  : DOCA_VERBS_ADDR_TYPE_IPv6));
    verbs_checked(doca_verbs_ah_attr_set_gid(ah.value, remote_gid));
    verbs_checked(doca_verbs_ah_attr_set_sgid_index(ah.value, c->options.gid_index));
    verbs_checked(doca_verbs_ah_attr_set_hop_limit(ah.value, 64));
    verbs_checked(doca_verbs_ah_attr_set_traffic_class(ah.value, c->options.traffic_class));
    verbs_checked(doca_verbs_qp_attr_set_ah_attr(a, ah.value));
    verbs_checked(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_RTR));
    // DOCA encodes the five path MTUs as log2(bytes / 256).
    verbs_checked(doca_verbs_qp_attr_set_path_mtu(a, static_cast<doca_mtu_size>(__builtin_ctz(path_mtu) - 8)));
    verbs_checked(doca_verbs_qp_attr_set_dest_qp_num(a, r->peer.qpn));
    verbs_checked(doca_verbs_qp_attr_set_rq_psn(a, 0));
    verbs_checked(doca_verbs_qp_attr_set_max_dest_rd_atomic(a, c->options.rd_atomic));
    verbs_checked(doca_verbs_qp_attr_set_min_rnr_timer(a, 12));
    verbs_checked(doca_verbs_qp_modify(r->qp, a,
                                       DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_AH_ATTR |
                                           DOCA_VERBS_QP_ATTR_PATH_MTU | DOCA_VERBS_QP_ATTR_DEST_QP_NUM |
                                           DOCA_VERBS_QP_ATTR_RQ_PSN | DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC |
                                           DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER));
    verbs_checked(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_RTS));
    verbs_checked(doca_verbs_qp_attr_set_sq_psn(a, 0));
    verbs_checked(doca_verbs_qp_attr_set_ack_timeout(a, 14));
    verbs_checked(doca_verbs_qp_attr_set_retry_cnt(a, 3));
    verbs_checked(doca_verbs_qp_attr_set_rnr_retry(a, 3));
    verbs_checked(doca_verbs_qp_attr_set_max_rd_atomic(a, c->options.rd_atomic));
    verbs_checked(doca_verbs_qp_modify(r->qp, a,
                                       DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                                           DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                                           DOCA_VERBS_QP_ATTR_RNR_RETRY |
                                           DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC));
    void* sq = nullptr;
    void* rq = nullptr;
    void* cq = nullptr;
    uint32_t sq_entries = 0, rq_entries = 0, rq_stride = 0, cq_entries = 0;
    uint8_t cq_stride = 0;
    doca_verbs_qp_get_wq(r->qp, &sq, &sq_entries, &rq, &rq_entries, &rq_stride);
    doca_verbs_cq_get_wq(r->cq, &cq, &cq_entries, &cq_stride);
    uint64_t* cq_uar = nullptr;
    uint32_t *cq_ci = nullptr, *cq_arm = nullptr;
    doca_verbs_cq_get_dbr_addr(r->cq, &cq_uar, &cq_ci, &cq_arm);
    require(sq && cq && cq_stride == 64 && sq_entries && sq_entries <= 65535 &&
                !(sq_entries & (sq_entries - 1)) && cq_entries && !(cq_entries & (cq_entries - 1)),
            ENOTSUP);
    for (unsigned i = 0; i < cq_entries; ++i)
        reinterpret_cast<mlx5_cqe64*>(cq)[i].op_own = 0xf1;
    auto& n = backend.nic;
    n.sq_num = doca_verbs_qp_get_qpn(r->qp);
    n.sq_num_shift8 = n.sq_num << 8;
    n.sq_num_shift8_be = htobe32(n.sq_num_shift8);
    n.sq_num_shift8_be_1ds = htobe32(n.sq_num_shift8 | 1);
    n.sq_num_shift8_be_2ds = htobe32(n.sq_num_shift8 | 2);
    n.sq_num_shift8_be_3ds = htobe32(n.sq_num_shift8 | 3);
    n.sq_num_shift8_be_4ds = htobe32(n.sq_num_shift8 | 4);
    n.sq_wqe_num = sq_entries;
    n.sq_wqe_mask = n.sq_wqe_num - 1;
    n.sq_wqe_daddr = static_cast<uint8_t*>(map_gpu(r, sq, sq_entries * 64));
    n.sq_dbrec = static_cast<__be32*>(
        map_gpu(r, static_cast<uint32_t*>(doca_verbs_qp_get_dbr_addr(r->qp)) + MLX5_SND_DBR, 4));
    n.sq_db = static_cast<uint64_t*>(map_gpu(r, doca_verbs_qp_get_uar_addr(r->qp), 8, true));
    n.cq_sq.cqe_daddr = static_cast<uint8_t*>(map_gpu(r, cq, cq_entries * 64));
    n.cq_sq.cq_num = doca_verbs_cq_get_cqn(r->cq);
    n.cq_sq.cqe_num = cq_entries;
    n.cq_sq.cqe_mask = cq_entries - 1;
    n.cq_sq.cqe_size = 64;
    n.cq_sq.dbrec = static_cast<__be32*>(map_gpu(r, cq_ci, 4));
    n.cq_sq.mem_type = DOCA_GPUNETIO_VERBS_MEM_TYPE_HOST;
    n.nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
    n.mem_type = DOCA_GPUNETIO_VERBS_MEM_TYPE_HOST;
}
static bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.rkey && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}
static int import_endpoint(const LinkOptions& options, DeviceLink& q) {
    const auto& e = options.endpoint;
    if (!mflashkv_valid_path_mtu(e.path_mtu) || !e.qpn || !valid_region(e.sq, uint64_t(e.depth) * 64) ||
        !valid_region(e.cq, uint64_t(e.depth) * 16) || !valid_region(e.data, uint64_t(e.depth) * kBlockBytes) ||
        !valid_region(e.sqdb, 4) || !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    if (int rc = import_geometry(q.remote, e, options.ssd_id, options.first_block, options.block_count))
        return rc;
    auto& m = q.remote.memory;
    m.sq = e.sq;
    m.cq = e.cq;
    m.data = e.data;
    m.sqdb = e.sqdb;
    m.cqdb = e.cqdb;
    return import_slots(q.remote, e);
}
} // namespace mflashkv::cuda::detail

namespace mflashkv::cuda {
int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* buffer) {
    if (!c || !buffer || buffer->context || buffer->resources || bytes < kBlockBytes)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::check_gpu_range(c, address, bytes))
        return rc;
    CUdeviceptr allocation = 0;
    size_t allocation_bytes = 0;
    unsigned sync_memops = 1;
    if (cuMemGetAddressRange(&allocation, &allocation_bytes, CUdeviceptr(address)) != CUDA_SUCCESS ||
        cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, allocation) != CUDA_SUCCESS)
        return -EIO;
    try {
        auto owner = std::make_unique<detail::BufferResources>();
        auto* r = owner.get();
        c->buffers.push_back(std::move(owner));
        // Publish the cleanup identity before registration; failures are retryable.
        buffer->context = c;
        buffer->resources = r;
        errno = 0;
        r->mr = ibv_reg_mr(c->pd, address, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!r->mr)
            return errno ? -errno : -EIO;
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
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (c->closing)
        if (int rc = detail::isolate_context(c))
            return rc;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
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
int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.hca || !*options.hca || options.gpu < 0 || options.gid_index < 0 || options.gid_index > 255 ||
        !options.port || options.port > 255 || options.traffic_class > 255 ||
        (options.path_mtu && !mflashkv_valid_path_mtu(options.path_mtu)) ||
        !options.timeout_ns || options.timeout_ns > INT64_MAX || !options.rd_atomic || options.rd_atomic > 16)
        return -EINVAL;
    std::unique_ptr<IoContext> owner;
    try {
        owner = std::make_unique<IoContext>();
        owner->hca = options.hca;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* c = owner.get();
    c->options = options;
    c->options.hca = c->hca.c_str();
    const auto device = cudaSetDevice(options.gpu);
    if (device != cudaSuccess) {
        (void)cudaGetLastError();
        return device == cudaErrorInvalidDevice ? -EINVAL : detail::cuda_failure(c, device);
    }
    int rc = 0;
    try {
        int major = 0;
        detail::checked(c, cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, options.gpu));
        detail::require(major >= 8, ENOTSUP);
        detail::checked(c, detail::configure_finish_kernels());
        if (major >= 9) {
            int ordering = 0;
            detail::require(cuDeviceGetAttribute(&ordering, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING,
                                                 options.gpu) == CUDA_SUCCESS);
            detail::require(ordering >= CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER, ENOTSUP);
        }
        int count = 0;
        auto** list = ibv_get_device_list(&count);
        detail::require(list);
        doca_error_t opened = DOCA_ERROR_NOT_FOUND;
        for (int i = 0; i < count; ++i)
            if (!strcmp(ibv_get_device_name(list[i]), options.hca)) {
                opened = doca_verbs_bridge_verbs_context_create(list[i], 0, &c->verbs);
                break;
            }
        ibv_free_device_list(list);
        detail::verbs_checked(opened);
        c->nic = doca_verbs_bridge_get_ibv_ctx(c->verbs);
        detail::require(c->nic, ENODEV);
        ibv_port_attr port{};
        detail::require(!ibv_query_port(c->nic, options.port, &port));
        const uint32_t active_mtu = 128U << port.active_mtu;
        c->max_path_mtu = options.path_mtu ? std::min(active_mtu, options.path_mtu) : active_mtu;
        detail::VerbsAttribute<doca_verbs_device_attr, doca_verbs_device_attr_free> caps;
        detail::verbs_checked(doca_verbs_query_device(c->verbs, &caps.value));
        const auto ooo = doca_verbs_device_attr_get_is_ordering_semantic_supported(
            caps.value, DOCA_VERBS_QP_ORDERING_SEMANTIC_OOO_RW, DOCA_VERBS_QP_TYPE_RC);
        if (ooo != DOCA_ERROR_NOT_SUPPORTED)
            detail::verbs_checked(ooo);
        c->ooo_reads = ooo == DOCA_SUCCESS;
        detail::verbs_checked(doca_verbs_pd_create(c->verbs, &c->verbs_pd));
        c->pd = doca_verbs_bridge_verbs_pd_get_ibv_pd(c->verbs_pd);
        detail::require(c->pd);
    } catch (int error) {
        rc = error;
    }
    *out = owner.release();
    if (rc) {
        const int cleanup = close_context(out);
        return cleanup ? cleanup : rc;
    }
    return 0;
}
int prepare_link(IoContext* c, const LinkOptions& options, IoLink* link, mflashkv_endpoint* peer) {
    if (!c || !link || !peer || link->transport != LinkTransport::None)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    DeviceLink initial{};
    initial.transport = LinkTransport::RoCE;
    if (int rc = detail::import_endpoint(options, initial))
        return rc;
    for (const auto& r : c->links)
        if (r->peer.qpn == options.endpoint.qpn && !memcmp(r->peer.gid, options.endpoint.gid, 16))
            return -EEXIST;
    detail::LinkResources* r = nullptr;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        r = owner.get();
        r->context = c;
        r->id = c->next_link_id++;
        r->peer.qpn = options.endpoint.qpn;
        memcpy(r->peer.gid, options.endpoint.gid, 16);
        c->links.push_back(std::move(owner)); // ledger owns every subsequent allocation
        detail::checked(c, cudaSetDevice(c->options.gpu));
        detail::RdmaQueue backend{};
        const auto path_mtu = std::min(c->max_path_mtu, options.endpoint.path_mtu);
        detail::configure_nic(r, backend, path_mtu);
        int rc = detail::allocate_gpu(c, r->storage, sizeof(LocalStorage));
        if (rc)
            throw rc;
        rc = detail::allocate_gpu(c, r->backend, sizeof(backend));
        if (rc)
            throw rc;
        detail::checked(c, cudaMemset(r->storage.address, 0, r->storage.bytes));
        unsigned sync_memops = 1;
        detail::require(cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                              CUdeviceptr(r->storage.base)) == CUDA_SUCCESS);
        detail::require(cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                              CUdeviceptr(r->backend.base)) == CUDA_SUCCESS);
        r->storage_mr = ibv_reg_mr(c->pd, r->storage.address, r->storage.bytes, IBV_ACCESS_LOCAL_WRITE);
        detail::require(r->storage_mr);
        r->backend_mr = ibv_reg_mr(c->pd, r->backend.address, r->backend.bytes, IBV_ACCESS_LOCAL_WRITE);
        detail::require(r->backend_mr);
        backend.lkey = r->backend_mr->lkey;
        detail::checked(c, cudaMemcpy(r->backend.address, &backend, sizeof(backend), cudaMemcpyHostToDevice));
        initial.link_id = r->id;
        initial.timeout_ns = c->options.timeout_ns;
        initial.local.storage = static_cast<LocalStorage*>(r->storage.address);
        initial.local.lkey = r->storage_mr->lkey;
        initial.remote.connection = static_cast<detail::RdmaQueue*>(r->backend.address);
        detail::checked(c, cudaMalloc(&r->device, sizeof(DeviceLink)));
        detail::checked(c, cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        // The caller can launch the first batch on a nonblocking stream.
        detail::checked(c, cudaStreamSynchronize(nullptr));
        r->lifecycle = LinkLifecycle::Prepared;
        link->transport = initial.transport;
        link->context = c;
        link->resources = r;
        link->link_id = r->id;
        link->local = {initial.local.storage, r->storage_mr};
        link->remote = {{r->peer, r->self, r->qp, r->cq}, initial.remote.nvme, initial.remote.memory};
        link->device = r->device;
        *peer = {};
        peer->abi = MFLASHKV_ABI;
        peer->path_mtu = path_mtu;
        peer->qid = options.endpoint.qid;
        peer->qpn = r->self.qpn;
        memcpy(peer->gid, r->self.gid, 16);
        return 0;
    } catch (int rc) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return rc;
    } catch (const std::bad_alloc&) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return -ENOMEM;
    }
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
int detail::query_roce_link(const IoLink* link, LinkLifecycle* out) {
    if (!known_link(link->context, link->resources))
        return -EINVAL;
    *out = link->context->closing ? LinkLifecycle::RecoveryRequired : link->resources->lifecycle;
    return 0;
}
int detail::close_roce_link(IoLink* link) {
    auto* c = link->context;
    auto* r = link->resources;
    if (!detail::known_link(c, r))
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (r->qp) {
        if (detail::isolate_qp(r->qp))
            return -EIO;
    }
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_link(r))
        return rc;
    c->links.erase(
        std::find_if(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; }));
    link->transport = LinkTransport::None;
    link->device = nullptr;
    link->context = nullptr;
    link->resources = nullptr;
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
    const int isolation = detail::isolate_context(c);
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
        return rc;
    if (isolation)
        return isolation;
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
    if (!c->mappings.empty())
        return -EIO;
    if (c->verbs_pd) {
        if (doca_verbs_pd_destroy(c->verbs_pd) != DOCA_SUCCESS)
            return -EIO;
        c->verbs_pd = nullptr;
        c->pd = nullptr;
    }
    if (c->verbs) {
        if (doca_verbs_context_destroy(c->verbs) != DOCA_SUCCESS)
            return -EIO;
        c->verbs = nullptr;
        c->nic = nullptr;
    }
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv::cuda
