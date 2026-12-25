#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <cuda_runtime.h>
#include <cstring>
#include <memory>
#include <new>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::cuda::detail {
// Both transports use the same namespace geometry and SSD-visible slot addresses.
int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth || e.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth,
                   e.buffer_slots, first, count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}

int import_slots(LinkRemoteDevice& remote, const mflashkv_endpoint& e) {
    for (uint32_t i = 0; i < remote.nvme.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return -EINVAL;
        remote.memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

// The runtime and driver APIs use the same codes for terminal device errors.
bool cuda_process_exit_required(int error) {
    switch (error) {
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorECCUncorrectable:
    case cudaErrorContextIsDestroyed:
        return true;
    default:
        return false;
    }
}

static int cuda_error(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorNotSupported)
        return -ENOTSUP;
    if (e == cudaErrorInvalidDevice) {
        (void)cudaGetLastError();
        return -ENODEV;
    }
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static int cuda_error(CUresult e) {
    if (e == CUDA_SUCCESS)
        return 0;
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static void checked(cudaError_t e) {
    if (int rc = cuda_error(e))
        throw rc;
}
static uint8_t* map_local(LinkResources& r, off_t offset, uint32_t bytes, unsigned int flags = 0) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED)
        throw -errno;
    r.mappings.push_back({host, bytes, false});
    checked(cudaHostRegister(host, bytes, cudaHostRegisterMapped | flags));
    r.mappings.back().registered = true;
    void* device = nullptr;
    checked(cudaHostGetDevicePointer(&device, host, 0));
    return static_cast<uint8_t*>(device);
}

static void map_staging(LinkResources& r, RemoteMemory& memory, const mflashkv_local_claim& claim) {
    const auto& e = claim.target.endpoint;
    auto* db = map_local(r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, cudaHostRegisterIoMemory);
    memory.sqdb = {reinterpret_cast<uintptr_t>(db + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(db + e.cqdb.addr), 0, sizeof(uint32_t)};
    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command);
    const uint32_t cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;
    size_t cq_offset = sq_bytes;
    uint8_t *queues, *pool;
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        CUipcMemHandle handle;
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle));
        memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        CUdeviceptr ptr;
        if (int rc = cuda_error(cuIpcOpenMemHandle(&ptr, handle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)))
            throw rc;
        queues = reinterpret_cast<uint8_t*>(ptr);
        cq_offset = MFLASHKV_SQ_BYTES;
        pool = queues + MFLASHKV_QUEUE_BYTES;
    } else {
        queues = map_local(r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes);
        pool = map_local(r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes);
    }
    memory.sq = {reinterpret_cast<uintptr_t>(queues), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(queues + cq_offset), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(pool), 0, pool_bytes};
}
} // namespace mflashkv::cuda::detail

namespace mflashkv::cuda {
int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.target_device || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX)
        return -EINVAL;
    cudaDeviceProp gpu{};
    if (int rc = detail::cuda_error(cudaSetDevice(o.gpu)))
        return rc;
    if (int rc = detail::cuda_error(cudaGetDeviceProperties(&gpu, o.gpu)))
        return rc;
    if (gpu.major < 8)
        return -ENOTSUP;
    if (int rc = detail::cuda_error(detail::configure_finish_kernels()))
        return rc;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        auto* r = owner.get();
        // Reserve the doorbell, queue and data mappings before claiming the QID.
        r->mappings.reserve(3);
        r->gpu = o.gpu;
        r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
        if (r->target_fd < 0)
            return -errno;
        link->transport = LinkTransport::Local;
        link->resources = owner.release();
        r->lifecycle = LinkLifecycle::Prepared;
        mflashkv_local_claim claim{};
        claim.target.index = o.index;
        claim.target.qid = o.qid;
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim))
            throw -errno;
        DeviceLink initial{};
        initial.transport = LinkTransport::Local;
        initial.timeout_ns = o.timeout_ns;
        if (int rc = detail::import_geometry(initial.remote, claim.target.endpoint, o.index, o.first_block,
                                              o.block_count))
            throw rc;
        if (initial.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM) {
            if (memcmp(gpu.uuid.bytes, claim.ipc.gpu_uuid, sizeof(gpu.uuid.bytes)))
                throw -EXDEV;
            if (gpu.major >= 9 && gpu.gpuDirectRDMAWritesOrdering < cudaGPUDirectRDMAWritesOrderingOwner)
                throw -ENOTSUP;
        }
        // A claim consumes the QID. Only the successful claim owns the current slot addresses.
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim))
            throw -errno;
        if (int rc = detail::import_slots(initial.remote, claim.target.endpoint))
            throw rc;
        // Keep the imported addresses on the host even if descriptor setup fails.
        link->remote = {{}, initial.remote.nvme, initial.remote.memory};
        detail::map_staging(*r, link->remote.memory, claim);
        initial.remote.memory = link->remote.memory;
        detail::checked(cudaMalloc(&r->device, sizeof(initial)));
        detail::checked(cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        detail::checked(cudaStreamSynchronize(nullptr));
        link->device = r->device;
        r->lifecycle = LinkLifecycle::Ready;
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    } catch (int rc) {
        if (rc == kProcessExitRequired)
            return rc;
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    }
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    *out = link->transport == LinkTransport::Local ? link->resources->lifecycle : LinkLifecycle::Empty;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return 0;
    auto* r = link->resources;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = detail::cuda_error(cudaSetDevice(r->gpu)))
        return rc;
    if (r->device) {
        if (int rc = detail::cuda_error(cudaDeviceSynchronize()))
            return rc;
        if (int rc = detail::cuda_error(cudaFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
    }
    while (!r->mappings.empty()) {
        auto& m = r->mappings.back();
        if (m.registered) {
            if (int rc = detail::cuda_error(cudaHostUnregister(m.host)))
                return rc;
            m.registered = false;
        }
        if (munmap(m.host, m.bytes))
            return -errno;
        r->mappings.pop_back();
    }
    const auto& memory = link->remote.memory;
    if (memory.buffer_kind == MFLASHKV_BUFFER_HBM && memory.sq.addr) {
        if (int rc = detail::cuda_error(cuIpcCloseMemHandle(memory.sq.addr)))
            return rc;
    }
    const int rc = close(r->target_fd) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv::cuda
