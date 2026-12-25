#pragma once
#include "mflashkv/cuda.hpp"
#include <cuda.h>
#include <vector>

#ifndef MFLASHKV_CUDA_LOCAL_ONLY
#include <infiniband/verbs.h>
#include <doca_verbs.h>
#include <memory>
#include <string>
#include <map>
#endif

namespace mflashkv::cuda::detail {
cudaError_t configure_finish_kernels();
bool cuda_process_exit_required(int error);
int import_geometry(LinkRemoteDevice&, const mflashkv_endpoint&, uint32_t ssd_id, uint64_t first,
                    uint64_t count);
int import_slots(LinkRemoteDevice&, const mflashkv_endpoint&);
int close_roce_link(IoLink*);
int query_roce_link(const IoLink*, LinkLifecycle*);

struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};
struct HostMapping {
    void* gpu = nullptr;
    uint32_t references = 0;
    bool mmio = false;
};
struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    GpuAllocation storage{}, backend{};
    ibv_mr* storage_mr = nullptr;
    ibv_mr* backend_mr = nullptr;
    doca_verbs_qp* qp = nullptr;
    doca_verbs_cq* cq = nullptr;
    NicPeer self{}, peer{};
    // RoCE links reference shared pages. Local links own the mapped ranges.
    struct Mapping {
        void* host;
        uint32_t bytes;
        bool registered;
    };
    std::vector<Mapping> mappings;

    // Local links have no IoContext; retain the GPU and the target QID claim.
    int gpu = 0, target_fd = -1;
};
struct BufferResources {
    ibv_mr* mr = nullptr;
};
} // namespace mflashkv::cuda::detail

#ifndef MFLASHKV_CUDA_LOCAL_ONLY
namespace mflashkv::cuda {
struct IoContext {
    ContextOptions options{};
    std::string hca;
    doca_verbs_context* verbs = nullptr;
    doca_verbs_pd* verbs_pd = nullptr;
    // Borrowed ibverbs views; their owners are the DOCA objects above.
    ibv_context* nic = nullptr;
    uint32_t max_path_mtu = 0;
    bool ooo_reads = false;
    ibv_pd* pd = nullptr;
    bool closing = false, process_exit_required = false;
    uint64_t next_link_id = 1;
    std::map<uintptr_t, detail::HostMapping> mappings;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::cuda
#endif
