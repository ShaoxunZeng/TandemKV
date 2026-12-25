#pragma once
// Public SDK header for MFlashKV CPU SPDK Polled NVMe + GPU-CPU Shared Queue Backend.
//
// - CUDA translation units (.cu) receive full inline device + host definitions.
// - Pure C++ host translation units (.cc) can link against libtandemkv.a via the
//   C++ host entrypoints below without requiring nvcc in the caller.

#include "mflashkv/batch.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#include "../../src/cpu_spdk/cpu_spdk_queue.cuh"

namespace mflashkv::cpu_spdk {
using SharedNvmeLink      = seasonzeng::SharedNvmeLink;
using VfioNvmeController  = seasonzeng::vfio_nvme::VfioNvmeController;
using VfioNvmeQueuePair   = seasonzeng::vfio_nvme::VfioNvmeQueuePair;
using VfioNvmeLink        = seasonzeng::cpu_driver::VfioNvmeLink;
using CpuQueueChannel     = seasonzeng::cpu_driver::CpuQueueChannel;
using CpuLinkDevice       = seasonzeng::cpu_driver::CpuLinkDevice;
using CpuFinishPolicy     = seasonzeng::cpu_driver::CpuFinishPolicy;
using CpuLinkTransport    = seasonzeng::cpu_driver::CpuLinkTransport;
using CpuCustomBackendOps = seasonzeng::cpu_driver::CpuCustomBackendOps;
using CpuSpdkLinkContext  = seasonzeng::cpu_driver::CpuSpdkLinkContext;
using CpuSpdkWorkerPool   = seasonzeng::cpu_driver::CpuSpdkWorkerPool;
#ifdef MFLASHKV_ENABLE_RDMA
using RemoteRdmaOptions   = seasonzeng::cpu_driver::RemoteRdmaOptions;
using HbmRdmaRegistration = seasonzeng::cpu_driver::HbmRdmaRegistration;
using RemoteRdmaLink      = seasonzeng::cpu_driver::RemoteRdmaLink;
#endif
using seasonzeng::cpu_driver::submit_batches;
using seasonzeng::cpu_driver::finish_batches;
} // namespace mflashkv::cpu_spdk

#else

namespace mflashkv::cpu_spdk {

enum class CpuFinishPolicy : uint32_t {
    Batch = 0,
    Streaming = 1,
    DirectHbm = 2,
    AsyncTma = 3
};

struct CpuSpdkSession;

// Opaque C++ host wrapper implemented in libtandemkv.a for non-CUDA (.cc / pybind11) callers
int create_session(CpuSpdkSession** out, const char* sock_or_direct_uri, int num_links,
                   int gpu_id, int numa_node, int spdk_workers,
                   const int* spdk_cores, CpuFinishPolicy policy = CpuFinishPolicy::Streaming);
IoLinkDevice* session_device_link(CpuSpdkSession* s, int link_idx);
uint64_t session_link_blocks(const CpuSpdkSession* s, int link_idx);
int submit_batches_host(const IoBatch* d_batches, unsigned batch_count, cudaStream_t stream,
                        Operation op = Operation::Read,
                        CpuFinishPolicy policy = CpuFinishPolicy::Streaming);
int finish_batches_host(const IoBatch* d_batches, unsigned batch_count, cudaStream_t stream,
                        CpuFinishPolicy policy = CpuFinishPolicy::Streaming);
void destroy_session(CpuSpdkSession* s);

} // namespace mflashkv::cpu_spdk
#endif
