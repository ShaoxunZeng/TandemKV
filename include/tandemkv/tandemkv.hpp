#pragma once
// Top-level public C++/CUDA SDK header for TandemKV:
//   1. User-Space CPU NVMe/RDMA Driver (vfio-pci / SPDK-style / libibverbs) & Lightweight GPU-CPU Queue
//   2. Asynchronous CPU Cache Maintenance (Exact LRU & SGLang-Compatible RadixTree) over HBM Block Address/Epoch Tables
//   3. Active CPU SSD Proxy (Contiguous Bulk RDMA Staging + Zero-SM / Hopper TMA Bulk HBM Copies)

#include "mflashkv/cpu_spdk.hpp"
#include "mflashkv/hybrid_lru.hpp"

#ifdef __CUDACC__
#include "../../src/cpu_spdk/hybrid_async_radix.cuh"
#endif

namespace tandemkv {

using mflashkv::IoBatch;
using mflashkv::IoLinkDevice;
using mflashkv::IoRequest;
using mflashkv::IoStatus;
using mflashkv::Operation;
using mflashkv::kBlockBytes;

#ifdef __CUDACC__
using SharedNvmeLink      = mflashkv::cpu_spdk::SharedNvmeLink;
using VfioNvmeController  = mflashkv::cpu_spdk::VfioNvmeController;
using VfioNvmeQueuePair   = mflashkv::cpu_spdk::VfioNvmeQueuePair;
using VfioNvmeLink        = mflashkv::cpu_spdk::VfioNvmeLink;
using CpuQueueChannel     = mflashkv::cpu_spdk::CpuQueueChannel;
using CpuLinkDevice       = mflashkv::cpu_spdk::CpuLinkDevice;
using CpuFinishPolicy     = mflashkv::cpu_spdk::CpuFinishPolicy;
using CpuLinkTransport    = mflashkv::cpu_spdk::CpuLinkTransport;
using CpuCustomBackendOps = mflashkv::cpu_spdk::CpuCustomBackendOps;
using CpuSpdkLinkContext  = mflashkv::cpu_spdk::CpuSpdkLinkContext;
using CpuSpdkWorkerPool   = mflashkv::cpu_spdk::CpuSpdkWorkerPool;
using CpuAsyncLruEngine   = mflashkv::hybrid_lru::CpuAsyncLruEngine;
using CpuAsyncRadixEngine = seasonzeng::hybrid_lru::CpuAsyncRadixEngine;
#ifdef MFLASHKV_ENABLE_RDMA
using RemoteRdmaOptions   = mflashkv::cpu_spdk::RemoteRdmaOptions;
using HbmRdmaRegistration = mflashkv::cpu_spdk::HbmRdmaRegistration;
using RemoteRdmaLink      = mflashkv::cpu_spdk::RemoteRdmaLink;
#endif
using mflashkv::cpu_spdk::submit_batches;
using mflashkv::cpu_spdk::finish_batches;
#else
using CpuFinishPolicy     = mflashkv::cpu_spdk::CpuFinishPolicy;
using CpuSpdkSession      = mflashkv::cpu_spdk::CpuSpdkSession;
using HybridLruHandle     = mflashkv::hybrid_lru::HybridLruHandle;
using mflashkv::cpu_spdk::create_session;
using mflashkv::cpu_spdk::destroy_session;
using mflashkv::cpu_spdk::submit_batches_host;
using mflashkv::cpu_spdk::finish_batches_host;
#endif

} // namespace tandemkv
