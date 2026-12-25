#pragma once
// CPU User-Space Remote NVMe-over-RDMA Backend (libibverbs, Zero GPU NIC/NVMe Driver).
//
// Wire-compatible with upstream MFlashKV target/mflashkv_target.ko (MFLASHKV_ABI == 6,
// 5 bounded target FastReg MRs: sq, cq, data, sqdb, cqdb; zero target-side CPU polling).
//
// Supports TWO data-landing paths transparently under the exact same CpuQueueChannel ABI:
//   1. DirectHbm (GPUDirect RDMA): registers the GPU HBM KV cache pool via ibv_reg_mr
//      (nvidia-peermem) or ibv_reg_dmabuf_mr (CUDA 12+ Linux DMA-BUF), then executes
//      up to 16-SGE scatter IBV_WR_RDMA_READ directly from remote SSD ep.data into
//      scattered GPU HBM KV slots (0 GPU SM, 0 host DRAM copy, ~1 us GPU finish).
//   2. Host-Staged (Streaming / Batch / AsyncTma): RDMA-READs remote ep.data into local
//      NUMA-pinned host staging memory (mapped into GPU UVA) and incrementally sets
//      ready_bitmap bits so the GPU AsyncTMA background stream overlaps H2D scatter
//      with both remaining remote NVMe reads and layer compute (works even without
//      nvidia-peermem or DMA-BUF GPUDirect RDMA!).

#ifdef MFLASHKV_ENABLE_RDMA

#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"
#include "mflashkv/target_uapi.h"
#include "../../tools/qid_client.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <numa.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace seasonzeng::cpu_driver {

inline constexpr uint32_t kRdmaMaxSge   = 30;   // Up to 30 scattered 4 KiB HBM pages (120 KiB) per RDMA READ/WRITE WR (clamped to HCA max_sge)
inline constexpr uint32_t kRdmaSqDepth  = 1024; // RNIC Send Queue WR depth
inline constexpr uint32_t kRdmaCqDepth  = 1024; // RNIC Completion Queue CQE depth

// Pinned host-side RDMA control staging buffer (1 per RemoteRdmaLink)
struct alignas(4096) RdmaCtrlBuffer {
    alignas(64) mflashkv::nvme::Command sq[MFLASHKV_DEPTH];
    alignas(64) mflashkv::nvme::Completion cq[MFLASHKV_DEPTH];
    alignas(64) uint32_t sq_db_val;
    alignas(64) uint32_t cq_db_val;
    alignas(64) uint64_t order_scratch;
};

struct RemoteRdmaOptions {
    std::string hca_name;       // e.g. "mlx5_bond_0" (empty = auto-pick first active RoCE/IB HCA)
    uint8_t port = 1;           // IB/RoCE port number (1-based)
    int gid_index = 3;          // RoCEv2 IPv4 GID index (commonly 3 on Mellanox/NVIDIA ConnectX)
    uint8_t traffic_class = 0;  // DSCP / TClass for RoCEv2
    uint8_t max_rd_atomic = 16; // Outstanding RDMA READs per RC QP
    int gpu = 0;                // Local GPU owning HBM KV cache
    int numa_node = 0;          // NUMA node local to NIC & GPU
};

struct HbmRdmaRegistration {
    ibv_mr* mr = nullptr;
    int dmabuf_fd = -1;
    void* addr = nullptr;
    size_t bytes = 0;
    uint32_t lkey = 0;
    bool via_dmabuf = false;

    void unregister() {
        if (mr) {
            ibv_dereg_mr(mr);
            mr = nullptr;
        }
        if (dmabuf_fd >= 0) {
            ::close(dmabuf_fd);
            dmabuf_fd = -1;
        }
        addr = nullptr;
        bytes = 0;
        lkey = 0;
        via_dmabuf = false;
    }
};

// Represents one connected Remote NVMe queue over RDMA (MFlashKV target ABI 6).
struct RemoteRdmaLink {
    RemoteRdmaOptions opt{};
    mflashkv_endpoint remote_ep{};
    mflashkv_endpoint local_peer{};

    // Queue geometry & persistent host-side NVMe ring cursors
    uint32_t depth = MFLASHKV_DEPTH;
    uint32_t lba_bytes = 4096;
    uint32_t nsid = 1;
    uint64_t total_4k_blocks = 0;
    uint32_t sq_tail = 0;
    uint32_t cq_head = 0;
    uint32_t cq_phase = 1;
    uint16_t next_cid = 0;

    // libibverbs resources (may optionally borrow shared ctx/pd across multi-link striping so one HBM MR lkey works on all links)
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    bool owns_ctx = true;
    bool owns_pd = true;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    uint32_t max_send_sge = 16;

    // Pinned NUMA-local control + 8 MiB staging data buffers
    RdmaCtrlBuffer* ctrl = nullptr;
    ibv_mr* ctrl_mr = nullptr;
    uint8_t* host_data = nullptr;
    uint8_t* dev_data = nullptr; // GPU UVA pointer for Host-Staged / AsyncTMA mode
    size_t data_bytes = 0;
    ibv_mr* data_mr = nullptr;
    bool host_data_registered_cuda = false;

    static ibv_mtu bytes_to_ibv_mtu(uint32_t bytes) {
        switch (bytes) {
            case 256:  return IBV_MTU_256;
            case 512:  return IBV_MTU_512;
            case 1024: return IBV_MTU_1024;
            case 2048: return IBV_MTU_2048;
            case 4096: return IBV_MTU_4096;
            default:   return IBV_MTU_1024;
        }
    }

    static bool valid_region(const mflashkv_region& r, uint64_t min_bytes) {
        return r.addr != 0 && r.rkey != 0 && r.bytes >= min_bytes && r.bytes <= UINT64_MAX - r.addr;
    }

    static mflashkv_endpoint load_endpoint_file(const std::string& path) {
        mflashkv_endpoint ep{};
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(&ep), sizeof(ep))) {
            throw std::runtime_error("Failed to read remote endpoint file: " + path);
        }
        return ep;
    }

    static void save_endpoint_file(const std::string& path, const mflashkv_endpoint& ep) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.write(reinterpret_cast<const char*>(&ep), sizeof(ep))) {
            throw std::runtime_error("Failed to write local peer endpoint file: " + path);
        }
    }

    // Open HCA (or borrow shared_ctx/shared_pd), create RC QP connected to `ep`, allocate pinned NUMA ctrl & staging MRs,
    // and populate `local_peer` (ready to write to peer.bin for target_ctl connect).
    void open(const mflashkv_endpoint& ep, const RemoteRdmaOptions& options,
              ibv_context* shared_ctx = nullptr, ibv_pd* shared_pd = nullptr) {
        close();
        opt = options;
        remote_ep = ep;

        if (ep.abi != MFLASHKV_ABI) {
            throw std::runtime_error("Remote endpoint ABI mismatch (expected " +
                                     std::to_string(MFLASHKV_ABI) + ", got " + std::to_string(ep.abi) + ")");
        }
        if (!ep.depth || ep.depth > MFLASHKV_DEPTH || (ep.depth & (ep.depth - 1)) != 0 ||
            !ep.lba_bytes || (mflashkv::kBlockBytes % ep.lba_bytes) != 0 ||
            !mflashkv_valid_path_mtu(ep.path_mtu) || !ep.qpn) {
            throw std::runtime_error("Invalid remote mflashkv_endpoint geometry/MTU/QPN");
        }
        if (!valid_region(ep.sq, uint64_t(ep.depth) * 64) ||
            !valid_region(ep.cq, uint64_t(ep.depth) * 16) ||
            !valid_region(ep.data, uint64_t(ep.depth) * mflashkv::kBlockBytes) ||
            !valid_region(ep.sqdb, 4) || !valid_region(ep.cqdb, 4)) {
            throw std::runtime_error("Invalid remote mflashkv_endpoint MR regions");
        }

        depth = ep.depth;
        lba_bytes = ep.lba_bytes;
        nsid = ep.nsid ? ep.nsid : 1;
        total_4k_blocks = ep.ns_blocks / (mflashkv::kBlockBytes / ep.lba_bytes);
        sq_tail = 0;
        cq_head = 0;
        cq_phase = 1;
        next_cid = 0;

        check_cuda(cudaSetDevice(opt.gpu), "RemoteRdmaLink cudaSetDevice");

        if (shared_ctx) {
            ctx = shared_ctx;
            owns_ctx = false;
        } else {
            owns_ctx = true;
            int num_devs = 0;
            ibv_device** devs = ibv_get_device_list(&num_devs);
            if (!devs || num_devs <= 0) {
                throw std::runtime_error("ibv_get_device_list found no RDMA devices");
            }
            ibv_device* chosen = nullptr;
            for (int i = 0; i < num_devs; ++i) {
                const char* name = ibv_get_device_name(devs[i]);
                if (!opt.hca_name.empty()) {
                    if (opt.hca_name == name) {
                        chosen = devs[i];
                        break;
                    }
                } else {
                    // Auto-pick first device with an active port
                    ibv_context* probe = ibv_open_device(devs[i]);
                    if (probe) {
                        ibv_port_attr pattr{};
                        if (ibv_query_port(probe, opt.port, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
                            chosen = devs[i];
                            opt.hca_name = name;
                            ibv_close_device(probe);
                            break;
                        }
                        ibv_close_device(probe);
                    }
                }
            }
            if (chosen) ctx = ibv_open_device(chosen);
            ibv_free_device_list(devs);
            if (!ctx) {
                throw std::runtime_error("Failed to open RDMA HCA: " +
                                         (opt.hca_name.empty() ? std::string("<auto>") : opt.hca_name));
            }
        }

        ibv_device_attr dev_attr{};
        uint8_t rd_atomic = opt.max_rd_atomic;
        uint32_t max_sge = kRdmaMaxSge;
        if (ibv_query_device(ctx, &dev_attr) == 0) {
            if (dev_attr.max_qp_rd_atom > 0 && dev_attr.max_qp_rd_atom < rd_atomic) {
                rd_atomic = uint8_t(dev_attr.max_qp_rd_atom);
            }
            if (dev_attr.max_sge > 0 && uint32_t(dev_attr.max_sge) < max_sge) {
                max_sge = uint32_t(dev_attr.max_sge);
            }
            if (dev_attr.max_sge_rd > 0 && uint32_t(dev_attr.max_sge_rd) < max_sge) {
                max_sge = uint32_t(dev_attr.max_sge_rd);
            }
        }
        max_send_sge = max_sge;

        ibv_port_attr port_attr{};
        if (ibv_query_port(ctx, opt.port, &port_attr) != 0) {
            close();
            throw std::runtime_error("ibv_query_port failed on " + opt.hca_name);
        }
        const uint32_t local_mtu_bytes = 128u << uint32_t(port_attr.active_mtu);
        const uint32_t negotiated_mtu = std::min(ep.path_mtu, local_mtu_bytes);

        if (shared_pd) {
            pd = shared_pd;
            owns_pd = false;
        } else {
            owns_pd = true;
            pd = ibv_alloc_pd(ctx);
            if (!pd) { close(); throw std::runtime_error("ibv_alloc_pd failed"); }
        }
        cq = ibv_create_cq(ctx, int(kRdmaCqDepth), nullptr, nullptr, 0);
        if (!cq) { close(); throw std::runtime_error("ibv_create_cq failed"); }

        ibv_qp_init_attr init_attr{};
        init_attr.send_cq = cq;
        init_attr.recv_cq = cq;
        init_attr.qp_type = IBV_QPT_RC;
        init_attr.sq_sig_all = 0; // Selective signaling for pipelined WQE chains!
        init_attr.cap.max_send_wr = kRdmaSqDepth;
        init_attr.cap.max_recv_wr = 1;
        init_attr.cap.max_send_sge = max_sge;
        init_attr.cap.max_recv_sge = 1;
        init_attr.cap.max_inline_data = 64; // Inline 4B doorbells directly into WQE when supported!
        qp = ibv_create_qp(pd, &init_attr);
        if (!qp) {
            // Fallback without inline data if provider rejects 64B inline
            init_attr.cap.max_inline_data = 0;
            qp = ibv_create_qp(pd, &init_attr);
        }
        if (!qp) { close(); throw std::runtime_error("ibv_create_qp failed"); }

        // RESET -> INIT
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = opt.port;
        attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            close();
            throw std::runtime_error("ibv_modify_qp(INIT) failed");
        }

        // INIT -> RTR
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = bytes_to_ibv_mtu(negotiated_mtu);
        attr.dest_qp_num = ep.qpn;
        attr.rq_psn = 0;
        attr.max_dest_rd_atomic = rd_atomic;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = opt.port;
        attr.ah_attr.grh.sgid_index = uint8_t(opt.gid_index);
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = opt.traffic_class;
        std::memcpy(attr.ah_attr.grh.dgid.raw, ep.gid, 16);
        if (ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            close();
            throw std::runtime_error("ibv_modify_qp(RTR) failed");
        }

        // RTR -> RTS
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS;
        attr.sq_psn = 0;
        attr.timeout = 14;
        attr.retry_cnt = 3;
        attr.rnr_retry = 3;
        attr.max_rd_atomic = rd_atomic;
        if (ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            close();
            throw std::runtime_error("ibv_modify_qp(RTS) failed");
        }

        // Build local_peer descriptor for target_ctl connect
        ibv_gid local_gid{};
        if (ibv_query_gid(ctx, opt.port, opt.gid_index, &local_gid) != 0) {
            close();
            throw std::runtime_error("ibv_query_gid failed");
        }
        local_peer = {};
        local_peer.abi = MFLASHKV_ABI;
        local_peer.qid = ep.qid;
        local_peer.qpn = qp->qp_num;
        local_peer.path_mtu = negotiated_mtu;
        std::memcpy(local_peer.gid, local_gid.raw, 16);

        // Allocate NUMA-local pinned control + staging buffers
        void* cm = numa_alloc_onnode(sizeof(RdmaCtrlBuffer), opt.numa_node);
        if (!cm) { close(); throw std::runtime_error("numa_alloc_onnode RdmaCtrlBuffer failed"); }
        std::memset(cm, 0, sizeof(RdmaCtrlBuffer));
        ctrl = static_cast<RdmaCtrlBuffer*>(cm);
        ctrl_mr = ibv_reg_mr(pd, ctrl, sizeof(RdmaCtrlBuffer), IBV_ACCESS_LOCAL_WRITE);
        if (!ctrl_mr) { close(); throw std::runtime_error("ibv_reg_mr(ctrl) failed"); }

        data_bytes = size_t(depth) * mflashkv::kBlockBytes;
        void* dm = numa_alloc_onnode(data_bytes, opt.numa_node);
        if (!dm) { close(); throw std::runtime_error("numa_alloc_onnode host_data failed"); }
        std::memset(dm, 0, data_bytes);
        host_data = static_cast<uint8_t*>(dm);
        data_mr = ibv_reg_mr(pd, host_data, data_bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!data_mr) { close(); throw std::runtime_error("ibv_reg_mr(host_data) failed"); }

        check_cuda(cudaHostRegister(host_data, data_bytes, cudaHostRegisterMapped),
                   "RemoteRdmaLink cudaHostRegister(host_data)");
        host_data_registered_cuda = true;
        void* dptr = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dptr, host_data, 0),
                   "RemoteRdmaLink cudaHostGetDevicePointer(host_data)");
        dev_data = static_cast<uint8_t*>(dptr);
    }

    // Convenience helper matching target_ctl prepare/connect workflow:
    // loads `endpoint_path`, opens RC QP, and writes `peer_out_path` for target_ctl connect.
    void open_from_files(const std::string& endpoint_path, const std::string& peer_out_path,
                         const RemoteRdmaOptions& options,
                         ibv_context* shared_ctx = nullptr, ibv_pd* shared_pd = nullptr) {
        mflashkv_endpoint ep = load_endpoint_file(endpoint_path);
        open(ep, options, shared_ctx, shared_pd);
        if (!peer_out_path.empty()) {
            save_endpoint_file(peer_out_path, local_peer);
        }
    }

    // Register a GPU HBM KV cache buffer for true zero-copy GPUDirect RDMA (DirectHbm mode).
    // Automatically tries ibv_reg_mr (nvidia-peermem) first, then Linux DMA-BUF (ibv_reg_dmabuf_mr).
    // Returns true on success (filling reg.lkey), or false if GPUDirect RDMA is unavailable on this host
    // (caller can seamlessly fall back to Host-Staged + AsyncTma mode!).
    bool try_register_hbm(void* d_hbm, size_t bytes, HbmRdmaRegistration& reg) const {
        reg.unregister();
        if (!pd || !d_hbm || bytes < mflashkv::kBlockBytes) return false;

        CUdeviceptr base = 0;
        size_t alloc_bytes = 0;
        if (cuMemGetAddressRange(&base, &alloc_bytes, CUdeviceptr(d_hbm)) == CUDA_SUCCESS) {
            unsigned sync_memops = 1;
            (void)cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, base);
        }

        // Path 1: Standard GPUDirect RDMA via nvidia-peermem
        ibv_mr* mr = ibv_reg_mr(pd, d_hbm, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (mr) {
            reg.mr = mr;
            reg.addr = d_hbm;
            reg.bytes = bytes;
            reg.lkey = mr->lkey;
            reg.via_dmabuf = false;
            return true;
        }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
        // Path 2: Upstream Linux kernel DMA-BUF GPUDirect RDMA (no nvidia-peermem needed!)
        int dmabuf_fd = -1;
        CUresult cres = cuMemGetHandleForAddressRange(
            &dmabuf_fd, CUdeviceptr(d_hbm), bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
        if (cres == CUDA_SUCCESS && dmabuf_fd >= 0) {
            mr = ibv_reg_dmabuf_mr(pd, 0, bytes, reinterpret_cast<uint64_t>(d_hbm),
                                   dmabuf_fd, IBV_ACCESS_LOCAL_WRITE);
            if (mr) {
                reg.mr = mr;
                reg.dmabuf_fd = dmabuf_fd;
                reg.addr = d_hbm;
                reg.bytes = bytes;
                reg.lkey = mr->lkey;
                reg.via_dmabuf = true;
                return true;
            }
            ::close(dmabuf_fd);
        }
#endif
        return false;
    }

    void close() {
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        if (data_mr) { ibv_dereg_mr(data_mr); data_mr = nullptr; }
        if (host_data_registered_cuda && host_data) {
            cudaSetDevice(opt.gpu);
            cudaHostUnregister(host_data);
            host_data_registered_cuda = false;
        }
        if (host_data) {
            numa_free(host_data, data_bytes);
            host_data = nullptr;
            dev_data = nullptr;
            data_bytes = 0;
        }
        if (ctrl_mr) { ibv_dereg_mr(ctrl_mr); ctrl_mr = nullptr; }
        if (ctrl) {
            numa_free(ctrl, sizeof(RdmaCtrlBuffer));
            ctrl = nullptr;
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (pd) { if (owns_pd) ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { if (owns_ctx) ibv_close_device(ctx); ctx = nullptr; }
        owns_pd = true;
        owns_ctx = true;
    }

    ~RemoteRdmaLink() { close(); }
};

} // namespace seasonzeng::cpu_driver

#endif // MFLASHKV_ENABLE_RDMA
