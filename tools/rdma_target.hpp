#pragma once
// Real Physical NVMe-Backed User-Space RoCEv2 RDMA Target (MFlashKV ABI 6, 5-MR Wire Protocol).
//
// Connects each RDMA QP directly to a real physical NVMe hardware queue pair (via qid_daemon or
// direct /dev/mflashkv_target claim) and serves 100% real physical SSD reads & writes over
// libibverbs RoCEv2 with ZERO simulation, ZERO synthetic payloads, and ZERO artificial delays.
//
// Data path:
//   Client (MFlashKV DOCA GPUNetIO or TandemKV CPU libibverbs)
//     --[RDMA WRITE SQEs + sqdb over RoCEv2]--> RealNvmeRdmaTarget
//     --[User-Space NVMe SQE + BAR0 sqdb]-----> Physical Solidigm 6.4 TB PCIe Gen4 NVMe SSD
//     --[Hardware NVMe DMA -> host_data/CQ]---> RealNvmeRdmaTarget (zero-copy MR when supported)
//     --[RDMA READ CQ + data over RoCEv2]-----> Client GPU HBM (100% bit-exact real SSD bytes)

#include "qid_protocol.hpp"
#include "../src/cpu_spdk/vfio_nvme_driver.hpp"
#include "mflashkv/nvme.hpp"
#include "mflashkv/target_uapi.h"
#include <infiniband/verbs.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef MFLASHKV_DEPTH
#ifdef MFLASHKV_IO_DEPTH
#define MFLASHKV_DEPTH MFLASHKV_IO_DEPTH
#else
#define MFLASHKV_DEPTH 2048
#endif
#endif

namespace seasonzeng {

inline uint64_t rdma_target_mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

inline ibv_mtu rdma_target_bytes_to_mtu(uint32_t bytes) {
    switch (bytes) {
        case 256:  return IBV_MTU_256;
        case 512:  return IBV_MTU_512;
        case 1024: return IBV_MTU_1024;
        case 2048: return IBV_MTU_2048;
        case 4096: return IBV_MTU_4096;
        default:   return IBV_MTU_1024;
    }
}

// Host-only user-space physical NVMe hardware queue pair (no CUDA dependency).
struct HostNvmeQueue {
    int sock_fd = -1;
    int target_fd = -1;
    bool direct_mode = false;
    bool vfio_mode = false;
    vfio_nvme::VfioNvmeController* vfio_ctrl = nullptr;
    vfio_nvme::VfioNvmeQueuePair vfio_qp{};
    uint32_t daemon_slot = 0;
    uint32_t ssd_index = 0;
    uint32_t qid = 0;

    struct Mapping {
        void* host = nullptr;
        size_t bytes = 0;
    };
    std::vector<Mapping> mappings;

    mflashkv::nvme::Command* host_sq = nullptr;
    mflashkv::nvme::Completion* host_cq = nullptr;
    uint8_t* host_data = nullptr;
    volatile uint32_t* host_sqdb = nullptr;
    volatile uint32_t* host_cqdb = nullptr;

    uint32_t depth = 0;
    uint32_t nsid = 1;
    uint32_t lba_bytes = 4096;
    uint64_t ns_blocks = 0;
    uint64_t total_4k_blocks = 0;
    uint64_t data_dma[MFLASHKV_DEPTH]{};
    QidNvmeCursor cursor{};

    static bool send_all(int fd, const void* buf, size_t len) {
        const auto* p = static_cast<const uint8_t*>(buf);
        while (len > 0) {
            ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            p += n;
            len -= size_t(n);
        }
        return true;
    }

    static bool recv_exact(int fd, void* buf, size_t len) {
        auto* p = static_cast<uint8_t*>(buf);
        while (len > 0) {
            ssize_t n = ::recv(fd, p, len, 0);
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            p += n;
            len -= size_t(n);
        }
        return true;
    }

    static bool recv_with_fd(int sock, void* buf, size_t len, int* out_fd) {
        *out_fd = -1;
        auto* p = static_cast<uint8_t*>(buf);
        struct iovec iov{};
        iov.iov_base = p;
        iov.iov_len = 1;
        alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))]{};
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        for (;;) {
            ssize_t n = ::recvmsg(sock, &msg, 0);
            if (n == 1) break;
            if (n == 0) return false;
            if (errno == EINTR) continue;
            return false;
        }
        for (struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
            if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                std::memcpy(out_fd, CMSG_DATA(cmsg), sizeof(int));
            }
        }
        return recv_exact(sock, p + 1, len - 1);
    }

    void* map_host_region(off_t offset, size_t bytes) {
        void* h = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, target_fd, offset);
        if (h == MAP_FAILED) {
            throw std::runtime_error(std::string("HostNvmeQueue mmap failed: ") + std::strerror(errno));
        }
        mappings.push_back({h, bytes});
        return h;
    }

    void checkpoint_cursor() {
        if (direct_mode || sock_fd < 0) return;
        QidDaemonReq req{};
        req.op = kQidOpCheckpoint;
        req.slot = daemon_slot;
        req.cursor = cursor;
        QidDaemonResp resp{};
        if (send_all(sock_fd, &req, sizeof(req))) {
            recv_exact(sock_fd, &resp, sizeof(resp));
        }
    }

    void setup_endpoint(const mflashkv_local_claim& claim) {
        const auto& e = claim.target.endpoint;
        depth = e.depth;
        nsid = e.nsid;
        lba_bytes = e.lba_bytes;
        ns_blocks = e.ns_blocks;
        total_4k_blocks = e.ns_blocks / (4096ULL / e.lba_bytes);
        std::memcpy(data_dma, e.data_dma, sizeof(uint64_t) * depth);

        auto* h_db = static_cast<uint8_t*>(map_host_region(MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes));
        host_sqdb = reinterpret_cast<volatile uint32_t*>(h_db + e.sqdb.addr);
        host_cqdb = reinterpret_cast<volatile uint32_t*>(h_db + e.cqdb.addr);

        const uint32_t sq_bytes = depth * sizeof(mflashkv::nvme::Command);
        const uint32_t cq_bytes = depth * sizeof(mflashkv::nvme::Completion);
        const uint32_t pool_bytes = depth * 4096u;

        auto* h_q = static_cast<uint8_t*>(map_host_region(MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes));
        host_sq = reinterpret_cast<mflashkv::nvme::Command*>(h_q);
        host_cq = reinterpret_cast<mflashkv::nvme::Completion*>(h_q + sq_bytes);

        // Auto-reconcile software cursor against live hardware NVMe CQ ring phase bits
        {
            const uint16_t p0 = uint16_t(host_cq[0].status & 1u);
            uint32_t hw_head = 0;
            for (uint32_t i = 1; i < depth; ++i) {
                if (uint16_t(host_cq[i].status & 1u) != p0) {
                    hw_head = i;
                    break;
                }
            }
            uint8_t hw_phase = 1;
            uint16_t hw_sq_tail = 0;
            if (hw_head > 0) {
                hw_phase = uint8_t(p0);
                hw_sq_tail = host_cq[hw_head - 1].sq_head;
            } else if (p0 == 0 && host_cq[0].sq_id == 0 && host_cq[depth - 1].sq_id == 0) {
                hw_phase = 1;
                hw_sq_tail = 0;
            } else {
                hw_phase = uint8_t(p0 ^ 1u);
                hw_sq_tail = host_cq[depth - 1].sq_head;
            }
            if (cursor.cq_head != hw_head || cursor.cq_phase != hw_phase || cursor.sq_tail != hw_sq_tail) {
                cursor.sq_tail = hw_sq_tail;
                cursor.cq_head = uint16_t(hw_head);
                cursor.cq_phase = hw_phase;
                *host_cqdb = hw_head;
                checkpoint_cursor();
            }
        }

        host_data = static_cast<uint8_t*>(map_host_region(MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes));
    }

    void open_direct(uint32_t ssd_idx, uint32_t hw_qid) {
        direct_mode = true;
        ssd_index = ssd_idx;
        qid = hw_qid;
        cursor = {};
        target_fd = ::open("/dev/mflashkv_target", O_RDWR);
        if (target_fd < 0)
            throw std::runtime_error(std::string("open /dev/mflashkv_target failed: ") + std::strerror(errno));
        mflashkv_local_claim claim{};
        claim.target.index = ssd_idx;
        claim.target.qid = hw_qid;
        if (::ioctl(target_fd, MFLASHKV_LOCAL_QUERY, &claim) != 0) {
            int e = errno; ::close(target_fd); target_fd = -1;
            throw std::runtime_error(std::string("MFLASHKV_LOCAL_QUERY failed: ") + std::strerror(e));
        }
        if (claim.target.state != MFLASHKV_NVME_READY) {
            ::close(target_fd); target_fd = -1;
            throw std::runtime_error("NVMe QID is not NVME_READY");
        }
        if (::ioctl(target_fd, MFLASHKV_LOCAL_CLAIM, &claim) != 0) {
            int e = errno; ::close(target_fd); target_fd = -1;
            throw std::runtime_error(std::string("MFLASHKV_LOCAL_CLAIM failed: ") + std::strerror(e));
        }
        setup_endpoint(claim);
    }

    void open(const char* sock_path, uint32_t slot) {
        if (std::strncmp(sock_path, "direct:", 7) == 0) {
            std::string spec(sock_path + 7);
            std::stringstream ss(spec);
            std::string token;
            uint32_t cur = 0;
            while (std::getline(ss, token, ',')) {
                if (cur == slot) {
                    unsigned idx = 0, q = 0;
                    if (std::sscanf(token.c_str(), "%u:%u", &idx, &q) != 2)
                        throw std::runtime_error("Invalid direct QID token: " + token);
                    open_direct(idx, q);
                    return;
                }
                ++cur;
            }
            throw std::runtime_error("Direct QID spec has fewer slots than requested slot");
        }

        direct_mode = false;
        daemon_slot = slot;
        sock_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (sock_fd < 0) throw std::runtime_error("HostNvmeQueue socket failed");
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
        if (::connect(sock_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            int e = errno; ::close(sock_fd); sock_fd = -1;
            throw std::runtime_error(std::string("HostNvmeQueue connect qid_daemon failed: ") + std::strerror(e));
        }

        QidDaemonReq req{};
        req.op = kQidOpAcquire;
        req.slot = slot;
        if (!send_all(sock_fd, &req, sizeof(req)))
            throw std::runtime_error("HostNvmeQueue send ACQUIRE failed");

        QidDaemonResp resp{};
        int rfd = -1;
        if (!recv_with_fd(sock_fd, &resp, sizeof(resp), &rfd))
            throw std::runtime_error("HostNvmeQueue recv ACQUIRE failed");
        if (resp.status != 0 || rfd < 0)
            throw std::runtime_error("HostNvmeQueue ACQUIRE slot " + std::to_string(slot) + " failed");

        target_fd = rfd;
        ssd_index = resp.ssd_index;
        qid = resp.qid;
        cursor = resp.cursor;
        setup_endpoint(resp.claim);
    }

    // Synchronous direct hardware read of real physical SSD blocks (used for ground-truth bit-exact verification).
    // Must only be called when the target poller thread is NOT running on this queue.
    void read_blocks_direct(const uint64_t* block_ids, uint32_t count, uint8_t* out_pages) {
        const uint32_t lbas_per_block = 4096u / lba_bytes;
        uint32_t off = 0;
        while (off < count) {
            const uint32_t n = std::min<uint32_t>(count - off, depth - 1);
            const uint16_t base_cid = cursor.next_cid;
            uint32_t sq_tail = cursor.sq_tail;
            for (uint32_t i = 0; i < n; ++i) {
                mflashkv::nvme::Command cmd{};
                mflashkv::nvme::fill_rw(cmd, mflashkv::nvme::kRead,
                                        mflashkv::nvme::advance_cid(base_cid, i),
                                        nsid, data_dma[i], block_ids[off + i], lbas_per_block);
                host_sq[sq_tail] = cmd;
                if (++sq_tail == depth) sq_tail = 0;
            }
            _mm_sfence();
            *host_sqdb = sq_tail;
            cursor.sq_tail = sq_tail;
            cursor.next_cid = mflashkv::nvme::advance_cid(base_cid, n);

            uint32_t done = 0;
            uint32_t cq_head = cursor.cq_head;
            uint32_t cq_phase = cursor.cq_phase;
            while (done < n) {
                const uint16_t st = __atomic_load_n(&host_cq[cq_head].status, __ATOMIC_ACQUIRE);
                if ((st & 1u) != (cq_phase & 1u)) { _mm_pause(); continue; }
                const uint16_t cid = host_cq[cq_head].cid;
                const uint32_t slot = mflashkv::nvme::cid_slot(cid, base_cid);
                if (slot >= n || (st >> 1) != 0)
                    throw std::runtime_error("HostNvmeQueue::read_blocks_direct NVMe error");
                std::memcpy(out_pages + size_t(off + slot) * 4096ULL,
                            host_data + size_t(slot) * 4096ULL, 4096ULL);
                if (++cq_head == depth) { cq_head = 0; cq_phase ^= 1u; }
                ++done;
            }
            *host_cqdb = cq_head;
            cursor.cq_head = cq_head;
            cursor.cq_phase = cq_phase;
            off += n;
        }
    }

    // Pure user-space Linux vfio-pci backend (zero mflashkv_target.ko, zero SPDK)
    void open_vfio(vfio_nvme::VfioNvmeController& ctrl, uint16_t hw_qid,
                   uint32_t req_depth = MFLASHKV_DEPTH, int pref_numa = -1) {
        close();
        vfio_mode = true;
        direct_mode = true;
        vfio_ctrl = &ctrl;
        vfio_qp = ctrl.create_io_qpair(hw_qid, req_depth, pref_numa);

        ssd_index = 0;
        qid = vfio_qp.qid;
        depth = vfio_qp.depth;
        nsid = vfio_qp.nsid;
        lba_bytes = vfio_qp.lba_bytes;
        ns_blocks = vfio_qp.ns_blocks;
        total_4k_blocks = vfio_qp.total_4k_blocks;
        host_sq = vfio_qp.host_sq;
        host_cq = vfio_qp.host_cq;
        host_data = vfio_qp.host_data;
        host_sqdb = vfio_qp.host_sqdb;
        host_cqdb = vfio_qp.host_cqdb;
        std::memcpy(data_dma, vfio_qp.data_dma, sizeof(uint64_t) * depth);
        cursor = {};
        cursor.cq_phase = 1;
    }

    void close() {
        if (vfio_mode) {
            if (vfio_ctrl && vfio_qp.qid != 0) {
                vfio_ctrl->delete_io_qpair(vfio_qp);
            }
            vfio_ctrl = nullptr;
            vfio_mode = false;
            direct_mode = false;
            host_sq = nullptr; host_cq = nullptr; host_data = nullptr;
            host_sqdb = nullptr; host_cqdb = nullptr;
            return;
        }
        if (target_fd < 0 && sock_fd < 0) return;
        while (!mappings.empty()) {
            auto m = mappings.back();
            mappings.pop_back();
            if (m.host) ::munmap(m.host, m.bytes);
        }
        host_sq = nullptr; host_cq = nullptr; host_data = nullptr;
        host_sqdb = nullptr; host_cqdb = nullptr;
        if (target_fd >= 0) { ::close(target_fd); target_fd = -1; }
        if (!direct_mode && sock_fd >= 0) {
            QidDaemonReq req{};
            req.op = kQidOpRelease;
            req.slot = daemon_slot;
            req.cursor = cursor;
            QidDaemonResp resp{};
            if (send_all(sock_fd, &req, sizeof(req))) {
                recv_exact(sock_fd, &resp, sizeof(resp));
            }
            ::close(sock_fd);
            sock_fd = -1;
        }
        direct_mode = false;
    }

    ~HostNvmeQueue() {
        try { close(); } catch (...) {}
    }
};

// Real physical NVMe SSD-backed RoCEv2 RDMA Target exporting the MFlashKV ABI 6 5-MR endpoint.
struct RealNvmeRdmaTarget {
    struct alignas(4096) ControlRegions {
        alignas(4096) mflashkv::nvme::Command sq[MFLASHKV_DEPTH];
        alignas(4096) mflashkv::nvme::Completion cq[MFLASHKV_DEPTH];
        alignas(4096) volatile uint32_t sqdb;
        alignas(4096) volatile uint32_t cqdb;
    };

    struct InflightMeta {
        uint16_t client_cid = 0;
        uint16_t slot = 0;
        uint8_t opcode = 0;
        uint8_t active = 0;
    };

    HostNvmeQueue nvme_q;
    uint32_t qid = 1;
    uint32_t depth = MFLASHKV_DEPTH;
    bool zero_copy_mr = false;

    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ControlRegions* ctrl = nullptr;
    uint8_t* data_buf = nullptr;     // Either nvme_q.host_data (zero-copy) or fallback aligned_alloc
    uint8_t* owned_data = nullptr;   // Non-null only when fallback copy buffer was allocated
    ibv_mr *mr_sq = nullptr, *mr_cq = nullptr, *mr_data = nullptr, *mr_sqdb = nullptr, *mr_cqdb = nullptr;

    mflashkv_endpoint ep{};
    uint8_t port = 1;
    int gid_index = 3;
    uint32_t mtu_bytes = 1024;

    std::atomic<bool> running{false};
    std::atomic<uint64_t> last_wave_ssd_ns{0};
    std::atomic<uint64_t> total_ssd_ios{0};
    std::thread poller;

    void prepare(const std::string& hca_name, uint8_t p, int gid_idx,
                 const char* sock_path, uint32_t qid_slot) {
        nvme_q.open(sock_path, qid_slot);
        prepare_rdma_common(hca_name, p, gid_idx);
    }

    // Zero-SPDK, zero-custom-kernel-module remote target over Linux vfio-pci
    void prepare_vfio(const std::string& hca_name, uint8_t p, int gid_idx,
                      vfio_nvme::VfioNvmeController& vfio_ctrl, uint16_t hw_qid,
                      uint32_t req_depth = MFLASHKV_DEPTH, int pref_numa = -1) {
        nvme_q.open_vfio(vfio_ctrl, hw_qid, req_depth, pref_numa);
        prepare_rdma_common(hca_name, p, gid_idx);
    }

    void prepare_rdma_common(const std::string& hca_name, uint8_t p, int gid_idx) {
        port = p;
        gid_index = gid_idx;
        qid = nvme_q.qid;
        depth = nvme_q.depth;

        int n = 0;
        ibv_device** devs = ibv_get_device_list(&n);
        if (!devs || n <= 0) throw std::runtime_error("RealNvmeRdmaTarget: no RDMA devices");
        for (int i = 0; i < n; ++i) {
            if (hca_name == ibv_get_device_name(devs[i])) {
                ctx = ibv_open_device(devs[i]);
                break;
            }
        }
        ibv_free_device_list(devs);
        if (!ctx) throw std::runtime_error("RealNvmeRdmaTarget: failed to open HCA " + hca_name);

        ibv_port_attr pa{};
        ibv_gid gid{};
        if (ibv_query_port(ctx, port, &pa) != 0 || ibv_query_gid(ctx, port, gid_index, &gid) != 0)
            throw std::runtime_error("RealNvmeRdmaTarget: query port/gid failed");
        mtu_bytes = 128u << uint32_t(pa.active_mtu);

        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 32, nullptr, nullptr, 0);
        ibv_qp_init_attr init{};
        init.send_cq = init.recv_cq = cq;
        init.qp_type = IBV_QPT_RC;
        init.cap = {16, 1, 1, 1, 0};
        qp = ibv_create_qp(pd, &init);
        if (!pd || !cq || !qp) throw std::runtime_error("RealNvmeRdmaTarget: PD/CQ/QP creation failed");

        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = port;
        a.pkey_index = 0;
        a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        if (ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            throw std::runtime_error("RealNvmeRdmaTarget: QP INIT failed");

        ctrl = static_cast<ControlRegions*>(std::aligned_alloc(4096, sizeof(ControlRegions)));
        if (!ctrl) throw std::runtime_error("RealNvmeRdmaTarget: aligned_alloc ctrl failed");
        std::memset(ctrl, 0, sizeof(ControlRegions));

        constexpr int kRW = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        constexpr int kRO = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ;
        constexpr int kWO = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;

        const size_t pool_bytes = size_t(depth) * 4096ULL;
        mr_sq   = ibv_reg_mr(pd, ctrl->sq, size_t(depth) * 64, kRW);
        mr_cq   = ibv_reg_mr(pd, ctrl->cq, size_t(depth) * 16, kRO);
        mr_sqdb = ibv_reg_mr(pd, const_cast<uint32_t*>(&ctrl->sqdb), 4, kWO);
        mr_cqdb = ibv_reg_mr(pd, const_cast<uint32_t*>(&ctrl->cqdb), 4, kWO);

        // Zero-copy fast path: register the physical NVMe SSD's own DMA staging pages directly as RDMA MR!
        mr_data = ibv_reg_mr(pd, nvme_q.host_data, pool_bytes, kRW);
        if (mr_data) {
            zero_copy_mr = true;
            data_buf = nvme_q.host_data;
        } else {
            zero_copy_mr = false;
            owned_data = static_cast<uint8_t*>(std::aligned_alloc(4096, pool_bytes));
            if (!owned_data) throw std::runtime_error("RealNvmeRdmaTarget: aligned_alloc data failed");
            std::memset(owned_data, 0, pool_bytes);
            mr_data = ibv_reg_mr(pd, owned_data, pool_bytes, kRW);
            data_buf = owned_data;
        }
        if (!mr_sq || !mr_cq || !mr_data || !mr_sqdb || !mr_cqdb)
            throw std::runtime_error("RealNvmeRdmaTarget: ibv_reg_mr failed");

        ep = {};
        ep.abi = MFLASHKV_ABI;
        ep.qpn = qp->qp_num;
        std::memcpy(ep.gid, gid.raw, 16);
        ep.sq   = {uintptr_t(ctrl->sq), mr_sq->rkey, depth * 64u};
        ep.cq   = {uintptr_t(ctrl->cq), mr_cq->rkey, depth * 16u};
        ep.data = {uintptr_t(data_buf), mr_data->rkey, uint32_t(pool_bytes)};
        ep.sqdb = {uintptr_t(&ctrl->sqdb), mr_sqdb->rkey, 4u};
        ep.cqdb = {uintptr_t(&ctrl->cqdb), mr_cqdb->rkey, 4u};
        for (uint32_t i = 0; i < depth; ++i)
            ep.data_dma[i] = uintptr_t(data_buf) + uint64_t(i) * 4096ULL;
        ep.ns_blocks = nvme_q.ns_blocks;
        ep.lba_bytes = nvme_q.lba_bytes;
        ep.db_stride = 4;
        ep.qid = qid;
        ep.depth = depth;
        ep.buffer_slots = depth;
        ep.nsid = nvme_q.nsid;
        ep.buffer_kind = MFLASHKV_BUFFER_DRAM;
        ep.path_mtu = mtu_bytes;
    }

    void connect_and_start(const mflashkv_endpoint& peer, int target_cpu_core) {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = rdma_target_bytes_to_mtu(std::min(mtu_bytes, peer.path_mtu));
        a.dest_qp_num = peer.qpn;
        a.rq_psn = 0;
        a.max_dest_rd_atomic = 16;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = port;
        a.ah_attr.grh.sgid_index = uint8_t(gid_index);
        a.ah_attr.grh.hop_limit = 64;
        std::memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16);
        if (ibv_modify_qp(qp, &a,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            throw std::runtime_error("RealNvmeRdmaTarget: RTR failed");

        std::memset(&a, 0, sizeof(a));
        a.qp_state = IBV_QPS_RTS;
        a.sq_psn = 0;
        a.timeout = 14;
        a.retry_cnt = 3;
        a.rnr_retry = 3;
        a.max_rd_atomic = 16;
        if (ibv_modify_qp(qp, &a,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0)
            throw std::runtime_error("RealNvmeRdmaTarget: RTS failed");

        running.store(true, std::memory_order_release);
        poller = std::thread([this, target_cpu_core]() {
            if (target_cpu_core >= 0) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(target_cpu_core, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }

            std::vector<InflightMeta> inflight(65536);
            const uintptr_t data_base = uintptr_t(data_buf);
            const uint32_t d = depth;
            const bool zc = zero_copy_mr;

            uint32_t client_sq_head = 0;
            uint32_t client_cq_tail = 0;
            uint32_t client_cq_phase = 1;

            uint32_t hw_sq_tail = nvme_q.cursor.sq_tail;
            uint32_t hw_cq_head = nvme_q.cursor.cq_head;
            uint32_t hw_cq_phase = nvme_q.cursor.cq_phase;
            uint16_t hw_next_cid = nvme_q.cursor.next_cid;
            uint32_t hw_inflight = 0;

            uint64_t wave_t0 = 0;
            bool wave_active = false;

            auto drain_hw_cq = [&]() -> uint32_t {
                uint32_t reaped = 0;
                uint32_t since_db = 0;
                while (hw_inflight > 0) {
                    const uint16_t st = __atomic_load_n(&nvme_q.host_cq[hw_cq_head].status, __ATOMIC_ACQUIRE);
                    if ((st & 1u) != (hw_cq_phase & 1u)) break;

                    const mflashkv::nvme::Completion hcqe = nvme_q.host_cq[hw_cq_head];
                    const uint16_t hcid = hcqe.cid;
                    const InflightMeta meta = inflight[hcid];
                    inflight[hcid].active = 0;

                    if (++hw_cq_head == d) { hw_cq_head = 0; hw_cq_phase ^= 1u; }
                    --hw_inflight;
                    ++reaped;
                    ++since_db;

                    const uint16_t sc = uint16_t(st >> 1);
                    if (meta.active) {
                        if (!zc && meta.opcode == mflashkv::nvme::kRead && sc == 0) {
                            std::memcpy(data_buf + size_t(meta.slot) * 4096ULL,
                                        nvme_q.host_data + size_t(meta.slot) * 4096ULL, 4096ULL);
                        }
                        auto& ccqe = ctrl->cq[client_cq_tail];
                        ccqe.result = hcqe.result;
                        ccqe.reserved = 0;
                        ccqe.sq_head = uint16_t(client_sq_head);
                        ccqe.sq_id = uint16_t(qid);
                        ccqe.cid = meta.client_cid;
                        __atomic_store_n(&ccqe.status,
                                         uint16_t((sc << 1) | (client_cq_phase & 1u)),
                                         __ATOMIC_RELEASE);
                        if (++client_cq_tail == d) { client_cq_tail = 0; client_cq_phase ^= 1u; }
                    }
                    if (since_db >= 32) {
                        *nvme_q.host_cqdb = hw_cq_head;
                        since_db = 0;
                    }
                }
                if (since_db > 0) {
                    *nvme_q.host_cqdb = hw_cq_head;
                }
                return reaped;
            };

            while (running.load(std::memory_order_relaxed) || hw_inflight > 0) {
                bool did_work = false;

                const uint32_t sq_tail = __atomic_load_n(&ctrl->sqdb, __ATOMIC_ACQUIRE);
                if (sq_tail != client_sq_head && running.load(std::memory_order_relaxed)) {
                    if (!wave_active) {
                        wave_t0 = rdma_target_mono_ns();
                        wave_active = true;
                    }
                    uint32_t sub_batch = 0;
                    while (client_sq_head != sq_tail && hw_inflight < d - 1) {
                        const mflashkv::nvme::Command cmd = ctrl->sq[client_sq_head];
                        if (++client_sq_head == d) client_sq_head = 0;

                        const bool valid_ptr = (cmd.prp1 >= data_base) && (((cmd.prp1 - data_base) & 4095ULL) == 0ULL);
                        const uint32_t slot = valid_ptr ? uint32_t((cmd.prp1 - data_base) / 4096ULL) : d;
                        if (slot >= d || (cmd.opcode != mflashkv::nvme::kRead && cmd.opcode != mflashkv::nvme::kWrite)) {
                            auto& ccqe = ctrl->cq[client_cq_tail];
                            ccqe.result = 0;
                            ccqe.reserved = 0;
                            ccqe.sq_head = uint16_t(client_sq_head);
                            ccqe.sq_id = uint16_t(qid);
                            ccqe.cid = cmd.cid;
                            __atomic_store_n(&ccqe.status,
                                             uint16_t((1u << 1) | (client_cq_phase & 1u)),
                                             __ATOMIC_RELEASE);
                            if (++client_cq_tail == d) { client_cq_tail = 0; client_cq_phase ^= 1u; }
                            continue;
                        }

                        if (!zc && cmd.opcode == mflashkv::nvme::kWrite) {
                            std::memcpy(nvme_q.host_data + size_t(slot) * 4096ULL,
                                        data_buf + size_t(slot) * 4096ULL, 4096ULL);
                        }

                        const uint16_t hcid = hw_next_cid;
                        hw_next_cid = mflashkv::nvme::advance_cid(hw_next_cid, 1);

                        inflight[hcid] = {cmd.cid, uint16_t(slot), cmd.opcode, 1u};

                        mflashkv::nvme::Command hw_cmd = cmd;
                        hw_cmd.cid = hcid;
                        hw_cmd.nsid = nvme_q.nsid;
                        hw_cmd.prp1 = nvme_q.data_dma[slot];
                        hw_cmd.prp2 = 0;

                        nvme_q.host_sq[hw_sq_tail] = hw_cmd;
                        if (++hw_sq_tail == d) hw_sq_tail = 0;
                        ++hw_inflight;
                        ++sub_batch;

                        // Early doorbell so physical SSD starts NAND reads while remaining SQEs are queued
                        if (sub_batch >= 64) {
                            _mm_sfence();
                            *nvme_q.host_sqdb = hw_sq_tail;
                            sub_batch = 0;
                            drain_hw_cq();
                        }
                    }
                    if (sub_batch > 0) {
                        _mm_sfence();
                        *nvme_q.host_sqdb = hw_sq_tail;
                    }
                    did_work = true;
                }

                const uint32_t reaped = drain_hw_cq();
                if (reaped > 0) {
                    total_ssd_ios.fetch_add(reaped, std::memory_order_relaxed);
                    did_work = true;
                }
                if (wave_active && hw_inflight == 0 &&
                    __atomic_load_n(&ctrl->sqdb, __ATOMIC_ACQUIRE) == client_sq_head) {
                    last_wave_ssd_ns.store(rdma_target_mono_ns() - wave_t0, std::memory_order_release);
                    wave_active = false;
                }
                if (!did_work) _mm_pause();
            }

            nvme_q.cursor.sq_tail = hw_sq_tail;
            nvme_q.cursor.cq_head = hw_cq_head;
            nvme_q.cursor.cq_phase = hw_cq_phase;
            nvme_q.cursor.next_cid = hw_next_cid;
        });
    }

    void stop() {
        running.store(false, std::memory_order_release);
        if (poller.joinable()) poller.join();
        if (qp) { ibv_destroy_qp(qp); qp = nullptr; }
        for (ibv_mr** mp : {&mr_sq, &mr_cq, &mr_data, &mr_sqdb, &mr_cqdb}) {
            if (*mp) { ibv_dereg_mr(*mp); *mp = nullptr; }
        }
        if (cq) { ibv_destroy_cq(cq); cq = nullptr; }
        if (pd) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (ctx) { ibv_close_device(ctx); ctx = nullptr; }
        if (owned_data) { std::free(owned_data); owned_data = nullptr; }
        data_buf = nullptr;
        if (ctrl) { std::free(ctrl); ctrl = nullptr; }
        nvme_q.close();
    }

    ~RealNvmeRdmaTarget() { stop(); }
};

} // namespace seasonzeng
