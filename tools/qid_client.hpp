#pragma once
#include "qid_protocol.hpp"
#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

#ifndef MFLASHKV_DEPTH
#ifdef MFLASHKV_IO_DEPTH
#define MFLASHKV_DEPTH MFLASHKV_IO_DEPTH
#else
#define MFLASHKV_DEPTH 2048
#endif
#endif

namespace mflashkv::cuda::detail {
cudaError_t configure_finish_kernels();
}

namespace seasonzeng {

inline void check_cuda(cudaError_t e, const char* msg = "CUDA") {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

struct SharedNvmeLink {
    int sock_fd = -1;
    int target_fd = -1;
    bool direct_mode = false;
    int gpu = 0;
    uint32_t daemon_slot = 0;
    uint32_t ssd_index = 0;
    uint32_t qid = 0;

    struct Mapping {
        void* host = nullptr;
        size_t bytes = 0;
        bool registered = false;
    };
    std::vector<Mapping> mappings;

    // CPU-side direct pointers for user-space polled NVMe (SPDK PCIe qpair fast path)
    mflashkv::nvme::Command* host_sq = nullptr;
    mflashkv::nvme::Completion* host_cq = nullptr;
    uint8_t* host_data = nullptr;
    volatile uint32_t* host_sqdb = nullptr;
    volatile uint32_t* host_cqdb = nullptr;

    // GPU-side mapped pointers
    uint8_t* dev_data = nullptr;

    // Geometry & DMA addresses
    uint32_t depth = 0;
    uint32_t nsid = 1;
    uint32_t lba_bytes = 4096;
    uint64_t ns_blocks = 0;
    uint64_t total_4k_blocks = 0;
    uint64_t data_dma[MFLASHKV_DEPTH]{};

    // Shared NVMe queue cursor
    QidNvmeCursor cursor{};

    // DeviceLink compatible with unmodified mflashkv::cuda::submit_batches / finish_batches
    mflashkv::cuda::DeviceLink host_shadow{};
    mflashkv::cuda::DeviceLink* d_link = nullptr;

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

    void* map_region(off_t offset, size_t bytes, unsigned int reg_flags, void** out_dev) {
        void* h = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, target_fd, offset);
        if (h == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap failed: ") + std::strerror(errno));
        }
        mappings.push_back({h, bytes, false});
        check_cuda(cudaHostRegister(h, bytes, cudaHostRegisterMapped | reg_flags), "cudaHostRegister");
        mappings.back().registered = true;
        check_cuda(cudaHostGetDevicePointer(out_dev, h, 0), "cudaHostGetDevicePointer");
        return h;
    }

    void setup_endpoint(const mflashkv_local_claim& claim, uint64_t timeout_ns) {
        const auto& e = claim.target.endpoint;
        depth = e.depth;
        nsid = e.nsid;
        lba_bytes = e.lba_bytes;
        ns_blocks = e.ns_blocks;
        total_4k_blocks = e.ns_blocks / (mflashkv::kBlockBytes / e.lba_bytes);
        std::memcpy(data_dma, e.data_dma, sizeof(uint64_t) * depth);

        void* dev_db = nullptr;
        auto* h_db = static_cast<uint8_t*>(
            map_region(MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, cudaHostRegisterIoMemory, &dev_db));
        host_sqdb = reinterpret_cast<volatile uint32_t*>(h_db + e.sqdb.addr);
        host_cqdb = reinterpret_cast<volatile uint32_t*>(h_db + e.cqdb.addr);

        const uint32_t sq_bytes = depth * sizeof(mflashkv::nvme::Command);
        const uint32_t cq_bytes = depth * sizeof(mflashkv::nvme::Completion);
        const uint32_t pool_bytes = depth * mflashkv::kBlockBytes;

        void* dev_q = nullptr;
        auto* h_q = static_cast<uint8_t*>(
            map_region(MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes, 0, &dev_q));
        host_sq = reinterpret_cast<mflashkv::nvme::Command*>(h_q);
        host_cq = reinterpret_cast<mflashkv::nvme::Completion*>(h_q + sq_bytes);

        // Auto-reconcile software cursor against live NVMe CQ ring phase bits in case a prior client exited abnormally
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
                std::fprintf(stderr, "[qid_client] Auto-healed SSD %u QID %u cursor (%u,%u,p%u) -> (%u,%u,p%u)\n",
                             ssd_index, qid, cursor.sq_tail, cursor.cq_head, cursor.cq_phase,
                             hw_sq_tail, hw_head, hw_phase);
                cursor.sq_tail = hw_sq_tail;
                cursor.cq_head = uint16_t(hw_head);
                cursor.cq_phase = hw_phase;
                *host_cqdb = hw_head;
                checkpoint_cursor();
            }
        }

        void* dev_p = nullptr;
        auto* h_p = static_cast<uint8_t*>(
            map_region(MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes, 0, &dev_p));
        host_data = h_p;
        dev_data = static_cast<uint8_t*>(dev_p);

        host_shadow = {};
        host_shadow.transport = mflashkv::cuda::LinkTransport::Local;
        host_shadow.timeout_ns = timeout_ns;
        host_shadow.remote.nvme = {
            ssd_index, nsid, qid, lba_bytes, ns_blocks, depth, e.buffer_slots, 0, total_4k_blocks
        };
        host_shadow.remote.memory.buffer_kind = e.buffer_kind;
        for (uint32_t i = 0; i < depth; ++i) {
            host_shadow.remote.memory.data_dma[i] = data_dma[i];
        }
        host_shadow.remote.memory.sqdb = {
            reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(dev_db) + e.sqdb.addr), 0, sizeof(uint32_t)};
        host_shadow.remote.memory.cqdb = {
            reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(dev_db) + e.cqdb.addr), 0, sizeof(uint32_t)};
        host_shadow.remote.memory.sq = {reinterpret_cast<uintptr_t>(dev_q), 0, sq_bytes};
        host_shadow.remote.memory.cq = {
            reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(dev_q) + sq_bytes), 0, cq_bytes};
        host_shadow.remote.memory.data = {reinterpret_cast<uintptr_t>(dev_p), 0, pool_bytes};
        host_shadow.state.nvme = {cursor.sq_tail, cursor.cq_head, cursor.cq_phase, cursor.next_cid};

        check_cuda(cudaMalloc(&d_link, sizeof(host_shadow)), "cudaMalloc DeviceLink");
        check_cuda(cudaMemcpy(d_link, &host_shadow, sizeof(host_shadow), cudaMemcpyHostToDevice),
                   "cudaMemcpy DeviceLink");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    // Direct in-process claim on /dev/mflashkv_target (for standalone inference engine integration without qid_daemon)
    void open_direct(uint32_t ssd_idx, uint32_t hw_qid, int gpu_id, uint64_t timeout_ns = 5000000000ULL) {
        direct_mode = true;
        gpu = gpu_id;
        ssd_index = ssd_idx;
        qid = hw_qid;
        cursor = {};
        check_cuda(cudaSetDevice(gpu), "cudaSetDevice");
        check_cuda(mflashkv::cuda::detail::configure_finish_kernels(), "configure_finish_kernels");

        target_fd = ::open("/dev/mflashkv_target", O_RDWR);
        if (target_fd < 0) {
            throw std::runtime_error(std::string("open /dev/mflashkv_target failed: ") + std::strerror(errno));
        }
        mflashkv_local_claim claim{};
        claim.target.index = ssd_idx;
        claim.target.qid = hw_qid;
        if (::ioctl(target_fd, MFLASHKV_LOCAL_QUERY, &claim) != 0) {
            int e = errno;
            ::close(target_fd); target_fd = -1;
            throw std::runtime_error(std::string("MFLASHKV_LOCAL_QUERY failed: ") + std::strerror(e));
        }
        if (claim.target.state != MFLASHKV_NVME_READY) {
            ::close(target_fd); target_fd = -1;
            throw std::runtime_error("SSD " + std::to_string(ssd_idx) + " QID " + std::to_string(hw_qid) +
                                     " is not NVME_READY (state=" + std::to_string(claim.target.state) + ")");
        }
        if (::ioctl(target_fd, MFLASHKV_LOCAL_CLAIM, &claim) != 0) {
            int e = errno;
            ::close(target_fd); target_fd = -1;
            throw std::runtime_error(std::string("MFLASHKV_LOCAL_CLAIM failed: ") + std::strerror(e));
        }
        setup_endpoint(claim, timeout_ns);
    }

    // Supports both qid_daemon Unix socket ("/tmp/mflashkv_qid.sock") AND direct URI ("direct:0:9,1:9,0:10,1:10")
    void open(const char* sock_path, uint32_t slot, int gpu_id, uint64_t timeout_ns = 5000000000ULL) {
        if (std::strncmp(sock_path, "direct:", 7) == 0) {
            std::string spec(sock_path + 7);
            std::stringstream ss(spec);
            std::string token;
            uint32_t cur = 0;
            while (std::getline(ss, token, ',')) {
                if (cur == slot) {
                    unsigned idx = 0, q = 0;
                    if (std::sscanf(token.c_str(), "%u:%u", &idx, &q) != 2) {
                        throw std::runtime_error("Invalid direct QID token: " + token);
                    }
                    open_direct(idx, q, gpu_id, timeout_ns);
                    return;
                }
                ++cur;
            }
            throw std::runtime_error("Direct QID spec has fewer slots than requested slot " + std::to_string(slot));
        }

        direct_mode = false;
        gpu = gpu_id;
        daemon_slot = slot;
        check_cuda(cudaSetDevice(gpu), "cudaSetDevice");
        check_cuda(mflashkv::cuda::detail::configure_finish_kernels(), "configure_finish_kernels");

        sock_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (sock_fd < 0) throw std::runtime_error("socket failed");
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
        if (::connect(sock_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            int e = errno;
            ::close(sock_fd);
            sock_fd = -1;
            throw std::runtime_error(std::string("connect qid_daemon failed: ") + std::strerror(e));
        }

        QidDaemonReq req{};
        req.op = kQidOpAcquire;
        req.slot = slot;
        if (!send_all(sock_fd, &req, sizeof(req))) {
            throw std::runtime_error("send ACQUIRE failed");
        }

        QidDaemonResp resp{};
        int rfd = -1;
        if (!recv_with_fd(sock_fd, &resp, sizeof(resp), &rfd)) {
            throw std::runtime_error("recv ACQUIRE failed");
        }
        if (resp.status != 0 || rfd < 0) {
            throw std::runtime_error("ACQUIRE slot " + std::to_string(slot) +
                                     " failed with status " + std::to_string(resp.status));
        }

        target_fd = rfd;
        ssd_index = resp.ssd_index;
        qid = resp.qid;
        cursor = resp.cursor;
        setup_endpoint(resp.claim, timeout_ns);
    }

    void pull_cursor_from_gpu() {
        check_cuda(cudaDeviceSynchronize(), "pull_cursor sync");
        check_cuda(cudaMemcpy(&host_shadow, d_link, sizeof(host_shadow), cudaMemcpyDeviceToHost),
                   "pull_cursor memcpy");
        if (host_shadow.state.fault) {
            throw std::runtime_error("GPU DeviceLink entered FAULT state!");
        }
        cursor.sq_tail = host_shadow.state.nvme.sq_tail;
        cursor.cq_head = host_shadow.state.nvme.cq_head;
        cursor.cq_phase = host_shadow.state.nvme.cq_phase;
        cursor.next_cid = host_shadow.state.nvme.next_cid;
    }

    void push_cursor_to_gpu() {
        host_shadow.state.nvme = {cursor.sq_tail, cursor.cq_head, cursor.cq_phase, cursor.next_cid};
        check_cuda(cudaMemcpy(d_link, &host_shadow, sizeof(host_shadow), cudaMemcpyHostToDevice),
                   "push_cursor memcpy");
        check_cuda(cudaDeviceSynchronize(), "push_cursor sync");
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

    void close(bool gpu_was_last_owner) {
        if (target_fd < 0 && sock_fd < 0) return;
        cudaSetDevice(gpu);
        cudaDeviceSynchronize();
        if (gpu_was_last_owner && d_link) {
            if (cudaMemcpy(&host_shadow, d_link, sizeof(host_shadow), cudaMemcpyDeviceToHost) == cudaSuccess) {
                cursor.sq_tail = host_shadow.state.nvme.sq_tail;
                cursor.cq_head = host_shadow.state.nvme.cq_head;
                cursor.cq_phase = host_shadow.state.nvme.cq_phase;
                cursor.next_cid = host_shadow.state.nvme.next_cid;
            }
        }
        if (d_link) {
            cudaFree(d_link);
            d_link = nullptr;
        }
        while (!mappings.empty()) {
            auto m = mappings.back();
            mappings.pop_back();
            if (m.registered) cudaHostUnregister(m.host);
            if (m.host) ::munmap(m.host, m.bytes);
        }
        if (target_fd >= 0) {
            ::close(target_fd);
            target_fd = -1;
        }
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

    ~SharedNvmeLink() {
        try {
            if (target_fd >= 0 || sock_fd >= 0) close(true);
        } catch (...) {}
    }
};

} // namespace seasonzeng
