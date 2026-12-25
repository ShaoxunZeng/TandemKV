#pragma once
// Self-Contained Pure User-Space NVMe PCIe Driver over Linux VFIO (vfio-pci).
//
// ZERO SPDK dependency, ZERO mflashkv_target.ko dependency, ZERO external libraries
// (uses only standard Linux <linux/vfio.h>, <linux/pci_regs.h>, and POSIX syscalls).
//
// Features:
//   - Linux VFIO Type1v2 / Type1 IOMMU container, group, and PCI device setup
//   - Direct PCIe Config Space Bus-Master + Memory-Space enable and INTx disable
//   - BAR0 MMIO mapping and full NVMe 1.4 / 2.0 controller reset & enable (CAP/CC/CSTS/AQA/ASQ/ACQ)
//   - Synchronous polled Admin Command engine:
//       * Identify Controller (CNS=1)
//       * Identify Active Namespace List (CNS=2) & Identify Namespace (CNS=0) -> NSZE, LBA size
//       * Set Features: Number of Queues (FID=0x07)
//       * Create / Delete I/O Completion Queue (0x05 / 0x04) & I/O Submission Queue (0x01 / 0x00)
//   - Lock-free pure-polling hardware I/O Queue Pairs (64B SQE, 16B CQE, direct BAR0 MMIO doorbells)
//   - NUMA-aware hugepage/mlock DMA buffers mapped to contiguous VFIO IOVAs
//
// Safe deployment helper: scripts/bind_vfio_nvme.sh

#include "mflashkv/nvme.hpp"

#include <linux/pci_regs.h>
#include <linux/vfio.h>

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
#include <limits.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#ifndef MFLASHKV_DEPTH
#ifdef MFLASHKV_IO_DEPTH
#define MFLASHKV_DEPTH MFLASHKV_IO_DEPTH
#else
#define MFLASHKV_DEPTH 2048
#endif
#endif

namespace seasonzeng::vfio_nvme {

// ======================== NVMe 1.4 / 2.0 BAR0 REGISTER MAP ========================

inline constexpr uint32_t kRegCap   = 0x0000; // Controller Capabilities (64-bit)
inline constexpr uint32_t kRegVs    = 0x0008; // Version (32-bit)
inline constexpr uint32_t kRegIntms = 0x000C; // Interrupt Mask Set (32-bit)
inline constexpr uint32_t kRegIntmc = 0x0010; // Interrupt Mask Clear (32-bit)
inline constexpr uint32_t kRegCc    = 0x0014; // Controller Configuration (32-bit)
inline constexpr uint32_t kRegCsts  = 0x001C; // Controller Status (32-bit)
inline constexpr uint32_t kRegAqa   = 0x0024; // Admin Queue Attributes (32-bit)
inline constexpr uint32_t kRegAsq   = 0x0028; // Admin SQ Base Address (64-bit)
inline constexpr uint32_t kRegAcq   = 0x0030; // Admin CQ Base Address (64-bit)
inline constexpr uint32_t kRegDbs   = 0x1000; // Doorbell base offset

// Admin Opcodes
inline constexpr uint8_t kAdminDeleteIoSq   = 0x00;
inline constexpr uint8_t kAdminCreateIoSq   = 0x01;
inline constexpr uint8_t kAdminDeleteIoCq   = 0x04;
inline constexpr uint8_t kAdminCreateIoCq   = 0x05;
inline constexpr uint8_t kAdminIdentify     = 0x06;
inline constexpr uint8_t kAdminSetFeatures  = 0x09;

// Feature IDs
inline constexpr uint32_t kFeatNumQueues    = 0x07;

// CC bitfields
inline constexpr uint32_t kCcEnable         = 1u << 0;
inline constexpr uint32_t kCcCssNvm         = 0u << 4;
inline constexpr uint32_t kCcMps4K          = 0u << 7;  // 2^(12+0) = 4096 B
inline constexpr uint32_t kCcAmsRr          = 0u << 11;
inline constexpr uint32_t kCcShnNormal      = 1u << 14;
inline constexpr uint32_t kCcShnMask        = 3u << 14;
inline constexpr uint32_t kCcIoSqes64       = 6u << 16; // 2^6 = 64 B
inline constexpr uint32_t kCcIoCqes16       = 4u << 20; // 2^4 = 16 B

// CSTS bitfields
inline constexpr uint32_t kCstsRdy          = 1u << 0;
inline constexpr uint32_t kCstsCfs          = 1u << 1;
inline constexpr uint32_t kCstsShstMask     = 3u << 2;
inline constexpr uint32_t kCstsShstComplete = 2u << 2;

// Raw 64-byte NVMe Admin Command (identical 64B wire layout to mflashkv::nvme::Command)
struct alignas(16) AdminCommand {
    uint8_t  opcode = 0;
    uint8_t  flags  = 0;
    uint16_t cid    = 0;
    uint32_t nsid   = 0;
    uint64_t rsvd2  = 0;
    uint64_t mptr   = 0;
    uint64_t prp1   = 0;
    uint64_t prp2   = 0;
    uint32_t cdw10  = 0;
    uint32_t cdw11  = 0;
    uint32_t cdw12  = 0;
    uint32_t cdw13  = 0;
    uint32_t cdw14  = 0;
    uint32_t cdw15  = 0;
};
static_assert(sizeof(AdminCommand) == 64);
static_assert(offsetof(AdminCommand, prp1) == 24);
static_assert(offsetof(AdminCommand, cdw10) == 40);

inline uint64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

// Direct Linux mbind() syscall wrapper (avoids linking libnuma)
inline void try_mbind_node(void* ptr, size_t bytes, int numa_node) {
#if defined(__NR_mbind)
    if (numa_node < 0 || numa_node >= 64) return;
    unsigned long nodemask = 1UL << unsigned(numa_node);
    // MPOL_BIND = 2, MPOL_MF_MOVE = 2
    ::syscall(__NR_mbind, ptr, bytes, 2 /*MPOL_BIND*/, &nodemask, 64UL, 2 /*MPOL_MF_MOVE*/);
#else
    (void)ptr; (void)bytes; (void)numa_node;
#endif
}

// ======================== VFIO IOMMU DMA BUFFER ========================

struct VfioDmaBuffer {
    void*    vaddr = nullptr;
    uint64_t iova  = 0;
    size_t   bytes = 0;
    int      container_fd = -1;
    bool     hugepages = false;

    VfioDmaBuffer() = default;
    VfioDmaBuffer(const VfioDmaBuffer&) = delete;
    VfioDmaBuffer& operator=(const VfioDmaBuffer&) = delete;

    VfioDmaBuffer(VfioDmaBuffer&& o) noexcept
        : vaddr(o.vaddr), iova(o.iova), bytes(o.bytes),
          container_fd(o.container_fd), hugepages(o.hugepages) {
        o.vaddr = nullptr; o.iova = 0; o.bytes = 0; o.container_fd = -1; o.hugepages = false;
    }

    VfioDmaBuffer& operator=(VfioDmaBuffer&& o) noexcept {
        if (this != &o) {
            release();
            vaddr = o.vaddr; iova = o.iova; bytes = o.bytes;
            container_fd = o.container_fd; hugepages = o.hugepages;
            o.vaddr = nullptr; o.iova = 0; o.bytes = 0; o.container_fd = -1; o.hugepages = false;
        }
        return *this;
    }

    void allocate(int vfio_container_fd, uint64_t assign_iova, size_t req_bytes, int numa_node = -1) {
        release();
        container_fd = vfio_container_fd;
        iova = assign_iova;

        // Try 2 MiB hugepages first for minimum IOMMU IOTLB misses, fall back cleanly to 4 KiB pinned pages
        const size_t huge_sz = align_up(req_bytes, 2ULL * 1024ULL * 1024ULL);
        void* p = MAP_FAILED;
        if (req_bytes >= 128 * 1024) {
            p = ::mmap(nullptr, huge_sz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
            if (p != MAP_FAILED) {
                bytes = huge_sz;
                hugepages = true;
            }
        }
        if (p == MAP_FAILED) {
            bytes = align_up(req_bytes, 4096ULL);
            p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED | MAP_POPULATE, -1, 0);
            if (p == MAP_FAILED) {
                // Retry without MAP_LOCKED if RLIMIT_MEMLOCK is tight (VFIO_IOMMU_MAP_DMA pins pages itself)
                p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            }
            if (p == MAP_FAILED) {
                throw std::runtime_error(std::string("VfioDmaBuffer mmap failed: ") + std::strerror(errno));
            }
            hugepages = false;
        }
        vaddr = p;
        if (numa_node >= 0) {
            try_mbind_node(vaddr, bytes, numa_node);
        }
        std::memset(vaddr, 0, bytes);

        struct vfio_iommu_type1_dma_map dma_map{};
        dma_map.argsz = sizeof(dma_map);
        dma_map.flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE;
        dma_map.vaddr = reinterpret_cast<uint64_t>(vaddr);
        dma_map.iova  = iova;
        dma_map.size  = bytes;
        if (::ioctl(container_fd, VFIO_IOMMU_MAP_DMA, &dma_map) != 0) {
            int e = errno;
            ::munmap(vaddr, bytes);
            vaddr = nullptr; bytes = 0; container_fd = -1;
            throw std::runtime_error(std::string("VFIO_IOMMU_MAP_DMA failed: ") + std::strerror(e));
        }
    }

    void release() {
        if (vaddr && container_fd >= 0) {
            struct vfio_iommu_type1_dma_unmap dma_unmap{};
            dma_unmap.argsz = sizeof(dma_unmap);
            dma_unmap.iova  = iova;
            dma_unmap.size  = bytes;
            ::ioctl(container_fd, VFIO_IOMMU_UNMAP_DMA, &dma_unmap);
        }
        if (vaddr) {
            ::munmap(vaddr, bytes);
            vaddr = nullptr;
        }
        iova = 0;
        bytes = 0;
        container_fd = -1;
        hugepages = false;
    }

    ~VfioDmaBuffer() { release(); }
};

// ======================== PURE USER-SPACE NVMe I/O QUEUE PAIR ========================

struct VfioNvmeQueuePair {
    uint16_t qid = 0;
    uint32_t depth = 0;
    uint32_t nsid = 1;
    uint32_t lba_bytes = 4096;
    uint64_t ns_blocks = 0;
    uint64_t total_4k_blocks = 0;

    // DMA-mapped host buffers (100% user-space, zero custom kernel module)
    VfioDmaBuffer sq_buf;
    VfioDmaBuffer cq_buf;
    VfioDmaBuffer data_buf;

    // Direct pointers identical to SharedNvmeLink / HostNvmeQueue fast path
    mflashkv::nvme::Command*    host_sq   = nullptr;
    mflashkv::nvme::Completion* host_cq   = nullptr;
    uint8_t*                    host_data = nullptr;
    volatile uint32_t*          host_sqdb = nullptr;
    volatile uint32_t*          host_cqdb = nullptr;

    uint64_t data_dma[MFLASHKV_DEPTH]{};

    // Pure-polling queue cursor
    uint32_t sq_tail  = 0;
    uint32_t cq_head  = 0;
    uint32_t cq_phase = 1;
    uint16_t next_cid = 0;

    // Synchronous direct 4 KiB block read helper (zero CUDA / zero SPDK)
    void read_blocks_sync(const uint64_t* block_ids, uint32_t count, uint8_t* out_pages) {
        const uint32_t lbas_per_block = 4096u / lba_bytes;
        uint32_t off = 0;
        while (off < count) {
            const uint32_t n = std::min<uint32_t>(count - off, depth - 1);
            const uint16_t base_cid = next_cid;
            uint32_t tail = sq_tail;
            for (uint32_t i = 0; i < n; ++i) {
                mflashkv::nvme::Command cmd{};
                mflashkv::nvme::fill_rw(cmd, mflashkv::nvme::kRead,
                                        mflashkv::nvme::advance_cid(base_cid, i),
                                        nsid, data_dma[i], block_ids[off + i], lbas_per_block);
                host_sq[tail] = cmd;
                if (++tail == depth) tail = 0;
            }
            _mm_sfence();
            *host_sqdb = tail;
            sq_tail = tail;
            next_cid = mflashkv::nvme::advance_cid(base_cid, n);

            uint32_t done = 0;
            uint32_t head = cq_head;
            uint32_t phase = cq_phase;
            while (done < n) {
                const uint16_t st = __atomic_load_n(&host_cq[head].status, __ATOMIC_ACQUIRE);
                if ((st & 1u) != (phase & 1u)) { _mm_pause(); continue; }
                const uint16_t cid = host_cq[head].cid;
                const uint32_t slot = mflashkv::nvme::cid_slot(cid, base_cid);
                if (slot >= n || (st >> 1) != 0) {
                    throw std::runtime_error("VfioNvmeQueuePair::read_blocks_sync NVMe error status=" +
                                             std::to_string(st >> 1));
                }
                if (out_pages) {
                    std::memcpy(out_pages + size_t(off + slot) * 4096ULL,
                                host_data + size_t(slot) * 4096ULL, 4096ULL);
                }
                if (++head == depth) { head = 0; phase ^= 1u; }
                ++done;
            }
            asm volatile("" ::: "memory");
            *host_cqdb = head;
            cq_head = head;
            cq_phase = phase;
            off += n;
        }
    }
};

// ======================== PURE USER-SPACE VFIO NVMe CONTROLLER ========================

class VfioNvmeController {
public:
    std::string pci_bdf;
    int iommu_group = -1;
    int numa_node = -1;

    int container_fd = -1;
    int group_fd     = -1;
    int device_fd    = -1;

    uint8_t* bar0 = nullptr;
    size_t   bar0_size = 0;
    uint64_t config_offset = 0;

    // Parsed CAP / Identify Controller / Identify Namespace properties
    uint32_t max_queue_entries = 0;
    uint32_t doorbell_stride_bytes = 4;
    uint32_t timeout_ms = 5000;
    uint32_t version = 0;
    uint32_t max_io_queues = 0;
    uint32_t nsid = 1;
    uint32_t lba_bytes = 4096;
    uint64_t ns_blocks = 0;
    uint64_t total_4k_blocks = 0;
    std::string model;
    std::string serial;

    VfioNvmeController() = default;
    VfioNvmeController(const VfioNvmeController&) = delete;
    VfioNvmeController& operator=(const VfioNvmeController&) = delete;

    ~VfioNvmeController() {
        try { close(); } catch (...) {}
    }

    static uint32_t parse_iommu_group(const std::string& bdf) {
        std::string link_path = "/sys/bus/pci/devices/" + bdf + "/iommu_group";
        char buf[PATH_MAX]{};
        ssize_t n = ::readlink(link_path.c_str(), buf, sizeof(buf) - 1);
        if (n <= 0) {
            throw std::runtime_error("Cannot resolve IOMMU group for PCI device " + bdf +
                                     " (ensure IOMMU is enabled and device is bound to vfio-pci)");
        }
        buf[n] = '\0';
        std::string target(buf);
        auto slash = target.rfind('/');
        if (slash == std::string::npos) {
            throw std::runtime_error("Malformed iommu_group symlink: " + target);
        }
        return uint32_t(std::stoul(target.substr(slash + 1)));
    }

    static int read_pci_numa_node(const std::string& bdf) {
        std::string path = "/sys/bus/pci/devices/" + bdf + "/numa_node";
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return -1;
        char buf[32]{};
        ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
        ::close(fd);
        if (n <= 0) return -1;
        return std::atoi(buf);
    }

    inline uint32_t read32(uint32_t off) const {
        return *reinterpret_cast<const volatile uint32_t*>(bar0 + off);
    }

    inline uint64_t read64(uint32_t off) const {
        // Two 32-bit reads guarantees compatibility across all PCIe root complexes
        uint32_t lo = read32(off);
        uint32_t hi = read32(off + 4);
        return (uint64_t(hi) << 32) | uint64_t(lo);
    }

    inline void write32(uint32_t off, uint32_t v) {
        *reinterpret_cast<volatile uint32_t*>(bar0 + off) = v;
    }

    inline void write64(uint32_t off, uint64_t v) {
        write32(off, uint32_t(v & 0xFFFFFFFFu));
        write32(off + 4, uint32_t(v >> 32));
    }

    inline volatile uint32_t* sq_doorbell_ptr(uint16_t qid) const {
        return reinterpret_cast<volatile uint32_t*>(
            bar0 + kRegDbs + size_t(2u * qid) * doorbell_stride_bytes);
    }

    inline volatile uint32_t* cq_doorbell_ptr(uint16_t qid) const {
        return reinterpret_cast<volatile uint32_t*>(
            bar0 + kRegDbs + size_t(2u * qid + 1u) * doorbell_stride_bytes);
    }

    uint64_t alloc_iova(size_t bytes) {
        const size_t aligned = align_up(bytes, 2ULL * 1024ULL * 1024ULL);
        uint64_t base = next_iova_;
        next_iova_ += aligned;
        return base;
    }

    void open(const std::string& bdf, uint32_t request_io_queues = 16) {
        close();
        pci_bdf = bdf;
        iommu_group = int(parse_iommu_group(bdf));
        numa_node = read_pci_numa_node(bdf);

        container_fd = ::open("/dev/vfio/vfio", O_RDWR);
        if (container_fd < 0) {
            throw std::runtime_error(std::string("open(/dev/vfio/vfio) failed: ") + std::strerror(errno) +
                                     " (is vfio-pci loaded and /dev/vfio exposed?)");
        }
        if (::ioctl(container_fd, VFIO_GET_API_VERSION) != VFIO_API_VERSION) {
            throw std::runtime_error("Incompatible VFIO_API_VERSION");
        }
        int iommu_type = -1;
        if (::ioctl(container_fd, VFIO_CHECK_EXTENSION, VFIO_TYPE1v2_IOMMU) > 0) {
            iommu_type = VFIO_TYPE1v2_IOMMU;
        } else if (::ioctl(container_fd, VFIO_CHECK_EXTENSION, VFIO_TYPE1_IOMMU) > 0) {
            iommu_type = VFIO_TYPE1_IOMMU;
        } else {
            throw std::runtime_error("VFIO Type1 IOMMU extension not supported");
        }

        std::string grp_path = "/dev/vfio/" + std::to_string(iommu_group);
        group_fd = ::open(grp_path.c_str(), O_RDWR);
        if (group_fd < 0) {
            throw std::runtime_error("open(" + grp_path + ") failed: " + std::strerror(errno));
        }

        struct vfio_group_status grp_status{};
        grp_status.argsz = sizeof(grp_status);
        if (::ioctl(group_fd, VFIO_GROUP_GET_STATUS, &grp_status) != 0) {
            throw std::runtime_error(std::string("VFIO_GROUP_GET_STATUS failed: ") + std::strerror(errno));
        }
        if (!(grp_status.flags & VFIO_GROUP_FLAGS_VIABLE)) {
            throw std::runtime_error("VFIO group " + std::to_string(iommu_group) +
                                     " is not viable (all devices in the IOMMU group must be bound to vfio-pci)");
        }
        if (::ioctl(group_fd, VFIO_GROUP_SET_CONTAINER, &container_fd) != 0) {
            throw std::runtime_error(std::string("VFIO_GROUP_SET_CONTAINER failed: ") + std::strerror(errno));
        }
        if (::ioctl(container_fd, VFIO_SET_IOMMU, iommu_type) != 0) {
            throw std::runtime_error(std::string("VFIO_SET_IOMMU failed: ") + std::strerror(errno));
        }

        device_fd = ::ioctl(group_fd, VFIO_GROUP_GET_DEVICE_FD, pci_bdf.c_str());
        if (device_fd < 0) {
            throw std::runtime_error("VFIO_GROUP_GET_DEVICE_FD(" + pci_bdf + ") failed: " + std::strerror(errno));
        }

        struct vfio_device_info dev_info{};
        dev_info.argsz = sizeof(dev_info);
        if (::ioctl(device_fd, VFIO_DEVICE_GET_INFO, &dev_info) != 0) {
            throw std::runtime_error(std::string("VFIO_DEVICE_GET_INFO failed: ") + std::strerror(errno));
        }
        if (dev_info.flags & VFIO_DEVICE_FLAGS_RESET) {
            ::ioctl(device_fd, VFIO_DEVICE_RESET);
        }

        // Enable PCIe Memory Space + Bus Master + INTx Disable via VFIO PCI config space
        struct vfio_region_info cfg_info{};
        cfg_info.argsz = sizeof(cfg_info);
        cfg_info.index = VFIO_PCI_CONFIG_REGION_INDEX;
        if (::ioctl(device_fd, VFIO_DEVICE_GET_REGION_INFO, &cfg_info) != 0) {
            throw std::runtime_error(std::string("VFIO config region query failed: ") + std::strerror(errno));
        }
        config_offset = cfg_info.offset;

        uint16_t pci_cmd = 0;
        if (::pread(device_fd, &pci_cmd, sizeof(pci_cmd), off_t(config_offset + PCI_COMMAND)) != sizeof(pci_cmd)) {
            throw std::runtime_error("pread PCI_COMMAND failed");
        }
        pci_cmd |= uint16_t(PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER | PCI_COMMAND_INTX_DISABLE);
        if (::pwrite(device_fd, &pci_cmd, sizeof(pci_cmd), off_t(config_offset + PCI_COMMAND)) != sizeof(pci_cmd)) {
            throw std::runtime_error("pwrite PCI_COMMAND failed");
        }

        // Map PCIe BAR0 MMIO register space
        struct vfio_region_info bar0_info{};
        bar0_info.argsz = sizeof(bar0_info);
        bar0_info.index = VFIO_PCI_BAR0_REGION_INDEX;
        if (::ioctl(device_fd, VFIO_DEVICE_GET_REGION_INFO, &bar0_info) != 0) {
            throw std::runtime_error(std::string("VFIO BAR0 region query failed: ") + std::strerror(errno));
        }
        if (!(bar0_info.flags & VFIO_REGION_INFO_FLAG_MMAP) || bar0_info.size < 0x2000) {
            throw std::runtime_error("NVMe BAR0 is not mmap-able or too small");
        }
        bar0_size = size_t(bar0_info.size);
        void* b = ::mmap(nullptr, bar0_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                         device_fd, off_t(bar0_info.offset));
        if (b == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap BAR0 failed: ") + std::strerror(errno));
        }
        bar0 = static_cast<uint8_t*>(b);

        init_nvme_controller(request_io_queues);
    }

    // Create an independent pure-polling hardware I/O Queue Pair (qid in [1 .. max_io_queues])
    VfioNvmeQueuePair create_io_qpair(uint16_t qid, uint32_t req_depth = MFLASHKV_DEPTH, int pref_numa = -1) {
        if (!bar0) throw std::runtime_error("VfioNvmeController not open");
        if (qid == 0 || (max_io_queues > 0 && qid > max_io_queues)) {
            throw std::runtime_error("Invalid NVMe IO QID " + std::to_string(qid) +
                                     " (max=" + std::to_string(max_io_queues) + ")");
        }
        const uint32_t depth = std::min<uint32_t>(std::min<uint32_t>(req_depth, MFLASHKV_DEPTH), max_queue_entries);
        if (depth < 2) throw std::runtime_error("NVMe queue depth too small");

        const int node = (pref_numa >= 0) ? pref_numa : numa_node;
        VfioNvmeQueuePair qp;
        qp.qid = qid;
        qp.depth = depth;
        qp.nsid = nsid;
        qp.lba_bytes = lba_bytes;
        qp.ns_blocks = ns_blocks;
        qp.total_4k_blocks = total_4k_blocks;

        const size_t sq_bytes   = size_t(depth) * sizeof(mflashkv::nvme::Command);
        const size_t cq_bytes   = size_t(depth) * sizeof(mflashkv::nvme::Completion);
        const size_t data_bytes = size_t(depth) * 4096ULL;

        qp.cq_buf.allocate(container_fd, alloc_iova(cq_bytes), cq_bytes, node);
        qp.sq_buf.allocate(container_fd, alloc_iova(sq_bytes), sq_bytes, node);
        qp.data_buf.allocate(container_fd, alloc_iova(data_bytes), data_bytes, node);

        qp.host_cq   = static_cast<mflashkv::nvme::Completion*>(qp.cq_buf.vaddr);
        qp.host_sq   = static_cast<mflashkv::nvme::Command*>(qp.sq_buf.vaddr);
        qp.host_data = static_cast<uint8_t*>(qp.data_buf.vaddr);
        qp.host_sqdb = sq_doorbell_ptr(qid);
        qp.host_cqdb = cq_doorbell_ptr(qid);
        for (uint32_t i = 0; i < depth; ++i) {
            qp.data_dma[i] = qp.data_buf.iova + uint64_t(i) * 4096ULL;
        }

        // 1. Admin Create I/O Completion Queue (PC=1 physically contiguous, IEN=0 pure polling)
        {
            AdminCommand cmd{};
            cmd.opcode = kAdminCreateIoCq;
            cmd.prp1   = qp.cq_buf.iova;
            cmd.cdw10  = ((depth - 1u) << 16) | uint32_t(qid);
            cmd.cdw11  = 0x1u; // Physically Contiguous, Interrupts Disabled
            submit_admin_cmd(cmd);
        }

        // 2. Admin Create I/O Submission Queue (PC=1, paired with CQ = qid)
        {
            AdminCommand cmd{};
            cmd.opcode = kAdminCreateIoSq;
            cmd.prp1   = qp.sq_buf.iova;
            cmd.cdw10  = ((depth - 1u) << 16) | uint32_t(qid);
            cmd.cdw11  = (uint32_t(qid) << 16) | 0x1u;
            submit_admin_cmd(cmd);
        }

        active_qids_.push_back(qid);
        return qp;
    }

    void delete_io_qpair(VfioNvmeQueuePair& qp) {
        if (bar0 && qp.qid != 0) {
            try {
                AdminCommand del_sq{};
                del_sq.opcode = kAdminDeleteIoSq;
                del_sq.cdw10  = qp.qid;
                submit_admin_cmd(del_sq);

                AdminCommand del_cq{};
                del_cq.opcode = kAdminDeleteIoCq;
                del_cq.cdw10  = qp.qid;
                submit_admin_cmd(del_cq);
            } catch (...) {}
            active_qids_.erase(std::remove(active_qids_.begin(), active_qids_.end(), qp.qid), active_qids_.end());
        }
        qp.sq_buf.release();
        qp.cq_buf.release();
        qp.data_buf.release();
        qp.host_sq = nullptr;
        qp.host_cq = nullptr;
        qp.host_data = nullptr;
        qp.host_sqdb = nullptr;
        qp.host_cqdb = nullptr;
        qp.qid = 0;
    }

    void close() {
        if (bar0) {
            // Delete any remaining I/O queues cleanly before controller shutdown
            auto qids_copy = active_qids_;
            for (uint16_t q : qids_copy) {
                try {
                    AdminCommand del_sq{}; del_sq.opcode = kAdminDeleteIoSq; del_sq.cdw10 = q;
                    submit_admin_cmd(del_sq);
                    AdminCommand del_cq{}; del_cq.opcode = kAdminDeleteIoCq; del_cq.cdw10 = q;
                    submit_admin_cmd(del_cq);
                } catch (...) {}
            }
            active_qids_.clear();

            // Normal NVMe Controller Shutdown (CC.SHN = 01b, wait for CSTS.SHST == 10b)
            uint32_t cc = read32(kRegCc);
            if (cc & kCcEnable) {
                write32(kRegCc, (cc & ~kCcShnMask) | kCcShnNormal);
                const uint64_t deadline = mono_ns() + uint64_t(timeout_ms) * 1000000ULL;
                while (((read32(kRegCsts) & kCstsShstMask) != kCstsShstComplete) && mono_ns() < deadline) {
                    usleep(1000);
                }
                write32(kRegCc, 0);
            }
            ::munmap(bar0, bar0_size);
            bar0 = nullptr;
            bar0_size = 0;
        }
        admin_sq_buf_.release();
        admin_cq_buf_.release();
        admin_scratch_buf_.release();
        admin_sq_ = nullptr;
        admin_cq_ = nullptr;
        admin_sqdb_ = nullptr;
        admin_cqdb_ = nullptr;

        if (device_fd >= 0)    { ::close(device_fd); device_fd = -1; }
        if (group_fd >= 0)     { ::close(group_fd); group_fd = -1; }
        if (container_fd >= 0) { ::close(container_fd); container_fd = -1; }
    }

private:
    static constexpr uint32_t kAdminDepth = 64;
    uint64_t next_iova_ = 0x10000000ULL; // Deterministic 256 MiB+ IOVA arena

    VfioDmaBuffer admin_sq_buf_;
    VfioDmaBuffer admin_cq_buf_;
    VfioDmaBuffer admin_scratch_buf_;

    AdminCommand*               admin_sq_   = nullptr;
    mflashkv::nvme::Completion* admin_cq_   = nullptr;
    volatile uint32_t*          admin_sqdb_ = nullptr;
    volatile uint32_t*          admin_cqdb_ = nullptr;

    uint32_t admin_sq_tail_  = 0;
    uint32_t admin_cq_head_  = 0;
    uint32_t admin_cq_phase_ = 1;
    uint16_t admin_next_cid_ = 1;
    std::vector<uint16_t> active_qids_;

    static std::string trim_ascii(const uint8_t* p, size_t len) {
        std::string s(reinterpret_cast<const char*>(p), len);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\0')) s.pop_back();
        return s;
    }

    void wait_csts_ready(bool expect_ready) {
        const uint64_t deadline = mono_ns() + uint64_t(timeout_ms) * 1000000ULL;
        for (;;) {
            const uint32_t csts = read32(kRegCsts);
            if (csts & kCstsCfs) {
                throw std::runtime_error("NVMe Controller Fatal Status (CSTS.CFS=1)");
            }
            const bool rdy = (csts & kCstsRdy) != 0;
            if (rdy == expect_ready) return;
            if (mono_ns() >= deadline) {
                throw std::runtime_error(std::string("Timeout waiting for NVMe CSTS.RDY=") +
                                         (expect_ready ? "1" : "0"));
            }
            usleep(1000);
        }
    }

    uint32_t submit_admin_cmd(AdminCommand cmd) {
        const uint16_t cid = admin_next_cid_++;
        if (admin_next_cid_ == 0xFFFFu) admin_next_cid_ = 1;
        cmd.cid = cid;

        admin_sq_[admin_sq_tail_] = cmd;
        if (++admin_sq_tail_ == kAdminDepth) admin_sq_tail_ = 0;
        _mm_sfence();
        *admin_sqdb_ = admin_sq_tail_;

        const uint64_t deadline = mono_ns() + uint64_t(timeout_ms) * 1000000ULL;
        for (;;) {
            const auto* cqe = &admin_cq_[admin_cq_head_];
            const uint16_t st = __atomic_load_n(&cqe->status, __ATOMIC_ACQUIRE);
            if ((st & 1u) == (admin_cq_phase_ & 1u)) {
                const uint32_t res = cqe->result;
                const uint16_t rc_cid = cqe->cid;
                if (++admin_cq_head_ == kAdminDepth) {
                    admin_cq_head_ = 0;
                    admin_cq_phase_ ^= 1u;
                }
                asm volatile("" ::: "memory");
                *admin_cqdb_ = admin_cq_head_;
                if (rc_cid != cid) {
                    throw std::runtime_error("Admin CQE CID mismatch");
                }
                const uint16_t sc = st >> 1;
                if (sc != 0) {
                    throw std::runtime_error("NVMe Admin cmd opcode=" + std::to_string(cmd.opcode) +
                                             " failed with status=0x" + std::to_string(sc));
                }
                return res;
            }
            if (mono_ns() >= deadline) {
                throw std::runtime_error("NVMe Admin cmd timeout (opcode=" + std::to_string(cmd.opcode) + ")");
            }
            _mm_pause();
        }
    }

    void init_nvme_controller(uint32_t request_io_queues) {
        const uint64_t cap = read64(kRegCap);
        version = read32(kRegVs);
        max_queue_entries = uint32_t(cap & 0xFFFFu) + 1u;
        const uint32_t dstrd = uint32_t((cap >> 32) & 0xFu);
        doorbell_stride_bytes = 4u << dstrd;
        const uint32_t to_units = uint32_t((cap >> 24) & 0xFFu);
        timeout_ms = std::max<uint32_t>(5000u, to_units * 500u);

        // Mask all legacy interrupts (100% pure polling)
        write32(kRegIntms, 0xFFFFFFFFu);

        // Step 1: Disable controller and wait until CSTS.RDY == 0
        uint32_t cc = read32(kRegCc);
        if (cc & kCcEnable) {
            write32(kRegCc, cc & ~kCcEnable);
        }
        wait_csts_ready(false);

        // Step 2: Allocate Admin SQ/CQ and 4 KiB Identify scratch buffer
        admin_sq_buf_.allocate(container_fd, alloc_iova(4096), 4096, numa_node);
        admin_cq_buf_.allocate(container_fd, alloc_iova(4096), 4096, numa_node);
        admin_scratch_buf_.allocate(container_fd, alloc_iova(4096), 4096, numa_node);

        admin_sq_   = static_cast<AdminCommand*>(admin_sq_buf_.vaddr);
        admin_cq_   = static_cast<mflashkv::nvme::Completion*>(admin_cq_buf_.vaddr);
        admin_sqdb_ = sq_doorbell_ptr(0);
        admin_cqdb_ = cq_doorbell_ptr(0);
        admin_sq_tail_  = 0;
        admin_cq_head_  = 0;
        admin_cq_phase_ = 1;
        admin_next_cid_ = 1;

        // Step 3: Program AQA, ASQ, ACQ and enable controller (4 KiB pages, 64B SQE, 16B CQE)
        write32(kRegAqa, ((kAdminDepth - 1u) << 16) | (kAdminDepth - 1u));
        write64(kRegAsq, admin_sq_buf_.iova);
        write64(kRegAcq, admin_cq_buf_.iova);

        const uint32_t new_cc = kCcEnable | kCcCssNvm | kCcMps4K | kCcAmsRr | kCcIoSqes64 | kCcIoCqes16;
        write32(kRegCc, new_cc);
        wait_csts_ready(true);

        // Step 4: Identify Controller (CNS = 1)
        {
            std::memset(admin_scratch_buf_.vaddr, 0, 4096);
            AdminCommand id_ctrl{};
            id_ctrl.opcode = kAdminIdentify;
            id_ctrl.prp1   = admin_scratch_buf_.iova;
            id_ctrl.cdw10  = 1u; // CNS = 1 (Controller)
            submit_admin_cmd(id_ctrl);
            const auto* raw = static_cast<const uint8_t*>(admin_scratch_buf_.vaddr);
            serial = trim_ascii(raw + 4, 20);
            model  = trim_ascii(raw + 24, 40);
        }

        // Step 5: Discover first active NSID (CNS = 2) and Identify Namespace (CNS = 0)
        {
            std::memset(admin_scratch_buf_.vaddr, 0, 4096);
            AdminCommand id_list{};
            id_list.opcode = kAdminIdentify;
            id_list.nsid   = 0;
            id_list.prp1   = admin_scratch_buf_.iova;
            id_list.cdw10  = 2u; // CNS = 2 (Active Namespace ID List)
            try {
                submit_admin_cmd(id_list);
                const auto* ns_list = static_cast<const uint32_t*>(admin_scratch_buf_.vaddr);
                nsid = (ns_list[0] != 0) ? ns_list[0] : 1u;
            } catch (...) {
                nsid = 1u;
            }

            std::memset(admin_scratch_buf_.vaddr, 0, 4096);
            AdminCommand id_ns{};
            id_ns.opcode = kAdminIdentify;
            id_ns.nsid   = nsid;
            id_ns.prp1   = admin_scratch_buf_.iova;
            id_ns.cdw10  = 0u; // CNS = 0 (Namespace)
            submit_admin_cmd(id_ns);

            const auto* raw = static_cast<const uint8_t*>(admin_scratch_buf_.vaddr);
            std::memcpy(&ns_blocks, raw + 0, sizeof(uint64_t)); // NSZE at bytes 0..7
            const uint8_t flbas = raw[26] & 0x0Fu;              // FLBAS lower 4 bits
            uint32_t lbaf = 0;
            std::memcpy(&lbaf, raw + 128 + size_t(flbas) * 4u, sizeof(uint32_t));
            const uint32_t lbads = (lbaf >> 16) & 0xFFu;
            lba_bytes = (lbads >= 9 && lbads <= 12) ? (1u << lbads) : 4096u;
            total_4k_blocks = ns_blocks / (4096ULL / lba_bytes);
        }

        // Step 6: Set Features — Number of Queues (FID = 0x07)
        {
            const uint32_t req = std::max<uint32_t>(1u, std::min<uint32_t>(request_io_queues, 256u));
            AdminCommand sf{};
            sf.opcode = kAdminSetFeatures;
            sf.cdw10  = kFeatNumQueues;
            sf.cdw11  = ((req - 1u) << 16) | (req - 1u);
            const uint32_t dw0 = submit_admin_cmd(sf);
            const uint32_t alloc_sq = (dw0 & 0xFFFFu) + 1u;
            const uint32_t alloc_cq = ((dw0 >> 16) & 0xFFFFu) + 1u;
            max_io_queues = std::min(alloc_sq, alloc_cq);
        }
    }
};

} // namespace seasonzeng::vfio_nvme
