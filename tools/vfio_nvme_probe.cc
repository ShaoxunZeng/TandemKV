// Standalone Zero-SPDK, Zero-Kernel-Module VFIO-PCI NVMe Probe & 4 KiB Random Read Benchmark.
//
// Usage:
//   # 1. Bind a dedicated NVMe SSD to Linux vfio-pci (refuses mounted/OS drives):
//   sudo ./scripts/bind_vfio_nvme.sh bind 0000:a8:00.0
//
//   # 2. Identify controller, create hardware I/O queue pair, and verify 4 KiB random reads:
//   ./build/bin/vfio_nvme_probe --bdf 0000:a8:00.0 [--qid 1] [--depth 2048] [--batch 256] [--iters 200]
//
//   # 3. Run offline protocol/layout self-test without hardware:
//   ./build/bin/vfio_nvme_probe --selftest

#include "vfio_nvme_driver.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int run_selftest() {
    using namespace seasonzeng::vfio_nvme;
    static_assert(sizeof(AdminCommand) == 64, "NVMe AdminCommand must be 64B");
    static_assert(sizeof(mflashkv::nvme::Command) == 64, "NVMe Command must be 64B");
    static_assert(sizeof(mflashkv::nvme::Completion) == 16, "NVMe Completion must be 16B");
    if (align_up(4097, 4096) != 8192 || align_up(1, 2ULL * 1024 * 1024) != 2ULL * 1024 * 1024) {
        std::fprintf(stderr, "align_up selftest failed\n");
        return 1;
    }
    VfioNvmeController ctrl;
    ctrl.doorbell_stride_bytes = 4;
    // Verify NVMe Spec Doorbell offsets (QID 1 SQ = 0x1008, QID 1 CQ = 0x100C for DSTRD=0)
    ctrl.bar0 = reinterpret_cast<uint8_t*>(0x100000ULL);
    auto sq1_off = uintptr_t(ctrl.sq_doorbell_ptr(1)) - uintptr_t(ctrl.bar0);
    auto cq1_off = uintptr_t(ctrl.cq_doorbell_ptr(1)) - uintptr_t(ctrl.bar0);
    ctrl.bar0 = nullptr; // Do not unmap synthetic pointer
    if (sq1_off != 0x1008 || cq1_off != 0x100C) {
        std::fprintf(stderr, "doorbell offset selftest failed: sq=0x%lx cq=0x%lx\n",
                     (unsigned long)sq1_off, (unsigned long)cq1_off);
        return 1;
    }
    std::printf("[vfio_nvme_probe] selftest PASS (64B Admin/IO SQE, 16B CQE, BAR0 doorbell stride OK)\n");
    return 0;
}

int main(int argc, char** argv) {
    std::string bdf;
    uint16_t qid = 1;
    uint32_t depth = 2048;
    uint32_t batch = 256;
    uint32_t iters = 200;
    bool selftest = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--bdf") bdf = next();
        else if (a == "--qid") qid = uint16_t(std::stoul(next()));
        else if (a == "--depth") depth = uint32_t(std::stoul(next()));
        else if (a == "--batch") batch = uint32_t(std::stoul(next()));
        else if (a == "--iters") iters = uint32_t(std::stoul(next()));
        else if (a == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "Usage: %s --bdf <0000:bb:dd.f> [--qid 1] [--depth 2048] [--batch 256] [--iters 200] | --selftest\n", argv[0]);
            return 2;
        }
    }

    if (selftest) return run_selftest();
    if (bdf.empty()) {
        std::fprintf(stderr, "Error: --bdf <PCI_BDF> or --selftest required\n");
        return 2;
    }

    try {
        seasonzeng::vfio_nvme::VfioNvmeController ctrl;
        ctrl.open(bdf, std::max<uint32_t>(qid, 4u));
        std::printf("[vfio_nvme_probe] Opened %s (IOMMU group %d, NUMA %d)\n"
                    "  Model='%s' Serial='%s' NVMe v%u.%u\n"
                    "  NSID=%u LBA=%uB Blocks=%llu (%.2f GiB) MQES=%u MaxIOQ=%u DSTRD=%uB\n",
                    ctrl.pci_bdf.c_str(), ctrl.iommu_group, ctrl.numa_node,
                    ctrl.model.c_str(), ctrl.serial.c_str(),
                    (ctrl.version >> 16) & 0xFFFFu, (ctrl.version >> 8) & 0xFFu,
                    ctrl.nsid, ctrl.lba_bytes, (unsigned long long)ctrl.total_4k_blocks,
                    double(ctrl.total_4k_blocks) * 4096.0 / (1024.0 * 1024.0 * 1024.0),
                    ctrl.max_queue_entries, ctrl.max_io_queues, ctrl.doorbell_stride_bytes);

        auto qp = ctrl.create_io_qpair(qid, depth);
        std::printf("[vfio_nvme_probe] Created IO QPair QID=%u depth=%u hugepages=%d\n",
                    qp.qid, qp.depth, int(qp.data_buf.hugepages));

        const uint64_t span = std::min<uint64_t>(ctrl.total_4k_blocks, 16ULL * 1024 * 1024); // 64 GiB window
        std::mt19937_64 rng(0x5A17C0DEULL);
        std::vector<uint64_t> blks(batch);
        std::vector<double> lat_us;
        lat_us.reserve(iters);

        for (uint32_t it = 0; it < iters + 20; ++it) {
            for (uint32_t j = 0; j < batch; ++j) blks[j] = rng() % span;
            const uint64_t t0 = seasonzeng::vfio_nvme::mono_ns();
            qp.read_blocks_sync(blks.data(), batch, nullptr);
            const uint64_t t1 = seasonzeng::vfio_nvme::mono_ns();
            if (it >= 20) lat_us.push_back(double(t1 - t0) / 1000.0);
        }

        std::sort(lat_us.begin(), lat_us.end());
        const double p50 = lat_us[lat_us.size() / 2];
        const double p99 = lat_us[(lat_us.size() * 99) / 100];
        const double bw_gbps = (double(batch) * 4096.0) / (p50 * 1e-6) / 1e9;
        std::printf("[vfio_nvme_probe] 4 KiB Random Read (batch=%u, iters=%u): P50=%.2f us  P99=%.2f us  BW=%.3f GB/s\n",
                    batch, iters, p50, p99, bw_gbps);

        ctrl.delete_io_qpair(qp);
        ctrl.close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
