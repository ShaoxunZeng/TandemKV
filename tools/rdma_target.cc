// Standalone User-Space Real Physical NVMe-Backed RoCEv2 RDMA Target (MFlashKV ABI 6).
//
// Exports the 5-MR wire protocol (ep.sq, ep.cq, ep.data, ep.sqdb, ep.cqdb) backed directly by
// real physical NVMe hardware queues via either:
//   (a) Pure user-space Linux vfio-pci (--vfio <0000:bb:dd.f> --qid <1..N>, zero SPDK, zero kernel module)
//   (b) Pre-mapped qid_daemon / /dev/mflashkv_target queues (--sock <path> --slot <0..N>)
//
// Usage:
//   ./build/bin/rdma_target --vfio 0000:a8:00.0 --qid 1 --dir /tmp/rdma_ep --hca mlx5_bond_2 --gid-index 3 [--core 60]
//   ./build/bin/rdma_target --dir /tmp/rdma_ep --hca mlx5_bond_2 --gid-index 3 --sock /tmp/mflashkv_qid.sock --slot 0 [--core 60]

#include "rdma_target.hpp"
#include <csignal>
#include <fstream>
#include <memory>

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true, std::memory_order_release); }
} // namespace

int main(int argc, char** argv) {
    std::string dir = "/tmp/mflashkv_rdma_target";
    std::string hca_name = "mlx5_bond_2";
    std::string sock_path = "/tmp/mflashkv_qid.sock";
    std::string vfio_bdf;
    uint8_t port = 1;
    int gid_index = 3;
    uint32_t slot = 0;
    uint16_t vfio_qid = 1;
    uint32_t vfio_depth = MFLASHKV_DEPTH;
    int core = -1;
    int file_index = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--dir") dir = next();
        else if (a == "--hca") hca_name = next();
        else if (a == "--port") port = uint8_t(std::stoi(next()));
        else if (a == "--gid-index") gid_index = std::stoi(next());
        else if (a == "--sock") sock_path = next();
        else if (a == "--slot") slot = uint32_t(std::stoul(next()));
        else if (a == "--vfio") vfio_bdf = next();
        else if (a == "--qid") vfio_qid = uint16_t(std::stoul(next()));
        else if (a == "--depth") vfio_depth = uint32_t(std::stoul(next()));
        else if (a == "--core") core = std::stoi(next());
        else if (a == "--index") file_index = std::stoi(next());
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    try {
        std::unique_ptr<seasonzeng::vfio_nvme::VfioNvmeController> vfio_ctrl;
        seasonzeng::RealNvmeRdmaTarget target;
        if (!vfio_bdf.empty()) {
            vfio_ctrl = std::make_unique<seasonzeng::vfio_nvme::VfioNvmeController>();
            vfio_ctrl->open(vfio_bdf, std::max<uint32_t>(vfio_qid, 4u));
            target.prepare_vfio(hca_name, port, gid_index, *vfio_ctrl, vfio_qid, vfio_depth);
        } else {
            target.prepare(hca_name, port, gid_index, sock_path.c_str(), slot);
        }

        const int idx = (file_index >= 0) ? file_index : int(slot);
        const std::string ep_path = dir + "/endpoint_" + std::to_string(idx) + ".bin";
        const std::string peer_path = dir + "/peer_" + std::to_string(idx) + ".bin";
        {
            std::ofstream ofs(ep_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Cannot write " + ep_path);
            ofs.write(reinterpret_cast<const char*>(&target.ep), sizeof(target.ep));
        }

        std::fprintf(stderr,
                     "[rdma_target] Ready (%s): HCA=%s SSD=%u QID=%u QPN=%u MTU=%u zero_copy=%d -> %s (waiting for %s)\n",
                     vfio_bdf.empty() ? "mflashkv_target" : ("vfio-pci:" + vfio_bdf).c_str(),
                     hca_name.c_str(), target.nvme_q.ssd_index, target.qid, target.ep.qpn,
                     target.mtu_bytes, int(target.zero_copy_mr), ep_path.c_str(), peer_path.c_str());

        mflashkv_endpoint peer{};
        while (!g_stop.load(std::memory_order_acquire)) {
            std::ifstream ifs(peer_path, std::ios::binary);
            if (ifs) {
                ifs.read(reinterpret_cast<char*>(&peer), sizeof(peer));
                if (ifs.gcount() == sizeof(peer) && peer.abi == MFLASHKV_ABI && peer.qpn != 0) break;
            }
            usleep(1000);
        }
        if (g_stop.load(std::memory_order_acquire)) return 0;

        target.connect_and_start(peer, core);
        std::fprintf(stderr, "[rdma_target] CONNECTED peer QPN=%u (serving real NVMe SSD %u QID %u over RoCEv2)\n",
                     peer.qpn, target.nvme_q.ssd_index, target.qid);

        while (!g_stop.load(std::memory_order_acquire)) {
            usleep(10000);
        }
        target.stop();
        std::fprintf(stderr, "[rdma_target] Stopped cleanly (served %llu physical SSD I/Os).\n",
                     (unsigned long long)target.total_ssd_ios.load());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
