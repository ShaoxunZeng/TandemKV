// Read-only hardware queue inspector & automatic NVME_READY queue selector for /dev/mflashkv_target.
// Usage:
//   ./build/bin/query_queues                 # Print full status table for all SSDs & QIDs
//   ./build/bin/query_queues --auto-pick 4   # Print 4 striped NVME_READY INDEX:QID tokens (e.g. "0:9 1:9 0:10 1:10")

#include "mflashkv/local_uapi.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <utility>
#include <vector>

static const char* state_name(uint32_t s) {
    switch (s) {
        case MFLASHKV_NVME_READY:    return "NVME_READY";
        case MFLASHKV_PREPARED:      return "PREPARED";
        case MFLASHKV_CONNECTED:     return "CONNECTED";
        case MFLASHKV_FAULTED:       return "FAULTED";
        case MFLASHKV_LOCAL_RETIRED: return "RETIRED";
        default:                     return "UNKNOWN";
    }
}

int main(int argc, char** argv) {
    int auto_pick = 0;
    int max_ssds = 8;
    int max_qids = 32;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--auto-pick" && i + 1 < argc) {
            auto_pick = std::atoi(argv[++i]);
        } else if (a == "--max-ssds" && i + 1 < argc) {
            max_ssds = std::atoi(argv[++i]);
        }
    }

    int fd = ::open("/dev/mflashkv_target", O_RDWR);
    if (fd < 0) {
        std::perror("open /dev/mflashkv_target");
        return 1;
    }

    std::vector<std::vector<uint32_t>> ready_per_ssd(static_cast<size_t>(max_ssds));
    int active_ssds = 0;

    for (int ssd = 0; ssd < max_ssds; ++ssd) {
        bool ssd_exists = false;
        std::vector<std::pair<uint32_t, uint32_t>> states;
        uint32_t depth = 0, lba = 0;
        for (int qid = 1; qid <= max_qids; ++qid) {
            mflashkv_local_claim claim{};
            claim.target.index = uint32_t(ssd);
            claim.target.qid = uint32_t(qid);
            if (::ioctl(fd, MFLASHKV_LOCAL_QUERY, &claim) != 0) {
                break;
            }
            ssd_exists = true;
            depth = claim.target.endpoint.depth;
            lba = claim.target.endpoint.lba_bytes;
            states.push_back({uint32_t(qid), claim.target.state});
            if (claim.target.state == MFLASHKV_NVME_READY) {
                ready_per_ssd[size_t(ssd)].push_back(uint32_t(qid));
            }
        }
        if (ssd_exists) {
            ++active_ssds;
            if (auto_pick == 0) {
                std::printf("SSD %d (depth=%u, lba=%uB): ", ssd, depth, lba);
                for (const auto& kv : states) {
                    std::printf("Q%u=%s ", kv.first, state_name(kv.second));
                }
                std::printf("\n");
            }
        }
    }
    ::close(fd);

    if (auto_pick > 0) {
        std::vector<std::string> picked;
        std::vector<size_t> cursors(static_cast<size_t>(max_ssds), 0);
        // Round-robin stripe across active SSDs (0:qA 1:qA 0:qB 1:qB ...)
        while (int(picked.size()) < auto_pick) {
            bool progress = false;
            for (int ssd = 0; ssd < max_ssds && int(picked.size()) < auto_pick; ++ssd) {
                auto& r = ready_per_ssd[size_t(ssd)];
                if (cursors[size_t(ssd)] < r.size()) {
                    uint32_t q = r[cursors[size_t(ssd)]++];
                    picked.push_back(std::to_string(ssd) + ":" + std::to_string(q));
                    progress = true;
                }
            }
            if (!progress) break;
        }
        if (int(picked.size()) < auto_pick) {
            std::fprintf(stderr, "ERROR: Needed %d NVME_READY queues across %d SSDs, found only %zu\n",
                         auto_pick, active_ssds, picked.size());
            return 2;
        }
        for (size_t i = 0; i < picked.size(); ++i) {
            std::printf("%s%s", picked[i].c_str(), (i + 1 == picked.size()) ? "\n" : " ");
        }
    }
    return 0;
}
