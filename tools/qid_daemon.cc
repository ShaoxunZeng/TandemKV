#include "qid_protocol.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <vector>
#include <string>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using namespace seasonzeng;

namespace {

struct HeldSlot {
    uint32_t ssd_index = 0;
    uint32_t qid = 0;
    int target_fd = -1;
    int owner_client_fd = -1;
    QidNvmeCursor cursor{};
    mflashkv_local_claim claim{};
};

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

bool send_all(int fd, const void* buf, size_t len) {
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

bool send_with_fd(int sock, const void* buf, size_t len, int pass_fd) {
    // Send the first byte with SCM_RIGHTS, then send remaining bytes cleanly.
    const auto* p = static_cast<const uint8_t*>(buf);
    struct iovec iov{};
    iov.iov_base = const_cast<uint8_t*>(p);
    iov.iov_len = 1;

    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))]{};
    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    if (pass_fd >= 0) {
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
        cmsg->cmsg_level = SOL_SOCKET;
        cmsg->cmsg_type = SCM_RIGHTS;
        cmsg->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(cmsg), &pass_fd, sizeof(int));
    }
    for (;;) {
        ssize_t n = ::sendmsg(sock, &msg, MSG_NOSIGNAL);
        if (n == 1) break;
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
    return send_all(sock, p + 1, len - 1);
}

bool recv_exact(int fd, void* buf, size_t len) {
    auto* p = static_cast<uint8_t*>(buf);
    while (len > 0) {
        ssize_t n = ::recv(fd, p, len, 0);
        if (n == 0) return false;
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= size_t(n);
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s SOCKET_PATH INDEX:QID [INDEX:QID ...]\n", argv[0]);
        return 2;
    }
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    const char* sock_path = argv[1];

    std::vector<HeldSlot> slots;
    for (int i = 2; i < argc; ++i) {
        unsigned idx = 0, qid = 0;
        if (std::sscanf(argv[i], "%u:%u", &idx, &qid) != 2) {
            std::fprintf(stderr, "Invalid INDEX:QID '%s'\n", argv[i]);
            return 2;
        }
        HeldSlot s{};
        s.ssd_index = idx;
        s.qid = qid;
        s.target_fd = ::open("/dev/mflashkv_target", O_RDWR);
        if (s.target_fd < 0) {
            std::perror("open /dev/mflashkv_target");
            return 1;
        }
        s.claim.target.index = idx;
        s.claim.target.qid = qid;
        if (::ioctl(s.target_fd, MFLASHKV_LOCAL_QUERY, &s.claim) != 0) {
            std::perror("MFLASHKV_LOCAL_QUERY");
            return 1;
        }
        if (s.claim.target.state != MFLASHKV_NVME_READY) {
            std::fprintf(stderr, "SSD %u QID %u is not NVME_READY (state=%u)\n",
                         idx, qid, s.claim.target.state);
            return 1;
        }
        if (::ioctl(s.target_fd, MFLASHKV_LOCAL_CLAIM, &s.claim) != 0) {
            std::perror("MFLASHKV_LOCAL_CLAIM");
            return 1;
        }
        std::fprintf(stdout, "[qid_daemon] Claimed slot %zu -> SSD %u QID %u (depth=%u, lba=%u)\n",
                     slots.size(), idx, qid, s.claim.target.endpoint.depth,
                     s.claim.target.endpoint.lba_bytes);
        std::fflush(stdout);
        slots.push_back(s);
    }

    ::unlink(sock_path);
    int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::perror("socket");
        return 1;
    }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
    if (::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(listen_fd, 32) != 0) {
        std::perror("listen");
        return 1;
    }
    std::fprintf(stdout, "[qid_daemon] READY on %s holding %zu QIDs\n", sock_path, slots.size());
    std::fflush(stdout);

    std::vector<struct pollfd> pfds;
    pfds.push_back({listen_fd, POLLIN, 0});

    while (!g_stop) {
        int rc = ::poll(pfds.data(), pfds.size(), 500);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) continue;

        if (pfds[0].revents & POLLIN) {
            int cfd = ::accept(listen_fd, nullptr, nullptr);
            if (cfd >= 0) pfds.push_back({cfd, POLLIN, 0});
        }

        for (size_t i = 1; i < pfds.size();) {
            if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) {
                ++i;
                continue;
            }
            int cfd = pfds[i].fd;
            QidDaemonReq req{};
            if (!recv_exact(cfd, &req, sizeof(req))) {
                for (auto& s : slots) {
                    if (s.owner_client_fd == cfd) {
                        std::fprintf(stderr, "[qid_daemon] WARN: client fd=%d disconnected while holding SSD %u QID %u\n",
                                     cfd, s.ssd_index, s.qid);
                        s.owner_client_fd = -1;
                    }
                }
                ::close(cfd);
                pfds.erase(pfds.begin() + long(i));
                continue;
            }

            QidDaemonResp resp{};
            if (req.op == kQidOpAcquire) {
                if (req.slot >= slots.size()) {
                    resp.status = -EINVAL;
                    send_all(cfd, &resp, sizeof(resp));
                } else if (slots[req.slot].owner_client_fd != -1) {
                    resp.status = -EBUSY;
                    send_all(cfd, &resp, sizeof(resp));
                } else {
                    auto& s = slots[req.slot];
                    s.owner_client_fd = cfd;
                    resp.status = 0;
                    resp.ssd_index = s.ssd_index;
                    resp.qid = s.qid;
                    resp.cursor = s.cursor;
                    resp.claim = s.claim;
                    send_with_fd(cfd, &resp, sizeof(resp), s.target_fd);
                }
            } else if (req.op == kQidOpRelease) {
                if (req.slot >= slots.size() || slots[req.slot].owner_client_fd != cfd) {
                    resp.status = -EINVAL;
                } else {
                    auto& s = slots[req.slot];
                    s.cursor = req.cursor;
                    s.owner_client_fd = -1;
                    resp.status = 0;
                    resp.ssd_index = s.ssd_index;
                    resp.qid = s.qid;
                    resp.cursor = s.cursor;
                }
                send_all(cfd, &resp, sizeof(resp));
            } else if (req.op == kQidOpCheckpoint) {
                if (req.slot >= slots.size() || slots[req.slot].owner_client_fd != cfd) {
                    resp.status = -EINVAL;
                } else {
                    auto& s = slots[req.slot];
                    s.cursor = req.cursor;
                    resp.status = 0;
                    resp.ssd_index = s.ssd_index;
                    resp.qid = s.qid;
                    resp.cursor = s.cursor;
                }
                send_all(cfd, &resp, sizeof(resp));
            } else if (req.op == kQidOpStatus) {
                if (req.slot < slots.size()) {
                    const auto& s = slots[req.slot];
                    resp.status = s.owner_client_fd == -1 ? 0 : 1;
                    resp.ssd_index = s.ssd_index;
                    resp.qid = s.qid;
                    resp.cursor = s.cursor;
                    resp.claim = s.claim;
                } else {
                    resp.status = -EINVAL;
                }
                send_all(cfd, &resp, sizeof(resp));
            } else {
                resp.status = -ENOSYS;
                send_all(cfd, &resp, sizeof(resp));
            }
            ++i;
        }
    }

    ::close(listen_fd);
    ::unlink(sock_path);
    for (auto& s : slots) {
        if (s.target_fd >= 0) ::close(s.target_fd);
    }
    return 0;
}
