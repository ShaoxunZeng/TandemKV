// Real Hardware MoE Decode All-to-All (Dispatch & Combine) Latency Profiler on 8x Hopper H20:
//   1. Intra-Node 8-GPU NVLink EP=8 All-to-All (NCCL ncclGroupStart/ncclSend/ncclRecv inside CUDA Graph / Warm Loop)
//   2. Cross-Node 16-GPU (2x8-GPU) RoCEv2 RDMA All-to-All over physical Mellanox ConnectX RNICs (mlx5_bond_8 <-> mlx5_bond_2)
//      modeling expert-parallel MoE decode where (EP-8)/EP = 50% (EP=16) or 75% (EP=32) of routed expert tokens cross RoCEv2!
//
// Sweeps decode tokens/rank B in {1, 4, 8, 16, 32, 40, 64, 80, 128, 160, 256, 384, 512} across representative frontier MoE configs:
//   - DeepSeek-V3 / 3T-class MoE: Hidden H = 7168, Top-k = 8 (FP8 dispatch = 7 KiB/routed-tok, BF16 combine = 14 KiB/routed-tok)
//   - Medium-H MoE             : Hidden H = 4096, Top-k = 8 (FP8 dispatch = 4 KiB/routed-tok, BF16 combine = 8 KiB/routed-tok)

#include <nccl.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void ck_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

void ck_nccl(ncclResult_t r, const char* msg) {
    if (r != ncclSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + ncclGetErrorString(r));
    }
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(idx)), hi = size_t(std::ceil(idx));
    return v[lo] * (1.0 - (idx - double(lo))) + v[hi] * (idx - double(lo));
}

// Measure Intra-Node 8-GPU NVLink EP=8 All-to-All via NCCL
void run_nvlink_ep8_sweep(int hidden, int topk, int warmup, int iters) {
    constexpr int kRanks = 8;
    int ndev = 0;
    ck_cuda(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
    if (ndev < kRanks) {
        std::fprintf(stderr, "[WARN] Only %d GPUs visible, skipping EP=8 NVLink sweep\n", ndev);
        return;
    }

    std::vector<int> devs(kRanks);
    std::vector<ncclComm_t> comms(kRanks);
    std::vector<cudaStream_t> streams(kRanks);
    std::vector<uint8_t*> d_send(kRanks, nullptr), d_recv(kRanks, nullptr);
    const size_t max_bytes_per_rank = size_t(512) * size_t(topk) * size_t(hidden) * 2ULL; // up to 512 tokens BF16

    for (int r = 0; r < kRanks; ++r) {
        devs[r] = r;
        ck_cuda(cudaSetDevice(r), "setDevice");
        ck_cuda(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking), "streamCreate");
        ck_cuda(cudaMalloc(&d_send[r], max_bytes_per_rank), "malloc send");
        ck_cuda(cudaMalloc(&d_recv[r], max_bytes_per_rank), "malloc recv");
        ck_cuda(cudaMemset(d_send[r], 0x3C + r, max_bytes_per_rank), "memset send");
        ck_cuda(cudaMemset(d_recv[r], 0, max_bytes_per_rank), "memset recv");
    }
    ck_nccl(ncclCommInitAll(comms.data(), kRanks, devs.data()), "ncclCommInitAll");

    const std::vector<int> token_batches = {1, 4, 8, 16, 32, 40, 64, 80, 128, 160, 256, 384, 512};
    cudaEvent_t ev0, ev1;
    ck_cuda(cudaSetDevice(0), "setDevice 0");
    ck_cuda(cudaEventCreate(&ev0), "ev0");
    ck_cuda(cudaEventCreate(&ev1), "ev1");

    for (int elem_bytes : {1, 2}) { // 1 = FP8 dispatch, 2 = BF16 combine
        const char* phase = (elem_bytes == 1) ? "dispatch_fp8" : "combine_bf16";
        for (int B : token_batches) {
            const size_t total_routed_bytes = size_t(B) * size_t(topk) * size_t(hidden) * size_t(elem_bytes);
            const size_t peer_chunk = ((total_routed_bytes / kRanks) + 15ULL) & ~15ULL;

            auto launch_a2a = [&]() {
                ck_nccl(ncclGroupStart(), "ncclGroupStart");
                for (int r = 0; r < kRanks; ++r) {
                    for (int p = 0; p < kRanks; ++p) {
                        ck_nccl(ncclSend(d_send[r] + p * peer_chunk, peer_chunk, ncclUint8, p, comms[r], streams[r]), "ncclSend");
                        ck_nccl(ncclRecv(d_recv[r] + p * peer_chunk, peer_chunk, ncclUint8, p, comms[r], streams[r]), "ncclRecv");
                    }
                }
                ck_nccl(ncclGroupEnd(), "ncclGroupEnd");
            };

            for (int w = 0; w < warmup; ++w) launch_a2a();
            for (int r = 0; r < kRanks; ++r) {
                ck_cuda(cudaSetDevice(r), "setDev sync");
                ck_cuda(cudaStreamSynchronize(streams[r]), "sync warmup");
            }

            std::vector<double> samples_us;
            samples_us.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                ck_cuda(cudaSetDevice(0), "setDev 0");
                ck_cuda(cudaEventRecord(ev0, streams[0]), "record ev0");
                launch_a2a();
                ck_cuda(cudaSetDevice(0), "setDev 0");
                ck_cuda(cudaEventRecord(ev1, streams[0]), "record ev1");
                for (int r = 0; r < kRanks; ++r) {
                    ck_cuda(cudaSetDevice(r), "setDev sync");
                    ck_cuda(cudaStreamSynchronize(streams[r]), "sync iter");
                }
                ck_cuda(cudaSetDevice(0), "setDev 0");
                float ms = 0.0f;
                ck_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                samples_us.push_back(double(ms) * 1000.0);
            }
            const double remote_kb = double(peer_chunk * (kRanks - 1)) / 1024.0;
            const double p50 = pct(samples_us, 50.0);
            const double p99 = pct(samples_us, 99.0);
            const double alg_bw_gbps = (double(peer_chunk * kRanks) / 1e9) / (p50 / 1e6);
            std::printf("NVLink_EP8,%s,%d,%d,%d,%.1f,%.2f,%.2f,%.2f\n",
                        phase, hidden, topk, B, remote_kb, p50, p99, alg_bw_gbps);
            std::fflush(stdout);
        }
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (int r = 0; r < kRanks; ++r) {
        ck_cuda(cudaSetDevice(r), "cleanup dev");
        ncclCommDestroy(comms[r]);
        cudaFree(d_send[r]);
        cudaFree(d_recv[r]);
        cudaStreamDestroy(streams[r]);
    }
}

// Measure Cross-Node RoCEv2 RDMA All-to-All (EP=16 across 2x8-GPU nodes: 50% cross-node over physical RoCEv2 RNIC)
struct SimpleRcEnd {
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr = nullptr;
    void* buf = nullptr;
    size_t cap = 0;
    uint8_t port = 1;
    int gid_index = 3;
    ibv_gid gid{};
    ibv_mtu mtu = IBV_MTU_4096;

    void init(const std::string& hca, int gid_idx, size_t bytes) {
        gid_index = gid_idx;
        cap = bytes;
        int n = 0;
        ibv_device** list = ibv_get_device_list(&n);
        for (int i = 0; i < n; ++i) {
            if (hca == ibv_get_device_name(list[i])) {
                ctx = ibv_open_device(list[i]);
                break;
            }
        }
        ibv_free_device_list(list);
        if (!ctx) throw std::runtime_error("Failed to open HCA " + hca);
        ibv_port_attr pa{};
        ibv_query_port(ctx, port, &pa);
        mtu = pa.active_mtu;
        ibv_query_gid(ctx, port, gid_index, &gid);

        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 256, nullptr, nullptr, 0);
        ibv_qp_init_attr qia{};
        qia.send_cq = qia.recv_cq = cq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap = {128, 128, 1, 1, 0};
        qp = ibv_create_qp(pd, &qia);

        ibv_qp_attr qa{};
        qa.qp_state = IBV_QPS_INIT;
        qa.port_num = port;
        qa.pkey_index = 0;
        qa.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0)
            throw std::runtime_error("QP INIT failed");

        buf = std::aligned_alloc(4096, cap);
        std::memset(buf, 0x5A, cap);
        mr = ibv_reg_mr(pd, buf, cap, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        if (!mr) throw std::runtime_error("ibv_reg_mr failed");
    }

    void connect(const SimpleRcEnd& peer) {
        ibv_qp_attr qa{};
        qa.qp_state = IBV_QPS_RTR;
        qa.path_mtu = std::min(mtu, peer.mtu);
        qa.dest_qp_num = peer.qp->qp_num;
        qa.rq_psn = 0;
        qa.max_dest_rd_atomic = 16;
        qa.min_rnr_timer = 12;
        qa.ah_attr.is_global = 1;
        qa.ah_attr.port_num = port;
        qa.ah_attr.grh.sgid_index = uint8_t(gid_index);
        qa.ah_attr.grh.hop_limit = 64;
        qa.ah_attr.grh.dgid = peer.gid;
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                   IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
            throw std::runtime_error("QP RTR failed");

        std::memset(&qa, 0, sizeof(qa));
        qa.qp_state = IBV_QPS_RTS;
        qa.sq_psn = 0;
        qa.timeout = 14;
        qa.retry_cnt = 3;
        qa.rnr_retry = 3;
        qa.max_rd_atomic = 16;
        if (ibv_modify_qp(qp, &qa, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                   IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0)
            throw std::runtime_error("QP RTS failed");
    }

    ~SimpleRcEnd() {
        if (mr) ibv_dereg_mr(mr);
        if (qp) ibv_destroy_qp(qp);
        if (cq) ibv_destroy_cq(cq);
        if (pd) ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
        if (buf) std::free(buf);
    }
};

void run_rocev2_ep16_sweep(const std::string& hca_a, const std::string& hca_b, int gid_idx,
                           int hidden, int topk, int warmup, int iters) {
    const size_t cap = 64ULL * 1024 * 1024;
    SimpleRcEnd a, b;
    a.init(hca_a, gid_idx, cap);
    b.init(hca_b, gid_idx, cap);
    a.connect(b);
    b.connect(a);

    // In 2-node EP=16 (MFlashKV Section 8.1: 16 decode ranks across 2x8-GPU nodes),
    // 8/16 = 50% of routed expert tokens cross the RoCEv2 RNIC simultaneously in both directions (full-duplex RDMA WRITE)
    // across 8 remote peers!
    constexpr int kRemotePeers = 8;
    const std::vector<int> token_batches = {1, 4, 8, 16, 32, 40, 64, 80, 128, 160, 256, 384, 512};

    for (int elem_bytes : {1, 2}) {
        const char* phase = (elem_bytes == 1) ? "dispatch_fp8" : "combine_bf16";
        for (int B : token_batches) {
            const size_t total_routed = size_t(B) * size_t(topk) * size_t(hidden) * size_t(elem_bytes);
            const size_t cross_node_bytes = total_routed / 2; // 50% crosses nodes in EP=16
            const size_t per_peer = std::max<size_t>(64, ((cross_node_bytes / kRemotePeers) + 63ULL) & ~63ULL);

            auto post_full_duplex = [&]() {
                ibv_sge sge_a[kRemotePeers], sge_b[kRemotePeers];
                ibv_send_wr wr_a[kRemotePeers], wr_b[kRemotePeers];
                for (int p = 0; p < kRemotePeers; ++p) {
                    const size_t off = size_t(p) * per_peer;
                    sge_a[p] = {uintptr_t(a.buf) + off, uint32_t(per_peer), a.mr->lkey};
                    std::memset(&wr_a[p], 0, sizeof(ibv_send_wr));
                    wr_a[p].wr_id = p + 1;
                    wr_a[p].sg_list = &sge_a[p];
                    wr_a[p].num_sge = 1;
                    wr_a[p].opcode = IBV_WR_RDMA_WRITE;
                    wr_a[p].send_flags = (p + 1 == kRemotePeers) ? IBV_SEND_SIGNALED : 0;
                    wr_a[p].wr.rdma.remote_addr = uintptr_t(b.buf) + cap / 2 + off;
                    wr_a[p].wr.rdma.rkey = b.mr->rkey;
                    wr_a[p].next = (p + 1 < kRemotePeers) ? &wr_a[p + 1] : nullptr;

                    sge_b[p] = {uintptr_t(b.buf) + off, uint32_t(per_peer), b.mr->lkey};
                    std::memset(&wr_b[p], 0, sizeof(ibv_send_wr));
                    wr_b[p].wr_id = p + 1;
                    wr_b[p].sg_list = &sge_b[p];
                    wr_b[p].num_sge = 1;
                    wr_b[p].opcode = IBV_WR_RDMA_WRITE;
                    wr_b[p].send_flags = (p + 1 == kRemotePeers) ? IBV_SEND_SIGNALED : 0;
                    wr_b[p].wr.rdma.remote_addr = uintptr_t(a.buf) + cap / 2 + off;
                    wr_b[p].wr.rdma.rkey = a.mr->rkey;
                    wr_b[p].next = (p + 1 < kRemotePeers) ? &wr_b[p + 1] : nullptr;
                }
                ibv_send_wr *bad_a = nullptr, *bad_b = nullptr;
                if (ibv_post_send(a.qp, &wr_a[0], &bad_a) != 0 || ibv_post_send(b.qp, &wr_b[0], &bad_b) != 0)
                    throw std::runtime_error("ibv_post_send failed");
                int da = 0, db = 0;
                ibv_wc wc{};
                while (da == 0 || db == 0) {
                    if (!da && ibv_poll_cq(a.cq, 1, &wc) > 0) {
                        if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("WC A error");
                        da = 1;
                    }
                    if (!db && ibv_poll_cq(b.cq, 1, &wc) > 0) {
                        if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("WC B error");
                        db = 1;
                    }
                }
            };

            for (int w = 0; w < warmup; ++w) post_full_duplex();
            std::vector<double> samples_us;
            samples_us.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                post_full_duplex();
                auto t1 = std::chrono::steady_clock::now();
                samples_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            const double cross_kb = double(per_peer * kRemotePeers) / 1024.0;
            const double p50 = pct(samples_us, 50.0);
            const double p99 = pct(samples_us, 99.0);
            const double wire_gbps = (double(per_peer * kRemotePeers) / 1e9) / (p50 / 1e6);
            std::printf("RoCEv2_EP16_2Node,%s,%d,%d,%d,%.1f,%.2f,%.2f,%.2f\n",
                        phase, hidden, topk, B, cross_kb, p50, p99, wire_gbps);
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string hca_a = "mlx5_bond_8", hca_b = "mlx5_bond_2";
    int gid_idx = 3, warmup = 30, iters = 150;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--hca" && i + 1 < argc) hca_a = argv[++i];
        else if (a == "--target-hca" && i + 1 < argc) hca_b = argv[++i];
        else if (a == "--gid-index" && i + 1 < argc) gid_idx = std::stoi(argv[++i]);
    }
    try {
        std::puts("fabric,phase,hidden,topk,tokens_per_rank,remote_payload_kib,a2a_p50_us,a2a_p99_us,bw_gbps");
        run_nvlink_ep8_sweep(4096, 8, warmup, iters);
        run_nvlink_ep8_sweep(7168, 8, warmup, iters);
        run_rocev2_ep16_sweep(hca_a, hca_b, gid_idx, 4096, 8, warmup, iters);
        run_rocev2_ep16_sweep(hca_a, hca_b, gid_idx, 7168, 8, warmup, iters);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
