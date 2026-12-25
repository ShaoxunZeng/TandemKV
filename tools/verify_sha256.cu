// Read-only ground-truth page verification tool across GPU-Direct NVMe and CPU SPDK NVMe paths.
// - Default mode: verifies that reading LBA {0, 1, 256} via GPU-Direct NVMe and CPU SPDK produces
//   identical bit-exact SHA-256 digests on every active SSD link (works on ANY SSD contents).
// - With --expect-h20-bm: additionally checks exact ground-truth digests from h20-bm validation SSDs.

#include "mflashkv/cpu_spdk.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace mflashkv;
using namespace seasonzeng;
using namespace seasonzeng::cpu_driver;

namespace sha256 {
static constexpr uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

std::string hex_prefix16(const uint8_t* data, size_t len) {
    uint32_t h[8] = {
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
    };
    std::vector<uint8_t> msg(data, data + len);
    uint64_t bitlen = uint64_t(len) * 8;
    msg.push_back(0x80);
    while ((msg.size() % 64) != 56) msg.push_back(0x00);
    for (int i = 7; i >= 0; --i) msg.push_back(uint8_t(bitlen >> (i * 8)));

    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + 4*i]) << 24) | (uint32_t(msg[off + 4*i + 1]) << 16) |
                   (uint32_t(msg[off + 4*i + 2]) << 8) | uint32_t(msg[off + 4*i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    char out[17];
    std::snprintf(out, sizeof(out), "%08x%08x", h[0], h[1]);
    return std::string(out);
}
} // namespace sha256

static std::string read_one_lba(IoLinkDevice* d_link_ptr, bool use_cpu_spdk, uint64_t lba,
                                CpuFinishPolicy pol = CpuFinishPolicy::Streaming) {
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    uint8_t* d_page = nullptr;
    IoRequest* d_req = nullptr;
    uint32_t* d_count = nullptr;
    IoStatus* d_res = nullptr;
    IoBatch* d_batch = nullptr;

    check_cuda(cudaMalloc(&d_page, kBlockBytes));
    check_cuda(cudaMemset(d_page, use_cpu_spdk ? 0xa5 : 0x5a, kBlockBytes));
    check_cuda(cudaMalloc(&d_req, sizeof(IoRequest)));
    check_cuda(cudaMalloc(&d_count, sizeof(uint32_t)));
    check_cuda(cudaMalloc(&d_res, sizeof(IoStatus)));
    check_cuda(cudaMalloc(&d_batch, sizeof(IoBatch)));

    IoRequest h_req{lba, d_page, 0};
    uint32_t h_cnt = 1;
    IoBatch h_batch{d_link_ptr, {d_req, d_count, 1}, d_res};
    check_cuda(cudaMemcpy(d_req, &h_req, sizeof(h_req), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_count, &h_cnt, sizeof(h_cnt), cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_res, 0, sizeof(IoStatus)));
    check_cuda(cudaMemcpy(d_batch, &h_batch, sizeof(h_batch), cudaMemcpyHostToDevice));

    if (!use_cpu_spdk) {
        if (int rc = mflashkv::cuda::submit_batches(d_batch, 1, stream, Operation::Read))
            throw std::runtime_error("GPU submit_batches failed: " + std::to_string(rc));
        if (int rc = mflashkv::cuda::finish_batches(d_batch, 1, stream))
            throw std::runtime_error("GPU finish_batches failed: " + std::to_string(rc));
    } else {
        if (int rc = seasonzeng::cpu_driver::submit_batches(d_batch, 1, stream, Operation::Read, pol))
            throw std::runtime_error("CPU SPDK submit_batches failed: " + std::to_string(rc));
        if (int rc = seasonzeng::cpu_driver::finish_batches(d_batch, 1, stream, pol))
            throw std::runtime_error("CPU SPDK finish_batches failed: " + std::to_string(rc));
    }
    check_cuda(cudaStreamSynchronize(stream));

    IoStatus h_res{};
    uint8_t h_page[kBlockBytes];
    check_cuda(cudaMemcpy(&h_res, d_res, sizeof(h_res), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(h_page, d_page, kBlockBytes, cudaMemcpyDeviceToHost));
    if (h_res.code != IoCode::Success) {
        throw std::runtime_error("IoStatus not Success: " + std::to_string(int(h_res.code)));
    }

    cudaFree(d_batch);
    cudaFree(d_res);
    cudaFree(d_count);
    cudaFree(d_req);
    cudaFree(d_page);
    cudaStreamDestroy(stream);
    return sha256::hex_prefix16(h_page, kBlockBytes);
}

int main(int argc, char** argv) {
    const char* env_sock = std::getenv("MFLASHKV_QID_SOCK");
    std::string sock = env_sock ? env_sock : "/tmp/mflashkv_qid.sock";
    int gpu = 4, numa = 1, spdk_core = 56;
    bool expect_h20_bm = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--sock" && i + 1 < argc) sock = argv[++i];
        else if (a == "--gpu" && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (a == "--numa" && i + 1 < argc) numa = std::atoi(argv[++i]);
        else if (a == "--core" && i + 1 < argc) spdk_core = std::atoi(argv[++i]);
        else if (a == "--expect-h20-bm") expect_h20_bm = true;
    }

    SharedNvmeLink ssd0, ssd1;
    ssd0.open(sock.c_str(), 0, gpu);
    ssd1.open(sock.c_str(), 1, gpu);

    struct Check { SharedNvmeLink* l; const char* name; uint64_t lba; const char* h20_expected; };
    Check checks[] = {
        {&ssd0, "SSD0", 0,   "f5f35ffd260e1030"},
        {&ssd0, "SSD0", 1,   "88ce45c5d63e3531"},
        {&ssd0, "SSD0", 256, "c05e10cbf5055001"},
        {&ssd1, "SSD1", 0,   "c18690b6cb2b81a3"},
    };

    std::vector<std::string> gpu_hashes;
    ssd0.push_cursor_to_gpu();
    ssd1.push_cursor_to_gpu();
    for (const auto& c : checks) {
        gpu_hashes.push_back(read_one_lba(c.l->d_link, false, c.lba));
    }
    ssd0.pull_cursor_from_gpu();
    ssd1.pull_cursor_from_gpu();

    CpuSpdkLinkContext ctx0, ctx1;
    ctx0.init(&ssd0, numa);
    ctx1.init(&ssd1, numa);
    for (CpuFinishPolicy pol : {CpuFinishPolicy::Streaming, CpuFinishPolicy::DirectHbm, CpuFinishPolicy::AsyncTma}) {
        const char* tag = (pol == CpuFinishPolicy::AsyncTma) ? "CPU_ASYNC_TMA"
                        : ((pol == CpuFinishPolicy::DirectHbm) ? "CPU_DIRECT_HBM" : "CPU_SPDK_STREAM");
        CpuSpdkWorkerPool pool;
        pool.start({&ctx0, &ctx1}, 1, {spdk_core}, pol);
        for (size_t i = 0; i < 4; ++i) {
            const auto& c = checks[i];
            IoLinkDevice* dl = (c.l == &ssd0) ? ctx0.d_link : ctx1.d_link;
            std::string spdk_hash = read_one_lba(dl, true, c.lba, pol);
            bool match = (spdk_hash == gpu_hashes[i]) && (!expect_h20_bm || spdk_hash == c.h20_expected);
            std::printf("  %s LBA %-4llu -> GPU=%s | %s=%s [%s]\n",
                        c.name, (unsigned long long)c.lba, gpu_hashes[i].c_str(), tag, spdk_hash.c_str(),
                        match ? "PASS" : "FAIL");
            if (!match) {
                pool.stop();
                return 1;
            }
        }
        pool.stop();
    }
    ssd0.checkpoint_cursor();
    ssd1.checkpoint_cursor();
    ctx0.destroy();
    ctx1.destroy();
    ssd0.close(false);
    ssd1.close(false);
    return 0;
}
