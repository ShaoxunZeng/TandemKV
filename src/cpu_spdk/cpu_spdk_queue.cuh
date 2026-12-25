#pragma once
#include "../../tools/qid_client.hpp"
#include "vfio_nvme_driver.hpp"
#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"
#ifdef MFLASHKV_ENABLE_RDMA
#include "cpu_rdma_link.hpp"
#endif
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <thread>
#include <vector>

namespace seasonzeng::cpu_driver {

// Shared host-pinned memory channel between 1 GPU link warp and 1 CPU user-space NVMe poller.
// Allocated on NUMA node 1 (local to GPU 4/5 and Solidigm SSD 0/1) and mapped into GPU UVA.
struct alignas(4096) CpuQueueChannel {
    // GPU -> CPU payload descriptor ring (8B block_id; plus 8B HBM address & 4B RDMA lkey in DirectHbm mode)
    alignas(128) uint64_t req_blocks[MFLASHKV_DEPTH];
    alignas(128) uint64_t req_addrs[MFLASHKV_DEPTH];
    alignas(128) uint32_t req_lkeys[MFLASHKV_DEPTH];

    // GPU -> CPU submission doorbell cache line
    alignas(128) struct {
        uint32_t wave_count;
        uint32_t op;
        uint64_t submit_seq;
    } g2c;

    // CPU -> GPU streaming slot-ready bitmap (2048 bits = 32 * 8B = 256B = 2x128B cache lines)
    alignas(128) uint64_t ready_bitmap[MFLASHKV_DEPTH / 64];

    // CPU -> GPU wave completion doorbell + telemetry cache line
    alignas(128) struct {
        uint32_t nvme_errors;
        uint32_t fault;
        uint64_t done_seq;
        uint64_t sq_submit_ns;
        uint64_t cq_complete_ns;
    } c2g;

    // Only inspected if nvme_errors > 0
    alignas(128) uint16_t slot_status[MFLASHKV_DEPTH];
};

// GPU-side link state (inherits IoLinkDevice so it plugs directly into mflashkv::IoBatch::link!)
struct CpuLinkDevice : mflashkv::IoLinkDevice {
    CpuQueueChannel* dev_channel = nullptr;
    uint8_t* dev_staging_pool = nullptr;
    uint64_t total_4k_blocks = 0;
    uint64_t timeout_ns = 5000000000ULL;
    uint32_t depth = MFLASHKV_DEPTH;

    // Mutable GPU-side state across CUDA Graph replays
    uint64_t next_seq = 0;
    uint64_t active_seq = 0;
    uint64_t active_deadline_ns = 0;
    uint32_t active_wave_count = 0;
    mflashkv::Operation active_op = mflashkv::Operation::Read;
    uint32_t fault = 0;
};

enum class CpuFinishPolicy : uint32_t {
    Batch = 0,     // Simplest GPU poll: wait for single done_seq, then 16-warp TMA copy on main stream
    Streaming = 1, // Adaptive GPU poll: done_seq fast-path + 2048-bit ready_bitmap overlapped TMA copy on main stream
    DirectHbm = 2, // 0-SM CPU SPDK + CUDA 12.8 cudaMemcpyBatchAsync Hardware Copy-Engine scatter directly to HBM
    AsyncTma = 3   // Single-CUDA-Graph forked high-priority background TMA stream overlapped with layer compute
};

// ======================== GPU DEVICE KERNELS (ZERO NVMe PROTOCOL!) ========================

inline constexpr unsigned kCpuCopyWarps = 16;
inline constexpr unsigned kCpuFinishThreads = 32 * kCpuCopyWarps;

struct alignas(128) CpuReadScratch {
    alignas(128) uint8_t pages[kCpuCopyWarps][mflashkv::kBlockBytes];
    uint64_t barriers[kCpuCopyWarps];
    uint16_t slot_list[MFLASHKV_DEPTH]; // 4 KiB dense list of ready slots
    uint32_t round_count;               // 0 = terminate copy workers
    uint32_t batch_all_mode;            // 1 = slot_list is identity [0..round_count-1]
    const mflashkv::IoRequest* requests;
    const uint8_t* staging_pool;
};

__device__ __forceinline__ uint64_t gpu_now_ns() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}

template <unsigned Id>
__device__ __forceinline__ void cpu_cta_barrier() {
    asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(kCpuFinishThreads) : "memory");
}

__device__ __forceinline__ void copy_page_vec(uint32_t lane, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        for (uint32_t i = lane; i < mflashkv::kBlockBytes / sizeof(uint4); i += 32) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
    } else {
        for (uint32_t i = lane; i < mflashkv::kBlockBytes; i += 32) {
            dst[i] = src[i];
        }
    }
}

__device__ inline void tma_copy_round(uint32_t lane, unsigned warp, CpuReadScratch& scratch) {
    const uint32_t page = __cvta_generic_to_shared(scratch.pages[warp]);
    const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[warp]);
    const uint32_t n = scratch.round_count;
    const bool identity = scratch.batch_all_mode != 0;

    for (unsigned idx = warp; idx < n; idx += kCpuCopyWarps) {
        const uint32_t slot = identity ? idx : uint32_t(scratch.slot_list[idx]);
        const uint8_t* src = scratch.staging_pool + size_t(slot) * mflashkv::kBlockBytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (lane == 0) {
            uint64_t token;
            asm volatile(
                "fence.proxy.async;\n\t"
                "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %2, [%1];"
                : "=&l"(token)
                : "r"(barrier), "r"(mflashkv::kBlockBytes), "r"(page), "l"(src)
                : "memory");
            uint32_t done;
            do {
                asm volatile(
                    "{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                    : "=r"(done)
                    : "r"(barrier), "l"(token)
                    : "memory");
            } while (!done);
        }
        __syncwarp();
        copy_page_vec(lane, scratch.requests[slot].address, scratch.pages[warp]);
        __syncwarp();
#else
        copy_page_vec(lane, scratch.requests[slot].address, src);
        __syncwarp();
#endif
    }
}

template <CpuFinishPolicy Policy>
__device__ inline bool post_cpu_wave(CpuLinkDevice* ql, uint32_t lane, mflashkv::Operation op,
                                     const mflashkv::IoRequest* req, uint32_t n,
                                     mflashkv::IoStatus* results) {
    bool bad = false;
    for (uint32_t i = lane; i < n; i += 32) {
        bad |= (req[i].block_id >= ql->total_4k_blocks);
    }
    if (__any_sync(0xffffffffu, bad) || ql->fault ||
        (op != mflashkv::Operation::Read &&
         !(op == mflashkv::Operation::Write && Policy == CpuFinishPolicy::DirectHbm))) {
        return false;
    }

    CpuQueueChannel* ch = ql->dev_channel;
    for (uint32_t i = lane; i < n; i += 32) {
        ch->req_blocks[i] = req[i].block_id;
        if constexpr (Policy == CpuFinishPolicy::DirectHbm) {
            ch->req_addrs[i] = reinterpret_cast<uint64_t>(req[i].address);
            ch->req_lkeys[i] = req[i].lkey;
        }
        results[i] = {mflashkv::IoCode::Pending, 0, 0, 0};
    }
    if constexpr (Policy == CpuFinishPolicy::Streaming) {
        // Clear all 32 bitmap words (2048 bits) BEFORE release-publishing submit_seq.
        // Guarantees 100% race-free streaming polls on subsequent finish!
        if (lane < (MFLASHKV_DEPTH / 64)) {
            ch->ready_bitmap[lane] = 0ULL;
        }
    }
    __syncwarp();

    if (lane == 0) {
        const uint64_t seq = ++ql->next_seq;
        ch->g2c.wave_count = n;
        ch->g2c.op = uint32_t(op);
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(&ch->g2c.submit_seq), "l"(seq)
                     : "memory");
        ql->active_seq = seq;
        ql->active_wave_count = n;
        ql->active_op = op;
        ql->active_deadline_ns = gpu_now_ns() + ql->timeout_ns;
    }
    __syncwarp();
    return true;
}

template <CpuFinishPolicy Policy>
__global__ void cpu_issue_kernel(const mflashkv::IoBatch* batches, mflashkv::Operation op) {
    const auto b = batches[blockIdx.x];
    const uint32_t lane = threadIdx.x & 31u;
    auto* ql = static_cast<CpuLinkDevice*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = mflashkv::nvme::wave_size(count, ql->depth);

    if (lane == 0) ql->active_wave_count = 0;
    __syncwarp();

    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        post_cpu_wave<Policy>(ql, lane, op, b.requests.items, wave, b.results)) {
        issued = wave;
    }
    const auto code = ql->fault ? mflashkv::IoCode::TransportError : mflashkv::IoCode::NotCompleted;
    for (uint32_t i = issued + lane; i < (count < b.requests.capacity ? count : b.requests.capacity); i += 32) {
        b.results[i] = {code, 0, 0, 0};
    }
}

__device__ __forceinline__ uint64_t acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

template <bool Streaming>
__device__ inline int complete_cpu_wave(CpuLinkDevice* ql, uint32_t lane, CpuReadScratch& scratch,
                                        const mflashkv::IoRequest* req, uint32_t wave_count,
                                        uint64_t expected_seq, uint64_t deadline_ns,
                                        mflashkv::IoStatus* results) {
    CpuQueueChannel* ch = ql->dev_channel;

    auto run_batch_copy_fastpath = [&]() -> int {
        const uint32_t errs = ch->c2g.nvme_errors;
        if (lane == 0) {
            scratch.requests = req;
            scratch.staging_pool = ql->dev_staging_pool;
            scratch.batch_all_mode = 1;
            scratch.round_count = wave_count;
        }
        cpu_cta_barrier<1>();
        tma_copy_round(lane, 0, scratch);
        cpu_cta_barrier<2>();

        if (errs == 0) {
            for (uint32_t i = lane; i < wave_count; i += 32) {
                results[i] = {mflashkv::IoCode::Success, 0, 0, 0};
            }
        } else {
            for (uint32_t i = lane; i < wave_count; i += 32) {
                uint16_t st = ch->slot_status[i];
                if (st == 0) results[i] = {mflashkv::IoCode::Success, 0, 0, 0};
                else results[i] = {mflashkv::IoCode::NvmeError, uint8_t((st >> 8) & 7), uint8_t(st & 0xff), 0};
            }
            return 1;
        }
        __syncwarp();
        return 0;
    };

    if constexpr (!Streaming) {
        // B-CPU-Batch: Warp 0 leader polls ONE single uint64_t done_seq!
        int ok = 1;
        if (lane == 0) {
            while (acquire_sys_u64(&ch->c2g.done_seq) != expected_seq) {
                if (gpu_now_ns() > deadline_ns) {
                    ok = -1;
                    break;
                }
            }
            if (ok > 0 && ch->c2g.fault) ok = -1;
        }
        ok = __shfl_sync(0xffffffffu, ok, 0);
        if (ok < 0) return -1;
        return run_batch_copy_fastpath();
    } else {
        // Adaptive Fast-Path: if CPU already harvested all CQEs during layer compute,
        // bypass 256B ready_bitmap polling, warp prefix-sum, and slot_list indirection!
        int already_done = 0;
        if (lane == 0) {
            if (acquire_sys_u64(&ch->c2g.done_seq) == expected_seq) {
                already_done = ch->c2g.fault ? -1 : 1;
            }
        }
        already_done = __shfl_sync(0xffffffffu, already_done, 0);
        if (already_done < 0) return -1;
        if (already_done > 0) {
            return run_batch_copy_fastpath();
        }

        // B-CPU-Stream: All 32 lanes of Warp 0 load 32x64b = 2048-bit ready_bitmap in ONE coalesced read!
        uint64_t seen_word = 0ULL;
        const uint64_t valid_mask =
            (lane * 64 >= wave_count) ? 0ULL :
            ((lane * 64 + 64 <= wave_count) ? ~0ULL : ((1ULL << (wave_count - lane * 64)) - 1ULL));

        uint32_t completed = 0;
        while (completed < wave_count) {
            uint64_t now = 0;
            if (lane == 0) now = gpu_now_ns();
            now = __shfl_sync(0xffffffffu, (unsigned long long)now, 0);
            if (now > deadline_ns) return -1;

            const uint64_t word = acquire_sys_u64(&ch->ready_bitmap[lane]) & valid_mask;
            uint64_t newly = word & ~seen_word;
            if (!__any_sync(0xffffffffu, newly != 0ULL)) {
                continue;
            }
            seen_word |= newly;

            // Parallel warp prefix sum of popcount(newly) to compact ready slot IDs into scratch.slot_list
            uint32_t cnt = uint32_t(__popcll(newly));
            uint32_t incl = cnt;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                uint32_t n = __shfl_up_sync(0xffffffffu, incl, offset);
                if (lane >= uint32_t(offset)) incl += n;
            }
            const uint32_t round_new = __shfl_sync(0xffffffffu, incl, 31);
            uint32_t out_pos = incl - cnt;
            uint64_t tmp = newly;
            while (tmp) {
                uint32_t b = uint32_t(__ffsll(tmp) - 1);
                scratch.slot_list[out_pos++] = uint16_t(lane * 64 + b);
                tmp &= (tmp - 1);
            }
            __syncwarp();

            if (lane == 0) {
                scratch.requests = req;
                scratch.staging_pool = ql->dev_staging_pool;
                scratch.batch_all_mode = 0;
                scratch.round_count = round_new;
            }
            cpu_cta_barrier<1>();
            tma_copy_round(lane, 0, scratch);
            cpu_cta_barrier<2>();

            for (uint32_t i = lane; i < round_new; i += 32) {
                results[scratch.slot_list[i]] = {mflashkv::IoCode::Success, 0, 0, 0};
            }
            completed += round_new;
            __syncwarp();
        }

        // Wait for CPU done_seq barrier to confirm zero errors & CQ doorbell completion
        int ok = 1;
        if (lane == 0) {
            while (acquire_sys_u64(&ch->c2g.done_seq) != expected_seq) {
                if (gpu_now_ns() > deadline_ns) {
                    ok = -1;
                    break;
                }
            }
            if (ok > 0 && ch->c2g.fault) ok = -1;
        }
        ok = __shfl_sync(0xffffffffu, ok, 0);
        if (ok < 0) return -1;
        if (ch->c2g.nvme_errors > 0) {
            for (uint32_t i = lane; i < wave_count; i += 32) {
                uint16_t st = ch->slot_status[i];
                if (st != 0) results[i] = {mflashkv::IoCode::NvmeError, uint8_t((st >> 8) & 7), uint8_t(st & 0xff), 0};
            }
            return 1;
        }
        return 0;
    }
}

template <bool Streaming>
__global__ void __launch_bounds__(kCpuFinishThreads) cpu_finish_kernel(const mflashkv::IoBatch* batches) {
    extern __shared__ CpuReadScratch dyn_scratch[];
    CpuReadScratch& scratch = dyn_scratch[0];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x < kCpuCopyWarps) {
        const uint32_t bar = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(bar) : "memory");
    }
#endif
    __syncthreads();

    const unsigned warp = threadIdx.x / 32;
    const uint32_t lane = threadIdx.x & 31u;

    if (warp > 0) {
        for (;;) {
            cpu_cta_barrier<1>();
            if (!scratch.round_count) return;
            tma_copy_round(lane, warp, scratch);
            cpu_cta_barrier<2>();
        }
    }

    const auto b = batches[blockIdx.x];
    auto* ql = static_cast<CpuLinkDevice*>(b.link);
    uint32_t wave_count = ql->active_wave_count;
    if (wave_count > 0) {
        const uint32_t total = *b.requests.count;
        uint32_t first = 0;
        uint64_t seq = ql->active_seq;
        uint64_t deadline = ql->active_deadline_ns;
        const mflashkv::Operation op = ql->active_op;

        for (;;) {
            auto* res = b.results + first;
            int rc = complete_cpu_wave<Streaming>(ql, lane, scratch, b.requests.items + first,
                                                  wave_count, seq, deadline, res);
            if (rc < 0) {
                if (lane == 0) ql->fault = 1;
                for (uint32_t i = lane; i < wave_count; i += 32) {
                    if (res[i].code == mflashkv::IoCode::Pending) {
                        res[i] = {mflashkv::IoCode::TransportError, 0, 0, 0};
                    }
                }
                break;
            }
            first += wave_count;
            if (rc != 0 || first == total) break;

            const uint32_t next = mflashkv::nvme::wave_size(total - first, ql->depth);
            constexpr CpuFinishPolicy Pol = Streaming ? CpuFinishPolicy::Streaming : CpuFinishPolicy::Batch;
            if (!post_cpu_wave<Pol>(ql, lane, op, b.requests.items + first, next, b.results + first)) {
                break;
            }
            wave_count = ql->active_wave_count;
            seq = ql->active_seq;
            deadline = ql->active_deadline_ns;
        }
        if (lane == 0) ql->active_wave_count = 0;
    }

    if (lane == 0) scratch.round_count = 0;
    cpu_cta_barrier<1>();
}

// 1-Warp Zero-Copy GPU Finish Kernel for DirectHbm mode:
// CPU SPDK + GPU Hardware Copy Engine (0 SM) already scattered 4 KiB pages into target HBM during layer compute!
__global__ void __launch_bounds__(32) cpu_direct_finish_kernel(const mflashkv::IoBatch* batches) {
    const uint32_t lane = threadIdx.x & 31u;
    const auto b = batches[blockIdx.x];
    auto* ql = static_cast<CpuLinkDevice*>(b.link);
    uint32_t wave_count = ql->active_wave_count;
    if (wave_count > 0) {
        const uint32_t total = *b.requests.count;
        uint32_t first = 0;
        uint64_t seq = ql->active_seq;
        uint64_t deadline = ql->active_deadline_ns;
        const mflashkv::Operation op = ql->active_op;
        CpuQueueChannel* ch = ql->dev_channel;

        for (;;) {
            auto* res = b.results + first;
            int ok = 1;
            if (lane == 0) {
                while (acquire_sys_u64(&ch->c2g.done_seq) != seq) {
                    if (gpu_now_ns() > deadline) {
                        ok = -1;
                        break;
                    }
#if __CUDA_ARCH__ >= 700
                    __nanosleep(64);
#endif
                }
                if (ok > 0 && ch->c2g.fault) ok = -1;
            }
            ok = __shfl_sync(0xffffffffu, ok, 0);
            if (ok < 0) {
                if (lane == 0) ql->fault = 1;
                for (uint32_t i = lane; i < wave_count; i += 32) {
                    if (res[i].code == mflashkv::IoCode::Pending) {
                        res[i] = {mflashkv::IoCode::TransportError, 0, 0, 0};
                    }
                }
                break;
            }

            uint32_t errs = (lane == 0) ? ch->c2g.nvme_errors : 0u;
            errs = __shfl_sync(0xffffffffu, errs, 0);
            int rc = 0;
            if (errs == 0) {
                for (uint32_t i = lane; i < wave_count; i += 32) {
                    res[i] = {mflashkv::IoCode::Success, 0, 0, 0};
                }
            } else {
                for (uint32_t i = lane; i < wave_count; i += 32) {
                    uint16_t st = ch->slot_status[i];
                    if (st == 0) res[i] = {mflashkv::IoCode::Success, 0, 0, 0};
                    else res[i] = {mflashkv::IoCode::NvmeError, uint8_t((st >> 8) & 7), uint8_t(st & 0xff), 0};
                }
                rc = 1;
            }
            __syncwarp();

            first += wave_count;
            if (rc != 0 || first == total) break;

            const uint32_t next = mflashkv::nvme::wave_size(total - first, ql->depth);
            if (!post_cpu_wave<CpuFinishPolicy::DirectHbm>(ql, lane, op, b.requests.items + first, next, b.results + first)) {
                break;
            }
            wave_count = ql->active_wave_count;
            seq = ql->active_seq;
            deadline = ql->active_deadline_ns;
        }
        if (lane == 0) ql->active_wave_count = 0;
    }
}

inline void configure_cpu_kernels() {
    static bool configured = false;
    if (configured) return;
    constexpr int bytes = sizeof(CpuReadScratch);
    check_cuda(cudaFuncSetAttribute(cpu_issue_kernel<CpuFinishPolicy::Batch>, cudaFuncAttributeMaxDynamicSharedMemorySize, 0));
    check_cuda(cudaFuncSetAttribute(cpu_issue_kernel<CpuFinishPolicy::Streaming>, cudaFuncAttributeMaxDynamicSharedMemorySize, 0));
    check_cuda(cudaFuncSetAttribute(cpu_issue_kernel<CpuFinishPolicy::DirectHbm>, cudaFuncAttributeMaxDynamicSharedMemorySize, 0));
    check_cuda(cudaFuncSetAttribute(cpu_finish_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    check_cuda(cudaFuncSetAttribute(cpu_finish_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    configured = true;
}

struct BgTmaGraphStreams {
    int gpu = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;

    void ensure() {
        int cur = 0;
        check_cuda(cudaGetDevice(&cur), "cudaGetDevice");
        if (stream && gpu == cur) return;
        if (stream) {
            cudaEventDestroy(ev_fork);
            cudaEventDestroy(ev_join);
            cudaStreamDestroy(stream);
        }
        gpu = cur;
        int least = 0, greatest = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least, &greatest), "getStreamPriorityRange");
        check_cuda(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest), "bg_tma stream");
        check_cuda(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "bg_tma ev_fork");
        check_cuda(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "bg_tma ev_join");
    }
};

inline BgTmaGraphStreams& get_bg_tma_streams() {
    static thread_local BgTmaGraphStreams s;
    s.ensure();
    return s;
}

inline int submit_batches(const mflashkv::IoBatch* d_batches, uint32_t n, cudaStream_t stream,
                          mflashkv::Operation op, CpuFinishPolicy policy) {
    if (!n) return 0;
    configure_cpu_kernels();
    if (policy == CpuFinishPolicy::DirectHbm) {
        auto& bg = get_bg_tma_streams();
        cpu_issue_kernel<CpuFinishPolicy::DirectHbm><<<n, 32, 0, stream>>>(d_batches, op);
        cudaEventRecord(bg.ev_fork, stream);
        cudaStreamWaitEvent(bg.stream, bg.ev_fork, 0);
        cpu_direct_finish_kernel<<<n, 32, 0, bg.stream>>>(d_batches);
        cudaEventRecord(bg.ev_join, bg.stream);
    } else if (policy == CpuFinishPolicy::AsyncTma) {
        auto& bg = get_bg_tma_streams();
        cpu_issue_kernel<CpuFinishPolicy::Streaming><<<n, 32, 0, stream>>>(d_batches, op);
        cudaEventRecord(bg.ev_fork, stream);
        cudaStreamWaitEvent(bg.stream, bg.ev_fork, 0);
        cpu_finish_kernel<true><<<n, kCpuFinishThreads, sizeof(CpuReadScratch), bg.stream>>>(d_batches);
        cudaEventRecord(bg.ev_join, bg.stream);
    } else if (policy == CpuFinishPolicy::Streaming) {
        cpu_issue_kernel<CpuFinishPolicy::Streaming><<<n, 32, 0, stream>>>(d_batches, op);
    } else {
        cpu_issue_kernel<CpuFinishPolicy::Batch><<<n, 32, 0, stream>>>(d_batches, op);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -EIO;
}

inline int finish_batches(const mflashkv::IoBatch* d_batches, uint32_t n, cudaStream_t stream,
                          CpuFinishPolicy policy) {
    if (!n) return 0;
    configure_cpu_kernels();
    if (policy == CpuFinishPolicy::DirectHbm || policy == CpuFinishPolicy::AsyncTma) {
        auto& bg = get_bg_tma_streams();
        cudaStreamWaitEvent(stream, bg.ev_join, 0);
    } else if (policy == CpuFinishPolicy::Streaming) {
        cpu_finish_kernel<true><<<n, kCpuFinishThreads, sizeof(CpuReadScratch), stream>>>(d_batches);
    } else {
        cpu_finish_kernel<false><<<n, kCpuFinishThreads, sizeof(CpuReadScratch), stream>>>(d_batches);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -EIO;
}

// ======================== CPU USER-SPACE POLLED NVMe / RDMA WORKER (SPDK MODEL) ========================

enum class CpuLinkTransport : uint8_t {
    LocalNvme  = 0, // Local /dev/mflashkv_target mmap NVMe SQ/CQ/BAR0
    RemoteRdma = 1, // Remote SSD over RDMA (MFlashKV ABI 6 5-MR libibverbs RC QP, GPUDirect RDMA or Host-Staged)
    Custom     = 2, // Pluggable external CPU backend hook (e.g., standard SPDK NVMe-oF RDMA)
    VfioNvme   = 3  // Pure user-space Linux vfio-pci NVMe driver (zero SPDK, zero custom kernel module)
};

// CUDA-mapped wrapper around a pure user-space vfio-pci NVMe hardware queue pair.
// Exposes the identical staging-buffer / doorbell / SQ / CQ interface as SharedNvmeLink
// without requiring mflashkv_target.ko or libspdk.
struct VfioNvmeLink {
    vfio_nvme::VfioNvmeController* ctrl = nullptr;
    vfio_nvme::VfioNvmeQueuePair qp{};
    int gpu = 0;
    uint8_t* dev_data = nullptr;
    bool cuda_registered = false;

    void open(vfio_nvme::VfioNvmeController& controller, uint16_t hw_qid, int gpu_id,
              uint32_t req_depth = MFLASHKV_DEPTH, int pref_numa = -1) {
        close();
        ctrl = &controller;
        gpu = gpu_id;
        qp = ctrl->create_io_qpair(hw_qid, req_depth, pref_numa);
        check_cuda(cudaSetDevice(gpu), "VfioNvmeLink cudaSetDevice");
        const size_t pool_bytes = size_t(qp.depth) * mflashkv::kBlockBytes;
        check_cuda(cudaHostRegister(qp.host_data, pool_bytes, cudaHostRegisterMapped),
                   "VfioNvmeLink cudaHostRegister host_data");
        cuda_registered = true;
        void* dptr = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dptr, qp.host_data, 0),
                   "VfioNvmeLink cudaHostGetDevicePointer host_data");
        dev_data = static_cast<uint8_t*>(dptr);
    }

    void close() {
        if (cuda_registered && qp.host_data) {
            cudaSetDevice(gpu);
            cudaHostUnregister(qp.host_data);
            cuda_registered = false;
        }
        dev_data = nullptr;
        if (ctrl && qp.qid != 0) {
            ctrl->delete_io_qpair(qp);
        }
        ctrl = nullptr;
    }

    ~VfioNvmeLink() {
        try { close(); } catch (...) {}
    }
};

// Optional hook for plugging standard SPDK NVMe-oF (spdk_nvme_connect) or custom storage engines
// directly into the same GPU <-> CPU CpuQueueChannel & single-core polling loop.
struct CpuCustomBackendOps {
    void* user_ctx = nullptr;
    uint64_t total_4k_blocks = 0;
    uint32_t depth = MFLASHKV_DEPTH;
    uint8_t* dev_staging_pool = nullptr;
    int gpu = 0;
    // Submit a wave of `count` blocks; return true on success.
    bool (*submit_wave)(void* user_ctx, CpuQueueChannel* ch, uint32_t count, mflashkv::Operation op,
                        CpuFinishPolicy policy) = nullptr;
    // Non-blocking poll; set ch->ready_bitmap[] as pages finish, return true when entire wave is done
    // (out_errors receives number of failed pages).
    bool (*poll_wave)(void* user_ctx, CpuQueueChannel* ch, CpuFinishPolicy policy,
                      uint32_t* out_errors, bool* out_fault) = nullptr;
};

#ifdef MFLASHKV_ENABLE_RDMA
enum class RdmaWavePhase : uint8_t {
    Idle = 0,
    WaitWriteData,    // Operation::Write: waiting for RDMA WRITE of HBM payload to remote ep.data
    WaitSqAndPollCq,  // SQ + doorbell posted; polling remote ep.cq and posting incremental RDMA data READs
    DrainDataAndCqDb  // All NVMe CQEs harvested + cqdb posted; draining remaining RDMA READs + cqdb
};

inline constexpr uint64_t kRdmaWrSqSubmit   = 1ULL;
inline constexpr uint64_t kRdmaWrCqSnapshot = 2ULL;
inline constexpr uint64_t kRdmaWrDataChunk  = 3ULL;
inline constexpr uint64_t kRdmaWrCqDoorbell = 4ULL;
inline constexpr uint64_t kRdmaWrWriteData  = 5ULL;

inline constexpr uint64_t encode_rdma_wr_id(uint64_t kind, uint32_t first, uint32_t count) {
    return (kind << 48) | (uint64_t(first) << 16) | uint64_t(count);
}
inline constexpr uint64_t rdma_wr_kind(uint64_t id)  { return id >> 48; }
inline constexpr uint32_t rdma_wr_first(uint64_t id) { return uint32_t((id >> 16) & 0xffffffffu); }
inline constexpr uint32_t rdma_wr_count(uint64_t id) { return uint32_t(id & 0xffffu); }
#endif

struct CpuSpdkLinkContext {
    CpuLinkTransport transport = CpuLinkTransport::LocalNvme;
    SharedNvmeLink* hw = nullptr;
    VfioNvmeLink* vfio = nullptr;
#ifdef MFLASHKV_ENABLE_RDMA
    RemoteRdmaLink* rdma = nullptr;
#endif
    CpuCustomBackendOps custom{};
    int gpu = 0;

    CpuQueueChannel* host_channel = nullptr;
    CpuQueueChannel* dev_channel = nullptr;
    CpuLinkDevice host_dev_link{};
    CpuLinkDevice* d_link = nullptr;
    uint64_t expected_seq = 1;

    // Active wave state on CPU (allows non-blocking multi-queue multiplexing on 1 CPU core!)
    bool wave_in_flight = false;
    uint64_t active_seq = 0;
    uint32_t wave_count = 0;
    uint32_t completed = 0;
    uint32_t errors = 0;
    uint16_t base_cid = 0;
    mflashkv::Operation active_op = mflashkv::Operation::Read;
    uint64_t t_start_ns = 0;
    uint64_t t_sq_done_ns = 0;
    uint64_t local_ready[MFLASHKV_DEPTH / 64]{};

#ifdef MFLASHKV_ENABLE_RDMA
    // Non-blocking Remote RDMA state machine per link
    RdmaWavePhase rdma_phase = RdmaWavePhase::Idle;
    uint32_t rdma_sq_outstanding = 0;
    uint32_t rdma_sq_chain_len = 0;
    uint32_t rdma_cq_chain_len = 0;
    uint32_t rdma_cq_snap_span = 0;
    uint32_t rdma_data_inflight = 0;
    uint32_t rdma_write_inflight = 0;
    bool rdma_sq_done = false;
    bool rdma_cq_inflight = false;
    bool rdma_cqdb_done = false;
    bool rdma_fault = false;
    bool rdma_used_gpudirect = false;
    uint64_t rdma_nvme_done[MFLASHKV_DEPTH / 64]{};
    uint64_t rdma_data_issued[MFLASHKV_DEPTH / 64]{};
#endif

    // DirectHbm zero-SM Hardware Copy-Engine state (used for LocalNvme DirectHbm & non-peermem Remote fallback)
    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t h2d_done_ev = nullptr;
    void* batch_dsts[MFLASHKV_DEPTH]{};
    void* batch_srcs[MFLASHKV_DEPTH]{};
    size_t batch_sizes[MFLASHKV_DEPTH]{};
    uint32_t h2d_ready = 0;
    uint32_t h2d_flushed = 0;
    bool h2d_waiting_ev = false;
    bool h2d_fault = false;

    // Cumulative CPU-side telemetry
    uint64_t total_waves = 0;
    uint64_t sum_sq_submit_ns = 0;
    uint64_t sum_nvme_complete_ns = 0;

    void init_common(int gpu_id, int numa_node, uint8_t* dev_staging_pool,
                     uint64_t total_4k_blocks, uint32_t q_depth) {
        gpu = gpu_id;
        check_cuda(cudaSetDevice(gpu), "CpuSpdkLinkContext cudaSetDevice");
        void* mem = numa_alloc_onnode(sizeof(CpuQueueChannel), numa_node);
        if (!mem) throw std::runtime_error("numa_alloc_onnode failed");
        std::memset(mem, 0, sizeof(CpuQueueChannel));
        host_channel = static_cast<CpuQueueChannel*>(mem);
        check_cuda(cudaHostRegister(host_channel, sizeof(CpuQueueChannel), cudaHostRegisterMapped),
                   "cudaHostRegister CpuQueueChannel");
        void* dptr = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dptr, host_channel, 0), "cudaHostGetDevicePointer channel");
        dev_channel = static_cast<CpuQueueChannel*>(dptr);

        int least_prio = 0, greatest_prio = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio), "getStreamPriorityRange");
        check_cuda(cudaStreamCreateWithPriority(&h2d_stream, cudaStreamNonBlocking, greatest_prio),
                   "cudaStreamCreateWithPriority h2d_stream");
        check_cuda(cudaEventCreateWithFlags(&h2d_done_ev, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags h2d_done_ev");
        for (size_t i = 0; i < MFLASHKV_DEPTH; ++i) {
            batch_sizes[i] = mflashkv::kBlockBytes;
        }

        expected_seq = 1;
        host_dev_link = {};
        host_dev_link.dev_channel = dev_channel;
        host_dev_link.dev_staging_pool = dev_staging_pool;
        host_dev_link.total_4k_blocks = total_4k_blocks;
        host_dev_link.timeout_ns = 5000000000ULL;
        host_dev_link.depth = q_depth;
        host_dev_link.next_seq = 0;

        check_cuda(cudaMalloc(&d_link, sizeof(CpuLinkDevice)), "cudaMalloc CpuLinkDevice");
        check_cuda(cudaMemcpy(d_link, &host_dev_link, sizeof(CpuLinkDevice), cudaMemcpyHostToDevice),
                   "cudaMemcpy CpuLinkDevice");
        check_cuda(cudaDeviceSynchronize());
    }

    void init(SharedNvmeLink* link, int numa_node = 1) {
        transport = CpuLinkTransport::LocalNvme;
        hw = link;
        vfio = nullptr;
#ifdef MFLASHKV_ENABLE_RDMA
        rdma = nullptr;
#endif
        init_common(link->gpu, numa_node, link->dev_data, link->total_4k_blocks, link->depth);
    }

    // Zero-SPDK, zero-custom-kernel-module local NVMe backend over Linux vfio-pci
    void init_vfio(VfioNvmeLink* link, int numa_node = -1) {
        transport = CpuLinkTransport::VfioNvme;
        hw = nullptr;
        vfio = link;
#ifdef MFLASHKV_ENABLE_RDMA
        rdma = nullptr;
#endif
        int node = (numa_node >= 0) ? numa_node : (link->ctrl ? std::max(0, link->ctrl->numa_node) : 0);
        init_common(link->gpu, node, link->dev_data, link->qp.total_4k_blocks, link->qp.depth);
    }

#ifdef MFLASHKV_ENABLE_RDMA
    void init_remote(RemoteRdmaLink* link, int numa_node = -1) {
        transport = CpuLinkTransport::RemoteRdma;
        hw = nullptr;
        vfio = nullptr;
        rdma = link;
        int node = (numa_node >= 0) ? numa_node : link->opt.numa_node;
        init_common(link->opt.gpu, node, link->dev_data, link->total_4k_blocks, link->depth);
    }
#endif

    void init_custom(const CpuCustomBackendOps& ops, int numa_node = 0) {
        transport = CpuLinkTransport::Custom;
        hw = nullptr;
        vfio = nullptr;
#ifdef MFLASHKV_ENABLE_RDMA
        rdma = nullptr;
#endif
        custom = ops;
        init_common(ops.gpu, numa_node, ops.dev_staging_pool, ops.total_4k_blocks, ops.depth);
    }

    void reset_telemetry() {
        total_waves = 0;
        sum_sq_submit_ns = 0;
        sum_nvme_complete_ns = 0;
    }

    void destroy() {
        if (host_channel || d_link || h2d_stream) cudaSetDevice(gpu);
        if (h2d_stream) {
            cudaStreamSynchronize(h2d_stream);
        }
        if (h2d_done_ev) {
            cudaEventDestroy(h2d_done_ev);
            h2d_done_ev = nullptr;
        }
        if (h2d_stream) {
            cudaStreamDestroy(h2d_stream);
            h2d_stream = nullptr;
        }
        if (d_link) {
            cudaFree(d_link);
            d_link = nullptr;
        }
        if (host_channel) {
            cudaHostUnregister(host_channel);
            numa_free(host_channel, sizeof(CpuQueueChannel));
            host_channel = nullptr;
        }
    }
};

inline uint64_t cpu_mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

inline bool flush_direct_hbm_chunk(CpuSpdkLinkContext& ctx) {
    if (ctx.h2d_ready <= ctx.h2d_flushed) return true;
    const uint32_t off = ctx.h2d_flushed;
    const size_t cnt = size_t(ctx.h2d_ready - off);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderAny;
    attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    size_t attrs_idx = 0;
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaMemcpyBatchAsync(
        ctx.batch_dsts + off, ctx.batch_srcs + off, ctx.batch_sizes,
        cnt, &attr, &attrs_idx, 1, ctx.h2d_stream);
#else
    size_t fail_idx = SIZE_MAX;
    cudaError_t err = cudaMemcpyBatchAsync(
        ctx.batch_dsts + off, ctx.batch_srcs + off, ctx.batch_sizes,
        cnt, &attr, &attrs_idx, 1, &fail_idx, ctx.h2d_stream);
#endif
    if (err != cudaSuccess) {
        ctx.h2d_fault = true;
        return false;
    }
#else
    for (size_t i = 0; i < cnt; ++i) {
        if (cudaMemcpyAsync(ctx.batch_dsts[off + i], ctx.batch_srcs[off + i],
                            mflashkv::kBlockBytes, cudaMemcpyHostToDevice, ctx.h2d_stream) != cudaSuccess) {
            ctx.h2d_fault = true;
            return false;
        }
    }
#endif
    ctx.h2d_flushed = ctx.h2d_ready;
    return true;
}

#ifdef MFLASHKV_ENABLE_RDMA
inline bool rdma_post_sq_chain(CpuSpdkLinkContext& ctx, mflashkv::Operation op) {
    auto* ch = ctx.host_channel;
    auto* rl = ctx.rdma;
    const auto& ep = rl->remote_ep;
    const uint32_t n = ctx.wave_count;
    const uint32_t depth = rl->depth;
    const uint32_t lbas_per_block = mflashkv::kBlockBytes / rl->lba_bytes;
    const uint16_t base_cid = rl->next_cid;
    const uint32_t sq_pos = rl->sq_tail;
    const uint8_t opcode = (op == mflashkv::Operation::Write) ? mflashkv::nvme::kWrite : mflashkv::nvme::kRead;

    for (uint32_t i = 0; i < n; ++i) {
        mflashkv::nvme::Command cmd{};
        mflashkv::nvme::fill_rw(cmd, opcode, mflashkv::nvme::advance_cid(base_cid, i),
                                rl->nsid, ep.data_dma[i], ch->req_blocks[i], lbas_per_block);
        rl->ctrl->sq[i] = cmd;
    }

    const uint32_t first = std::min(n, depth - sq_pos);
    const uint32_t last_slot = (sq_pos + n - 1u) % depth;
    const uint32_t new_tail = (last_slot + 1u) % depth;
    rl->ctrl->sq_db_val = new_tail;

    ibv_sge sges[4]{};
    ibv_send_wr wrs[4]{};
    uint32_t idx = 0;

    // WR 0: RDMA WRITE SQEs [0 .. first-1] -> ep.sq + sq_pos * 64
    sges[idx] = {uintptr_t(&rl->ctrl->sq[0]), first * 64u, rl->ctrl_mr->lkey};
    wrs[idx].opcode = IBV_WR_RDMA_WRITE;
    wrs[idx].sg_list = &sges[idx];
    wrs[idx].num_sge = 1;
    wrs[idx].wr.rdma.remote_addr = ep.sq.addr + uint64_t(sq_pos) * 64ULL;
    wrs[idx].wr.rdma.rkey = ep.sq.rkey;
    ++idx;

    // WR 1 (optional wrap): RDMA WRITE SQEs [first .. n-1] -> ep.sq + 0
    if (n > first) {
        sges[idx] = {uintptr_t(&rl->ctrl->sq[first]), (n - first) * 64u, rl->ctrl_mr->lkey};
        wrs[idx].opcode = IBV_WR_RDMA_WRITE;
        wrs[idx].sg_list = &sges[idx];
        wrs[idx].num_sge = 1;
        wrs[idx].wr.rdma.remote_addr = ep.sq.addr;
        wrs[idx].wr.rdma.rkey = ep.sq.rkey;
        ++idx;
    }

    // WR k: 4B PCIe ordering RDMA READ of last written SQE before ringing remote BAR0 SQ doorbell
    sges[idx] = {uintptr_t(&rl->ctrl->order_scratch), 4u, rl->ctrl_mr->lkey};
    wrs[idx].opcode = IBV_WR_RDMA_READ;
    wrs[idx].sg_list = &sges[idx];
    wrs[idx].num_sge = 1;
    wrs[idx].wr.rdma.remote_addr = ep.sq.addr + uint64_t(last_slot) * 64ULL;
    wrs[idx].wr.rdma.rkey = ep.sq.rkey;
    ++idx;

    // WR k+1: Fenced + Signaled 4B RDMA WRITE to remote NVMe BAR0 SQ doorbell
    sges[idx] = {uintptr_t(&rl->ctrl->sq_db_val), 4u, rl->ctrl_mr->lkey};
    wrs[idx].opcode = IBV_WR_RDMA_WRITE;
    wrs[idx].sg_list = &sges[idx];
    wrs[idx].num_sge = 1;
    wrs[idx].send_flags = IBV_SEND_FENCE | IBV_SEND_SIGNALED;
    wrs[idx].wr.rdma.remote_addr = ep.sqdb.addr;
    wrs[idx].wr.rdma.rkey = ep.sqdb.rkey;
    wrs[idx].wr_id = encode_rdma_wr_id(kRdmaWrSqSubmit, 0, idx + 1);
    ++idx;

    for (uint32_t i = 0; i + 1 < idx; ++i) wrs[i].next = &wrs[i + 1];
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(rl->qp, &wrs[0], &bad) != 0) {
        ctx.rdma_fault = true;
        return false;
    }

    rl->sq_tail = new_tail;
    rl->next_cid = mflashkv::nvme::advance_cid(base_cid, n);
    ctx.base_cid = base_cid;
    ctx.rdma_sq_chain_len = idx;
    ctx.rdma_sq_outstanding += idx;
    ctx.t_sq_done_ns = cpu_mono_ns();
    return true;
}

inline bool rdma_post_cq_snapshot(CpuSpdkLinkContext& ctx) {
    auto* rl = ctx.rdma;
    const auto& ep = rl->remote_ep;
    const uint32_t rem = ctx.wave_count - ctx.completed;
    if (rem == 0) return true;
    if (ctx.rdma_sq_outstanding + 2 >= kRdmaSqDepth) return false;

    // Cap each streaming CQ snapshot to 128 entries (2 KiB = two 256 KiB data chunks) to avoid
    // repeatedly RDMA-reading tens of KiB of still-empty CQ entries during physical SSD reads.
    const uint32_t span = std::min<uint32_t>(rem, 128u);
    const uint32_t first = std::min(span, rl->depth - rl->cq_head);
    ibv_sge sges[2]{};
    ibv_send_wr wrs[2]{};
    uint32_t idx = 0;

    sges[idx] = {uintptr_t(&rl->ctrl->cq[0]), first * 16u, rl->ctrl_mr->lkey};
    wrs[idx].opcode = IBV_WR_RDMA_READ;
    wrs[idx].sg_list = &sges[idx];
    wrs[idx].num_sge = 1;
    wrs[idx].wr.rdma.remote_addr = ep.cq.addr + uint64_t(rl->cq_head) * 16ULL;
    wrs[idx].wr.rdma.rkey = ep.cq.rkey;
    ++idx;

    if (span > first) {
        sges[idx] = {uintptr_t(&rl->ctrl->cq[first]), (span - first) * 16u, rl->ctrl_mr->lkey};
        wrs[idx].opcode = IBV_WR_RDMA_READ;
        wrs[idx].sg_list = &sges[idx];
        wrs[idx].num_sge = 1;
        wrs[idx].wr.rdma.remote_addr = ep.cq.addr;
        wrs[idx].wr.rdma.rkey = ep.cq.rkey;
        ++idx;
    }
    wrs[idx - 1].send_flags = IBV_SEND_SIGNALED;
    wrs[idx - 1].wr_id = encode_rdma_wr_id(kRdmaWrCqSnapshot, span, idx);
    if (idx == 2) wrs[0].next = &wrs[1];

    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(rl->qp, &wrs[0], &bad) != 0) {
        ctx.rdma_fault = true;
        return false;
    }
    ctx.rdma_cq_chain_len = idx;
    ctx.rdma_cq_snap_span = span;
    ctx.rdma_cq_inflight = true;
    ctx.rdma_sq_outstanding += idx;
    return true;
}

inline bool rdma_post_ready_data_reads(CpuSpdkLinkContext& ctx, bool direct_hbm) {
    if (ctx.active_op != mflashkv::Operation::Read) return true;
    auto* ch = ctx.host_channel;
    auto* rl = ctx.rdma;
    const auto& ep = rl->remote_ep;
    const uint32_t n = ctx.wave_count;
    const bool use_gpudirect = (direct_hbm && ctx.rdma_used_gpudirect);
    const uint32_t max_run = use_gpudirect ? rl->max_send_sge : 64u; // Up to 30 SGEs (120 KiB GPUDirect) or 256 KiB (Host-Staged)

    auto bit_is_set = [](const uint64_t* arr, uint32_t s) -> bool {
        return (arr[s >> 6] & (1ULL << (s & 63u))) != 0ULL;
    };
    auto set_bit = [](uint64_t* arr, uint32_t s) {
        arr[s >> 6] |= (1ULL << (s & 63u));
    };

    constexpr uint32_t kMaxBatchWrs = 32;
    ibv_sge sges[kMaxBatchWrs * kRdmaMaxSge];
    ibv_send_wr wrs[kMaxBatchWrs];
    uint32_t batch_wrs = 0;
    uint32_t batch_sges = 0;
    uint32_t batch_pages = 0;

    auto flush_batch = [&]() -> bool {
        if (batch_wrs == 0) return true;
        for (uint32_t b = 0; b + 1 < batch_wrs; ++b) wrs[b].next = &wrs[b + 1];
        wrs[batch_wrs - 1].next = nullptr;
        ibv_send_wr* bad = nullptr;
        if (ibv_post_send(rl->qp, &wrs[0], &bad) != 0) {
            ctx.rdma_fault = true;
            return false;
        }
        ctx.rdma_data_inflight += batch_pages;
        ctx.rdma_sq_outstanding += batch_wrs;
        batch_wrs = 0;
        batch_sges = 0;
        batch_pages = 0;
        return true;
    };

    uint32_t i = 0;
    while (i < n) {
        if (!bit_is_set(ctx.rdma_nvme_done, i) || bit_is_set(ctx.rdma_data_issued, i)) {
            ++i;
            continue;
        }
        if (ctx.rdma_sq_outstanding + batch_wrs + 4 >= kRdmaSqDepth) {
            if (!flush_batch()) return false;
            return false; // Retry on next non-blocking poll once RNIC SQ drains
        }
        const uint32_t first = i;
        uint32_t run = 0;
        while (i < n && run < max_run &&
               bit_is_set(ctx.rdma_nvme_done, i) && !bit_is_set(ctx.rdma_data_issued, i)) {
            ++i;
            ++run;
        }

        auto& wr = wrs[batch_wrs];
        std::memset(&wr, 0, sizeof(wr));
        wr.opcode = IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr_id = encode_rdma_wr_id(kRdmaWrDataChunk, first, run);
        wr.wr.rdma.remote_addr = ep.data.addr + uint64_t(first) * mflashkv::kBlockBytes;
        wr.wr.rdma.rkey = ep.data.rkey;

        if (use_gpudirect) {
            ibv_sge* cur = &sges[batch_sges];
            for (uint32_t k = 0; k < run; ++k) {
                cur[k].addr = ch->req_addrs[first + k];
                cur[k].length = mflashkv::kBlockBytes;
                cur[k].lkey = ch->req_lkeys[first + k];
            }
            wr.sg_list = cur;
            wr.num_sge = int(run);
            batch_sges += run;
        } else {
            ibv_sge* cur = &sges[batch_sges];
            cur[0].addr = uintptr_t(rl->host_data) + size_t(first) * mflashkv::kBlockBytes;
            cur[0].length = run * mflashkv::kBlockBytes;
            cur[0].lkey = rl->data_mr->lkey;
            wr.sg_list = cur;
            wr.num_sge = 1;
            batch_sges += 1;
        }

        for (uint32_t k = 0; k < run; ++k) set_bit(ctx.rdma_data_issued, first + k);
        batch_pages += run;
        batch_wrs++;
        if (batch_wrs == kMaxBatchWrs) {
            if (!flush_batch()) return false;
        }
    }
    return flush_batch();
}

inline bool rdma_all_data_issued(const CpuSpdkLinkContext& ctx) {
    if (ctx.active_op != mflashkv::Operation::Read) return true;
    const uint32_t words = (ctx.wave_count + 63u) / 64u;
    for (uint32_t w = 0; w < words; ++w) {
        if ((ctx.rdma_nvme_done[w] & ~ctx.rdma_data_issued[w]) != 0ULL) return false;
    }
    return true;
}

inline bool poll_rdma_link_once(CpuSpdkLinkContext& ctx, CpuFinishPolicy policy) {
    auto* ch = ctx.host_channel;
    auto* rl = ctx.rdma;
    const bool streaming_bitmap = (policy == CpuFinishPolicy::Streaming || policy == CpuFinishPolicy::AsyncTma);
    const bool direct_hbm = (policy == CpuFinishPolicy::DirectHbm);

    if (!ctx.wave_in_flight) {
        const uint64_t sub = __atomic_load_n(&ch->g2c.submit_seq, __ATOMIC_ACQUIRE);
        if (sub != ctx.expected_seq) return false;

        const uint64_t t0 = cpu_mono_ns();
        const uint32_t n = ch->g2c.wave_count;
        const auto op = static_cast<mflashkv::Operation>(ch->g2c.op);
        const uint32_t words = (n + 63u) / 64u;
        std::memset(ctx.local_ready, 0, words * sizeof(uint64_t));
        std::memset(ctx.rdma_nvme_done, 0, words * sizeof(uint64_t));
        std::memset(ctx.rdma_data_issued, 0, words * sizeof(uint64_t));

        ctx.wave_in_flight = true;
        ctx.active_seq = sub;
        ctx.wave_count = n;
        ctx.completed = 0;
        ctx.errors = 0;
        ctx.active_op = op;
        ctx.t_start_ns = t0;
        ctx.t_sq_done_ns = t0;
        ctx.h2d_ready = 0;
        ctx.h2d_flushed = 0;
        ctx.h2d_waiting_ev = false;
        ctx.h2d_fault = false;

        ctx.rdma_sq_done = false;
        ctx.rdma_cq_inflight = false;
        ctx.rdma_cqdb_done = false;
        ctx.rdma_fault = false;
        ctx.rdma_data_inflight = 0;
        ctx.rdma_write_inflight = 0;
        ctx.rdma_used_gpudirect = (direct_hbm && n > 0 && ch->req_lkeys[0] != 0);

        if (op == mflashkv::Operation::Write) {
            if (!ctx.rdma_used_gpudirect) {
                ctx.rdma_fault = true;
                ch->c2g.fault = 1;
                __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
                ctx.wave_in_flight = false;
                ctx.expected_seq++;
                return true;
            }
            // Post multi-SGE scatter RDMA WRITEs from GPU HBM -> remote ep.data before NVMe Write SQEs
            const auto& ep = rl->remote_ep;
            const uint32_t max_w_run = rl->max_send_sge;
            for (uint32_t first = 0; first < n; first += max_w_run) {
                const uint32_t run = std::min(max_w_run, n - first);
                ibv_sge sges[kRdmaMaxSge]{};
                for (uint32_t k = 0; k < run; ++k) {
                    sges[k].addr = ch->req_addrs[first + k];
                    sges[k].length = mflashkv::kBlockBytes;
                    sges[k].lkey = ch->req_lkeys[first + k];
                }
                ibv_send_wr wr{};
                wr.opcode = IBV_WR_RDMA_WRITE;
                wr.sg_list = sges;
                wr.num_sge = int(run);
                wr.send_flags = IBV_SEND_SIGNALED;
                wr.wr_id = encode_rdma_wr_id(kRdmaWrWriteData, first, run);
                wr.wr.rdma.remote_addr = ep.data.addr + uint64_t(first) * mflashkv::kBlockBytes;
                wr.wr.rdma.rkey = ep.data.rkey;
                ibv_send_wr* bad = nullptr;
                if (ibv_post_send(rl->qp, &wr, &bad) != 0) {
                    ctx.rdma_fault = true;
                    break;
                }
                ctx.rdma_write_inflight += run;
                ctx.rdma_sq_outstanding += 1;
            }
            ctx.rdma_phase = RdmaWavePhase::WaitWriteData;
            return true;
        }

        rdma_post_sq_chain(ctx, op);
        ctx.rdma_phase = RdmaWavePhase::WaitSqAndPollCq;
        return true;
    }

    // Fallback non-GPUDirect H2D event wait (when DirectHbm is requested without nvidia-peermem / dmabuf)
    if (ctx.h2d_waiting_ev) {
        cudaError_t q = cudaEventQuery(ctx.h2d_done_ev);
        if (q == cudaErrorNotReady) return false;
        if (q != cudaSuccess) ch->c2g.fault = 1;
        const uint64_t t_end = cpu_mono_ns();
        const uint64_t sq_ns = ctx.t_sq_done_ns - ctx.t_start_ns;
        const uint64_t tot_ns = t_end - ctx.t_start_ns;
        ch->c2g.nvme_errors = ctx.errors;
        ch->c2g.sq_submit_ns = sq_ns;
        ch->c2g.cq_complete_ns = tot_ns;
        __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
        ctx.total_waves++;
        ctx.sum_sq_submit_ns += sq_ns;
        ctx.sum_nvme_complete_ns += tot_ns;
        ctx.h2d_waiting_ev = false;
        ctx.wave_in_flight = false;
        ctx.rdma_phase = RdmaWavePhase::Idle;
        ctx.expected_seq++;
        return true;
    }

    // Drain up to 32 completed RNIC WQEs non-blockingly
    ibv_wc wcs[32];
    const int nwc = ibv_poll_cq(rl->cq, 32, wcs);
    if (nwc < 0) {
        ctx.rdma_fault = true;
    }

    bool did_work = (nwc > 0);
    bool cq_snapshot_ready = false;
    uint64_t dirty_words_mask = 0;

    for (int i = 0; i < nwc; ++i) {
        const auto& wc = wcs[i];
        const uint64_t kind = rdma_wr_kind(wc.wr_id);
        const uint32_t first = rdma_wr_first(wc.wr_id);
        const uint32_t cnt = rdma_wr_count(wc.wr_id);
        if (wc.status != IBV_WC_SUCCESS) {
            ctx.rdma_fault = true;
        }
        if (kind == kRdmaWrSqSubmit) {
            if (ctx.rdma_sq_outstanding >= cnt) ctx.rdma_sq_outstanding -= cnt; else ctx.rdma_sq_outstanding = 0;
            ctx.rdma_sq_done = true;
        } else if (kind == kRdmaWrCqSnapshot) {
            if (ctx.rdma_sq_outstanding >= cnt) ctx.rdma_sq_outstanding -= cnt; else ctx.rdma_sq_outstanding = 0;
            ctx.rdma_cq_inflight = false;
            cq_snapshot_ready = true;
        } else if (kind == kRdmaWrDataChunk) {
            if (ctx.rdma_sq_outstanding > 0) ctx.rdma_sq_outstanding -= 1;
            if (ctx.rdma_data_inflight >= cnt) ctx.rdma_data_inflight -= cnt; else ctx.rdma_data_inflight = 0;
            if (streaming_bitmap) {
                for (uint32_t s = first; s < first + cnt; ++s) {
                    const uint32_t w = s >> 6;
                    ctx.local_ready[w] |= (1ULL << (s & 63u));
                    dirty_words_mask |= (1ULL << w);
                }
            } else if (direct_hbm && !ctx.rdma_used_gpudirect) {
                for (uint32_t s = first; s < first + cnt; ++s) {
                    const uint32_t pos = ctx.h2d_ready++;
                    ctx.batch_dsts[pos] = reinterpret_cast<void*>(ch->req_addrs[s]);
                    ctx.batch_srcs[pos] = rl->host_data + size_t(s) * mflashkv::kBlockBytes;
                }
            }
        } else if (kind == kRdmaWrCqDoorbell) {
            if (ctx.rdma_sq_outstanding > 0) ctx.rdma_sq_outstanding -= 1;
            ctx.rdma_cqdb_done = true;
        } else if (kind == kRdmaWrWriteData) {
            if (ctx.rdma_sq_outstanding > 0) ctx.rdma_sq_outstanding -= 1;
            if (ctx.rdma_write_inflight >= cnt) ctx.rdma_write_inflight -= cnt; else ctx.rdma_write_inflight = 0;
        }
    }

    if (streaming_bitmap && dirty_words_mask != 0) {
        while (dirty_words_mask) {
            const uint32_t w = uint32_t(__builtin_ctzll(dirty_words_mask));
            __atomic_store_n(&ch->ready_bitmap[w], ctx.local_ready[w], __ATOMIC_RELEASE);
            dirty_words_mask &= (dirty_words_mask - 1);
        }
    }
    constexpr uint32_t kDirectHbmChunk = 128;
    if (direct_hbm && !ctx.rdma_used_gpudirect && !ctx.h2d_fault &&
        (ctx.h2d_ready - ctx.h2d_flushed) >= kDirectHbmChunk) {
        flush_direct_hbm_chunk(ctx);
    }

    if (ctx.rdma_fault) {
        ch->c2g.fault = 1;
        __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
        ctx.wave_in_flight = false;
        ctx.rdma_phase = RdmaWavePhase::Idle;
        ctx.expected_seq++;
        return true;
    }

    if (ctx.rdma_phase == RdmaWavePhase::WaitWriteData) {
        if (ctx.rdma_write_inflight == 0) {
            rdma_post_sq_chain(ctx, ctx.active_op);
            ctx.rdma_phase = RdmaWavePhase::WaitSqAndPollCq;
            return true;
        }
        return did_work;
    }

    if (ctx.rdma_phase == RdmaWavePhase::WaitSqAndPollCq) {
        if (cq_snapshot_ready) {
            const uint32_t depth = rl->depth;
            uint32_t cq_head = rl->cq_head;
            uint32_t cq_phase = rl->cq_phase;
            for (uint32_t i = 0; i < ctx.rdma_cq_snap_span && ctx.completed < ctx.wave_count; ++i) {
                const auto& cqe = rl->ctrl->cq[i];
                if ((cqe.status & 1u) != cq_phase) break;
                const uint32_t slot = mflashkv::nvme::cid_slot(cqe.cid, ctx.base_cid);
                if (slot >= ctx.wave_count) {
                    ctx.rdma_fault = true;
                    ch->c2g.fault = 1;
                    __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
                    ctx.wave_in_flight = false;
                    ctx.rdma_phase = RdmaWavePhase::Idle;
                    ctx.expected_seq++;
                    return true;
                }
                const uint16_t sc_bits = cqe.status >> 1;
                if (sc_bits != 0) {
                    ch->slot_status[slot] = sc_bits;
                    ctx.errors++;
                } else {
                    if (ctx.errors > 0) ch->slot_status[slot] = 0;
                    ctx.rdma_nvme_done[slot >> 6] |= (1ULL << (slot & 63u));
                }
                if (++cq_head == depth) {
                    cq_head = 0;
                    cq_phase ^= 1u;
                }
                ctx.completed++;
            }
            rl->cq_head = cq_head;
            rl->cq_phase = cq_phase;

            // Immediately issue RDMA READs for newly completed remote NVMe pages!
            rdma_post_ready_data_reads(ctx, direct_hbm);

            if (ctx.completed == ctx.wave_count) {
                // Ring remote NVMe BAR0 CQ doorbell (overlaps with final RDMA data READs!)
                rl->ctrl->cq_db_val = cq_head;
                ibv_sge sge{uintptr_t(&rl->ctrl->cq_db_val), 4u, rl->ctrl_mr->lkey};
                ibv_send_wr wr{};
                wr.opcode = IBV_WR_RDMA_WRITE;
                wr.sg_list = &sge;
                wr.num_sge = 1;
                wr.send_flags = IBV_SEND_SIGNALED;
                wr.wr_id = encode_rdma_wr_id(kRdmaWrCqDoorbell, 0, 1);
                wr.wr.rdma.remote_addr = rl->remote_ep.cqdb.addr;
                wr.wr.rdma.rkey = rl->remote_ep.cqdb.rkey;
                ibv_send_wr* bad = nullptr;
                if (ibv_post_send(rl->qp, &wr, &bad) != 0) {
                    ctx.rdma_fault = true;
                } else {
                    ctx.rdma_sq_outstanding += 1;
                }
                ctx.rdma_phase = RdmaWavePhase::DrainDataAndCqDb;
                return true;
            }
        }

        // Launch next remote ep.cq snapshot poll once SQ doorbell chain has completed
        if (ctx.rdma_sq_done && !ctx.rdma_cq_inflight && ctx.completed < ctx.wave_count) {
            if (rdma_post_cq_snapshot(ctx)) did_work = true;
        }
        return did_work;
    }

    if (ctx.rdma_phase == RdmaWavePhase::DrainDataAndCqDb) {
        if (!rdma_all_data_issued(ctx)) {
            rdma_post_ready_data_reads(ctx, direct_hbm);
        }
        if (ctx.rdma_sq_done && ctx.rdma_cqdb_done && ctx.rdma_data_inflight == 0 && rdma_all_data_issued(ctx)) {
            if (direct_hbm && !ctx.rdma_used_gpudirect) {
                if (!ctx.h2d_fault && ctx.h2d_ready > ctx.h2d_flushed) {
                    flush_direct_hbm_chunk(ctx);
                }
                if (!ctx.h2d_fault && ctx.h2d_flushed > 0) {
                    if (cudaEventRecord(ctx.h2d_done_ev, ctx.h2d_stream) == cudaSuccess) {
                        ctx.h2d_waiting_ev = true;
                        return true;
                    }
                    ctx.h2d_fault = true;
                }
                if (ctx.h2d_fault) ch->c2g.fault = 1;
            }

            const uint64_t t_end = cpu_mono_ns();
            const uint64_t sq_ns = ctx.t_sq_done_ns - ctx.t_start_ns;
            const uint64_t tot_ns = t_end - ctx.t_start_ns;
            ch->c2g.nvme_errors = ctx.errors;
            ch->c2g.sq_submit_ns = sq_ns;
            ch->c2g.cq_complete_ns = tot_ns;
            __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);

            ctx.total_waves++;
            ctx.sum_sq_submit_ns += sq_ns;
            ctx.sum_nvme_complete_ns += tot_ns;
            ctx.wave_in_flight = false;
            ctx.rdma_phase = RdmaWavePhase::Idle;
            ctx.expected_seq++;
            return true;
        }
    }
    return did_work;
}
#endif // MFLASHKV_ENABLE_RDMA

inline bool poll_custom_link_once(CpuSpdkLinkContext& ctx, CpuFinishPolicy policy) {
    auto* ch = ctx.host_channel;
    if (!ctx.wave_in_flight) {
        const uint64_t sub = __atomic_load_n(&ch->g2c.submit_seq, __ATOMIC_ACQUIRE);
        if (sub != ctx.expected_seq) return false;
        const uint64_t t0 = cpu_mono_ns();
        const uint32_t n = ch->g2c.wave_count;
        const auto op = static_cast<mflashkv::Operation>(ch->g2c.op);
        ctx.wave_in_flight = true;
        ctx.active_seq = sub;
        ctx.wave_count = n;
        ctx.t_start_ns = t0;
        if (!ctx.custom.submit_wave || !ctx.custom.submit_wave(ctx.custom.user_ctx, ch, n, op, policy)) {
            ch->c2g.fault = 1;
            __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
            ctx.wave_in_flight = false;
            ctx.expected_seq++;
        }
        ctx.t_sq_done_ns = cpu_mono_ns();
        return true;
    }
    uint32_t errs = 0;
    bool fault = false;
    if (ctx.custom.poll_wave && ctx.custom.poll_wave(ctx.custom.user_ctx, ch, policy, &errs, &fault)) {
        const uint64_t t_end = cpu_mono_ns();
        const uint64_t sq_ns = ctx.t_sq_done_ns - ctx.t_start_ns;
        const uint64_t tot_ns = t_end - ctx.t_start_ns;
        if (fault) ch->c2g.fault = 1;
        ch->c2g.nvme_errors = errs;
        ch->c2g.sq_submit_ns = sq_ns;
        ch->c2g.cq_complete_ns = tot_ns;
        __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
        ctx.total_waves++;
        ctx.sum_sq_submit_ns += sq_ns;
        ctx.sum_nvme_complete_ns += tot_ns;
        ctx.wave_in_flight = false;
        ctx.expected_seq++;
        return true;
    }
    return false;
}

// Unified zero-overhead non-blocking local NVMe poller shared identically by
// LocalNvme (/dev/mflashkv_target) and VfioNvme (pure user-space Linux vfio-pci).
template <typename SqTailT, typename CqHeadT, typename CqPhaseT>
inline bool poll_nvme_hw_once(
    CpuSpdkLinkContext& ctx, CpuFinishPolicy policy,
    mflashkv::nvme::Command* host_sq, mflashkv::nvme::Completion* host_cq,
    uint8_t* host_data, volatile uint32_t* host_sqdb, volatile uint32_t* host_cqdb,
    const uint64_t* data_dma, uint32_t depth, uint32_t nsid, uint32_t lba_bytes,
    SqTailT& cur_sq_tail, CqHeadT& cur_cq_head, CqPhaseT& cur_cq_phase, uint16_t& cur_next_cid) {
    auto* ch = ctx.host_channel;
    const bool streaming_bitmap = (policy == CpuFinishPolicy::Streaming || policy == CpuFinishPolicy::AsyncTma);
    const bool direct_hbm = (policy == CpuFinishPolicy::DirectHbm);

    if (!ctx.wave_in_flight) {
        const uint64_t sub = __atomic_load_n(&ch->g2c.submit_seq, __ATOMIC_ACQUIRE);
        if (sub != ctx.expected_seq) {
            return false;
        }

        const uint64_t t0 = cpu_mono_ns();
        const uint32_t n = ch->g2c.wave_count;
        const uint32_t lbas_per_block = mflashkv::kBlockBytes / lba_bytes;
        const uint16_t base_cid = cur_next_cid;
        uint32_t sq_pos = cur_sq_tail;
        const uint8_t opcode = (static_cast<mflashkv::Operation>(ch->g2c.op) == mflashkv::Operation::Write)
                                   ? mflashkv::nvme::kWrite
                                   : mflashkv::nvme::kRead;

        if (streaming_bitmap) {
            const uint32_t words = (n + 63) / 64;
            std::memset(ctx.local_ready, 0, words * sizeof(uint64_t));
        }

        // Format 64-byte NVMe SQEs in NUMA-local DRAM and ring BAR0 SQ doorbell
        // (Chunk doorbell at first 64 entries when n > 64 so SSD DMA starts immediately!)
        constexpr uint32_t kFirstDoorbellChunk = 64;
        for (uint32_t i = 0; i < n; ++i) {
            mflashkv::nvme::Command cmd{};
            mflashkv::nvme::fill_rw(cmd, opcode, mflashkv::nvme::advance_cid(base_cid, i),
                                    nsid, data_dma[i], ch->req_blocks[i], lbas_per_block);
            host_sq[sq_pos] = cmd;
            if (++sq_pos == depth) sq_pos = 0;

            if (i + 1 == kFirstDoorbellChunk && n > kFirstDoorbellChunk) {
                _mm_sfence();
                *host_sqdb = sq_pos;
            }
        }
        _mm_sfence();
        *host_sqdb = sq_pos;

        cur_sq_tail = SqTailT(sq_pos);
        cur_next_cid = mflashkv::nvme::advance_cid(base_cid, n);

        ctx.wave_in_flight = true;
        ctx.active_seq = sub;
        ctx.wave_count = n;
        ctx.completed = 0;
        ctx.errors = 0;
        ctx.base_cid = base_cid;
        ctx.t_start_ns = t0;
        ctx.t_sq_done_ns = cpu_mono_ns();
        ctx.h2d_ready = 0;
        ctx.h2d_flushed = 0;
        ctx.h2d_waiting_ev = false;
        ctx.h2d_fault = false;
        return true;
    }

    if (ctx.h2d_waiting_ev) {
        cudaError_t q = cudaEventQuery(ctx.h2d_done_ev);
        if (q == cudaErrorNotReady) {
            return false;
        }
        if (q != cudaSuccess) {
            ch->c2g.fault = 1;
        }
        const uint64_t t_end = cpu_mono_ns();
        const uint64_t sq_ns = ctx.t_sq_done_ns - ctx.t_start_ns;
        const uint64_t tot_ns = t_end - ctx.t_start_ns;
        ch->c2g.nvme_errors = ctx.errors;
        ch->c2g.sq_submit_ns = sq_ns;
        ch->c2g.cq_complete_ns = tot_ns;
        __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);

        ctx.total_waves++;
        ctx.sum_sq_submit_ns += sq_ns;
        ctx.sum_nvme_complete_ns += tot_ns;
        ctx.h2d_waiting_ev = false;
        ctx.wave_in_flight = false;
        ctx.expected_seq++;
        return true;
    }

    // Drain all ready NVMe CQEs currently in host DRAM
    uint32_t cq_head = cur_cq_head;
    uint32_t cq_phase = cur_cq_phase;
    uint32_t drained = 0;
    uint64_t dirty_words_mask = 0; // bit w set if local_ready[w] changed (32 words fits in uint64_t!)

    while (ctx.completed < ctx.wave_count) {
        const auto* cqe = &host_cq[cq_head];
        const uint16_t status = __atomic_load_n(&cqe->status, __ATOMIC_ACQUIRE);
        if ((status & 1u) != (cq_phase & 1u)) {
            break;
        }
        const uint16_t cid = cqe->cid;
        const uint32_t slot = mflashkv::nvme::cid_slot(cid, ctx.base_cid);
        if (slot >= ctx.wave_count) {
            ch->c2g.fault = 1;
            __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);
            ctx.wave_in_flight = false;
            ctx.expected_seq++;
            return true;
        }
        const uint16_t sc_bits = status >> 1;
        if (sc_bits != 0) {
            ch->slot_status[slot] = sc_bits;
            ctx.errors++;
        } else {
            if (ctx.errors > 0) ch->slot_status[slot] = 0;
            if (streaming_bitmap) {
                const uint32_t w = slot >> 6;
                ctx.local_ready[w] |= (1ULL << (slot & 63u));
                dirty_words_mask |= (1ULL << w);
            } else if (direct_hbm) {
                const uint32_t pos = ctx.h2d_ready++;
                ctx.batch_dsts[pos] = reinterpret_cast<void*>(ch->req_addrs[slot]);
                ctx.batch_srcs[pos] = host_data + size_t(slot) * mflashkv::kBlockBytes;
            }
        }
        if (++cq_head == depth) {
            cq_head = 0;
            cq_phase ^= 1u;
        }
        ctx.completed++;
        drained++;
    }

    if (drained == 0) {
        return false;
    }

    cur_cq_head = CqHeadT(cq_head);
    cur_cq_phase = CqPhaseT(cq_phase);

    if (streaming_bitmap && dirty_words_mask != 0) {
        while (dirty_words_mask) {
            const uint32_t w = uint32_t(__builtin_ctzll(dirty_words_mask));
            __atomic_store_n(&ch->ready_bitmap[w], ctx.local_ready[w], __ATOMIC_RELEASE);
            dirty_words_mask &= (dirty_words_mask - 1);
        }
    }

    // Pipeline PCIe H2D Copy-Engine DMA in 128-page (512 KiB) chunks concurrently with remaining SSD NAND reads
    constexpr uint32_t kDirectHbmChunk = 128;
    if (direct_hbm && !ctx.h2d_fault && (ctx.h2d_ready - ctx.h2d_flushed) >= kDirectHbmChunk) {
        flush_direct_hbm_chunk(ctx);
    }

    if (ctx.completed == ctx.wave_count) {
        // Return CQ slots to NVMe controller via PCIe BAR0 CQ doorbell immediately
        asm volatile("" ::: "memory");
        *host_cqdb = cq_head;

        if (direct_hbm) {
            if (!ctx.h2d_fault && ctx.h2d_ready > ctx.h2d_flushed) {
                flush_direct_hbm_chunk(ctx);
            }
            if (!ctx.h2d_fault && ctx.h2d_flushed > 0) {
                if (cudaEventRecord(ctx.h2d_done_ev, ctx.h2d_stream) == cudaSuccess) {
                    ctx.h2d_waiting_ev = true;
                    return true;
                }
                ctx.h2d_fault = true;
            }
            if (ctx.h2d_fault) {
                ch->c2g.fault = 1;
            }
        }

        const uint64_t t_end = cpu_mono_ns();
        const uint64_t sq_ns = ctx.t_sq_done_ns - ctx.t_start_ns;
        const uint64_t tot_ns = t_end - ctx.t_start_ns;
        ch->c2g.nvme_errors = ctx.errors;
        ch->c2g.sq_submit_ns = sq_ns;
        ch->c2g.cq_complete_ns = tot_ns;
        __atomic_store_n(&ch->c2g.done_seq, ctx.active_seq, __ATOMIC_RELEASE);

        ctx.total_waves++;
        ctx.sum_sq_submit_ns += sq_ns;
        ctx.sum_nvme_complete_ns += tot_ns;
        ctx.wave_in_flight = false;
        ctx.expected_seq++;
    }
    return true;
}

// Non-blocking single-step poll of one link (enables 1 single CPU core to multiplex
// 1..N Local NVMe, pure user-space vfio-pci NVMe, and Remote RDMA queues!)
inline bool poll_link_once(CpuSpdkLinkContext& ctx, CpuFinishPolicy policy) {
#ifdef MFLASHKV_ENABLE_RDMA
    if (ctx.transport == CpuLinkTransport::RemoteRdma) {
        return poll_rdma_link_once(ctx, policy);
    }
#endif
    if (ctx.transport == CpuLinkTransport::Custom) {
        return poll_custom_link_once(ctx, policy);
    }
    if (ctx.transport == CpuLinkTransport::VfioNvme) {
        auto& qp = ctx.vfio->qp;
        return poll_nvme_hw_once(ctx, policy, qp.host_sq, qp.host_cq, qp.host_data,
                                 qp.host_sqdb, qp.host_cqdb, qp.data_dma,
                                 qp.depth, qp.nsid, qp.lba_bytes,
                                 qp.sq_tail, qp.cq_head, qp.cq_phase, qp.next_cid);
    }
    auto* hw = ctx.hw;
    return poll_nvme_hw_once(ctx, policy, hw->host_sq, hw->host_cq, hw->host_data,
                             hw->host_sqdb, hw->host_cqdb, hw->data_dma,
                             hw->depth, hw->nsid, hw->lba_bytes,
                             hw->cursor.sq_tail, hw->cursor.cq_head, hw->cursor.cq_phase, hw->cursor.next_cid);
}

class CpuSpdkWorkerPool {
public:
    void start(const std::vector<CpuSpdkLinkContext*>& links, int num_workers,
               const std::vector<int>& cpu_cores, bool streaming_bitmap) {
        start(links, num_workers, cpu_cores,
              streaming_bitmap ? CpuFinishPolicy::Streaming : CpuFinishPolicy::Batch);
    }

    void start(const std::vector<CpuSpdkLinkContext*>& links, int num_workers,
               const std::vector<int>& cpu_cores, CpuFinishPolicy policy) {
        stop();
        if (links.empty()) return;
        running_.store(true, std::memory_order_release);
        const int W = std::max(1, std::min(num_workers, int(links.size())));
        threads_.reserve(W);

        for (int w = 0; w < W; ++w) {
            std::vector<CpuSpdkLinkContext*> assigned;
            for (size_t i = size_t(w); i < links.size(); i += size_t(W)) {
                assigned.push_back(links[i]);
            }
            const int core = cpu_cores[size_t(w) % cpu_cores.size()];
            threads_.emplace_back([this, assigned, core, policy]() {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                CPU_SET(core, &cpuset);
                pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                if (!assigned.empty()) {
                    cudaSetDevice(assigned[0]->gpu);
                }

                const size_t m = assigned.size();
                while (running_.load(std::memory_order_relaxed)) {
                    bool did_work = false;
                    for (size_t i = 0; i < m; ++i) {
                        did_work |= poll_link_once(*assigned[i], policy);
                    }
                    if (!did_work) {
                        _mm_pause();
                    }
                }
            });
        }
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
    }

    ~CpuSpdkWorkerPool() { stop(); }

private:
    std::atomic<bool> running_{false};
    std::vector<std::thread> threads_;
};

} // namespace seasonzeng::cpu_driver
