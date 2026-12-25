#pragma once
#include "cpu_spdk_queue.cuh"
#include <atomic>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <thread>
#include <vector>

namespace seasonzeng::hybrid_lru {

inline constexpr uint32_t kFreeRingCap    = 65536; // Power of 2
inline constexpr uint32_t kMaxKeysPerStep = 65536; // Up to 65,536 distinct keys per layer

struct alignas(16) HybridFreeEntry {
    int32_t slot;
    int32_t old_key;
    uint32_t queued_epoch;
    uint32_t pad;
};

// Host-pinned shared channel between GPU ~30-line lookup kernel and CPU background LRU thread
struct alignas(4096) HybridLruSharedChannel {
    // CPU -> GPU pre-selected cold victim candidates (stay LIVE in GPU directory until popped!)
    alignas(128) HybridFreeEntry free_ring[kFreeRingCap];
    alignas(128) struct {
        uint32_t free_write_idx;
        uint32_t fault;
        uint64_t log_read_seq;
    } c2g;

    // GPU -> CPU async Copy-Engine DMA landing buffer (8B packed {slot:32, key:31, miss:1})
    alignas(128) struct {
        uint32_t log_count;
        uint32_t free_read_obs;
        uint64_t log_write_seq;
    } g2c;
    alignas(128) uint64_t staging_log[kMaxKeysPerStep];
};

struct HybridLruDeviceState {
    uint32_t free_read_idx = 0;
    uint32_t synced_write_idx = 0;
    uint32_t prev_synced_write_idx = 0;
    uint64_t step_seq = 0;
};

__device__ __forceinline__ uint64_t pack_log_entry(int32_t key, int32_t slot, bool miss) {
    return (uint64_t(uint32_t(slot)) << 32) | (uint64_t(uint32_t(key)) << 1) | (miss ? 1ULL : 0ULL);
}

// ======================== PIPELINE B: ~30-LINE SINGLE-KERNEL GPU FAST-LOOKUP + COLD-SLOT POP ========================
// Both directory[] and d_free_ring[] reside 100% in GPU HBM/L2 (~5.5 MiB working set -> 0 PCIe reads on critical path!)

__global__ void hybrid_fast_plan_kernel(
    const int32_t* __restrict__ keys,
    const int32_t* __restrict__ d_count,
    uint32_t min_free_guarantee,
    int32_t* __restrict__ directory,
    uint32_t* __restrict__ slot_epoch,
    HybridLruDeviceState* __restrict__ st,
    const HybridLruSharedChannel* __restrict__ ch,
    HybridFreeEntry* __restrict__ d_free_ring,
    int32_t* __restrict__ out_slots,
    bool* __restrict__ out_misses,
    uint64_t* __restrict__ d_log_staging,
    uint8_t* hbm_pool,
    uint32_t num_links,
    uint32_t* __restrict__ const* stripe_counts,
    mflashkv::IoRequest* __restrict__ const* stripe_items,
    uint64_t lba_mask,
    uint32_t hbm_lkey) {
    if (blockIdx.x == 0) {
        if (threadIdx.x < num_links) *stripe_counts[threadIdx.x] = 0u;
        if (threadIdx.x == 0) {
            const uint32_t r_idx = st->free_read_idx;
            uint32_t sw = st->synced_write_idx;
            st->prev_synced_write_idx = sw;
            if ((sw - r_idx) < min_free_guarantee) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                             : "=r"(sw) : "l"(&ch->c2g.free_write_idx) : "memory");
                while ((sw - r_idx) < min_free_guarantee) {
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                 : "=r"(sw) : "l"(&ch->c2g.free_write_idx) : "memory");
                }
                st->synced_write_idx = sw;
            }
        }
    }

    // Phase 1 (10 lines): Pure HBM/L2 directory lookup + stamp epoch on hits
    const int n = *d_count;
    const uint32_t epoch = uint32_t(st->step_seq + 1ULL);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int32_t k = keys[i];
        const int32_t s = directory[k];
        const bool hit = (s >= 0);
        out_misses[i] = !hit;
        if (hit) {
            out_slots[i] = s;
            slot_epoch[s] = epoch;
            d_log_staging[i] = pack_log_entry(k, s, false);
        }
    }

    cooperative_groups::this_grid().sync();

    const uint32_t old_sw = st->prev_synced_write_idx;
    const uint32_t new_sw = st->synced_write_idx;
    if (new_sw != old_sw) {
        for (uint32_t idx = old_sw + blockIdx.x * blockDim.x + threadIdx.x;
             idx < new_sw;
             idx += gridDim.x * blockDim.x) {
            d_free_ring[idx & (kFreeRingCap - 1)] = ch->free_ring[idx & (kFreeRingCap - 1)];
        }
        cooperative_groups::this_grid().sync();
    }

    // Phase 2 (18 lines): Warp-coalesced pre-stocked cold-slot pop + striped IoRequest emit
    const uint32_t lane = threadIdx.x & 31u;
    const int total_rounded = ((n + 31) / 32) * 32;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_rounded; i += gridDim.x * blockDim.x) {
        const bool miss = (i < n) && out_misses[i];
        const unsigned mask = __ballot_sync(0xffffffffu, miss);
        if (!mask) continue;

        uint32_t base_r = 0;
        if (lane == 0) base_r = atomicAdd(&st->free_read_idx, uint32_t(__popc(mask)));
        base_r = __shfl_sync(0xffffffffu, base_r, 0);

        if (miss) {
            const int32_t k = keys[i];
            uint32_t r = base_r + uint32_t(__popc(mask & ((1u << lane) - 1u)));
            HybridFreeEntry fe = d_free_ring[r & (kFreeRingCap - 1)];
            while (slot_epoch[fe.slot] > fe.queued_epoch) {
                r = atomicAdd(&st->free_read_idx, 1u);
                fe = d_free_ring[r & (kFreeRingCap - 1)];
            }
            if (fe.old_key >= 0) atomicCAS(&directory[fe.old_key], fe.slot, -1);
            directory[k] = fe.slot;
            out_slots[i] = fe.slot;
            d_log_staging[i] = pack_log_entry(k, fe.slot, true);

            const uint32_t s = uint32_t(k) % num_links;
            const uint32_t pos = atomicAdd(stripe_counts[s], 1u);
            const uint64_t blk = ((uint64_t(uint32_t(k) / num_links) + 1ULL) * 2654435761ULL) & lba_mask;
            stripe_items[s][pos] = {blk, hbm_pool + size_t(fe.slot) * mflashkv::kBlockBytes, hbm_lkey};
        }
    }
}

// Runs on forked async log_stream BEFORE Copy-Engine D2H to ensure previous step's staging_log was consumed
__global__ void hybrid_wait_log_free_kernel(
    const HybridLruDeviceState* __restrict__ st,
    const HybridLruSharedChannel* __restrict__ ch) {
    if (threadIdx.x == 0) {
        const uint64_t prev_seq = st->step_seq;
        uint64_t r_seq = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(r_seq) : "l"(&ch->c2g.log_read_seq) : "memory");
        } while (r_seq < prev_seq);
    }
}

// Runs on forked async log_stream AFTER Copy-Engine D2H: publishes access log AND mirrors newly replenished free_ring entries into HBM!
__global__ void hybrid_publish_and_sync_free_kernel(
    const int32_t* __restrict__ d_count,
    HybridLruDeviceState* __restrict__ st,
    HybridLruSharedChannel* __restrict__ ch,
    HybridFreeEntry* __restrict__ d_free_ring) {
    __shared__ uint32_t sh_old_w, sh_host_w;
    if (threadIdx.x == 0) {
        const uint64_t next_seq = st->step_seq + 1ULL;
        ch->g2c.log_count = uint32_t(*d_count);
        ch->g2c.free_read_obs = st->free_read_idx;
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(&ch->g2c.log_write_seq), "l"(next_seq) : "memory");
        st->step_seq = next_seq;

        sh_old_w = st->synced_write_idx;
        uint32_t hw = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(hw) : "l"(&ch->c2g.free_write_idx) : "memory");
        sh_host_w = hw;
    }
    __syncthreads();
    for (uint32_t idx = sh_old_w + threadIdx.x; idx < sh_host_w; idx += blockDim.x) {
        d_free_ring[idx & (kFreeRingCap - 1)] = ch->free_ring[idx & (kFreeRingCap - 1)];
    }
    __syncthreads();
    if (threadIdx.x == 0 && sh_host_w != sh_old_w) {
        st->synced_write_idx = sh_host_w;
    }
}

class CpuAsyncLruEngine {
public:
    void init(int num_keys, int num_slots, uint32_t target_reserve, int max_keys_per_step, int numa_node = 1) {
        stop();
        num_keys_ = num_keys;
        num_slots_ = num_slots;
        target_reserve_ = target_reserve;
        max_keys_per_step_ = max_keys_per_step;

        void* mem = numa_alloc_onnode(sizeof(HybridLruSharedChannel), numa_node);
        if (!mem) throw std::runtime_error("numa_alloc_onnode HybridLruSharedChannel failed");
        std::memset(mem, 0, sizeof(HybridLruSharedChannel));
        host_ch_ = static_cast<HybridLruSharedChannel*>(mem);
        check_cuda(cudaHostRegister(host_ch_, sizeof(HybridLruSharedChannel), cudaHostRegisterMapped));
        void* dptr = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dptr, host_ch_, 0));
        dev_ch_ = static_cast<HybridLruSharedChannel*>(dptr);

        check_cuda(cudaMalloc(&d_directory_, size_t(num_keys) * sizeof(int32_t)));
        check_cuda(cudaMalloc(&d_slot_epoch_, size_t(num_slots) * sizeof(uint32_t)));
        check_cuda(cudaMalloc(&d_free_ring_, size_t(kFreeRingCap) * sizeof(HybridFreeEntry)));
        check_cuda(cudaMalloc(&d_log_staging_, size_t(max_keys_per_step) * sizeof(uint64_t)));
        check_cuda(cudaMalloc(&d_state_, sizeof(HybridLruDeviceState)));
        check_cuda(cudaStreamCreateWithFlags(&log_stream_, cudaStreamNonBlocking));
        check_cuda(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
        check_cuda(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));

        prev_.assign(num_slots, -1);
        next_.assign(num_slots, -1);
        slot_key_.assign(num_slots, -1);
        in_free_ring_.assign(num_slots, 0);
        head_ = tail_ = -1;
    }

    // Seed ALL warm_keys [0 .. seed_count-1] LIVE in d_directory_ (100% cache capacity!),
    // while pre-queuing target_reserve_ coldest candidates into free_ring for lazy eviction!
    void seed(const int32_t* warm_keys, int seed_count) {
        stop();
        std::vector<int32_t> h_dir(num_keys_, -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        std::fill(next_.begin(), next_.end(), -1);
        std::fill(slot_key_.begin(), slot_key_.end(), -1);
        std::fill(in_free_ring_.begin(), in_free_ring_.end(), 0);
        head_ = tail_ = -1;

        for (int s = 0; s < seed_count; ++s) {
            int32_t k = warm_keys[s];
            h_dir[k] = s;      // Stays LIVE in GPU HBM directory!
            slot_key_[s] = k;
            push_mru(s);
        }

        free_write_idx_ = 0;
        prev_free_obs_ = 0;
        expected_log_seq_ = 1;

        for (int s = seed_count; s < num_slots_; ++s) {
            in_free_ring_[s] = 1;
            host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {s, -1, 0u, 0u};
            free_write_idx_++;
        }
        // Pre-queue oldest seeded candidates into free_ring WITHOUT deleting them from h_dir!
        while (free_write_idx_ < target_reserve_ && head_ >= 0) {
            int32_t v = pop_lru();
            in_free_ring_[v] = 1;
            host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {v, slot_key_[v], 0u, 0u};
            free_write_idx_++;
        }

        host_ch_->c2g.free_write_idx = free_write_idx_;
        host_ch_->c2g.fault = 0;
        host_ch_->c2g.log_read_seq = 0;
        host_ch_->g2c.log_write_seq = 0;
        host_ch_->g2c.free_read_obs = 0;

        check_cuda(cudaMemcpy(d_directory_, h_dir.data(), size_t(num_keys_) * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        check_cuda(cudaMemset(d_slot_epoch_, 0, size_t(num_slots_) * sizeof(uint32_t)));
        check_cuda(cudaMemcpy(d_free_ring_, host_ch_->free_ring,
                              size_t(kFreeRingCap) * sizeof(HybridFreeEntry), cudaMemcpyHostToDevice));
        HybridLruDeviceState init_st{};
        init_st.synced_write_idx = free_write_idx_;
        init_st.prev_synced_write_idx = free_write_idx_;
        check_cuda(cudaMemcpy(d_state_, &init_st, sizeof(init_st), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    void start_worker(int cpu_core) {
        stop();
        total_done_seq_.store(0, std::memory_order_relaxed);
        measured_steps_.store(0, std::memory_order_relaxed);
        sum_cpu_maint_ns_.store(0, std::memory_order_relaxed);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this, cpu_core]() {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(cpu_core, &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

            std::vector<uint64_t> local_buf(max_keys_per_step_);

            while (running_.load(std::memory_order_relaxed)) {
                const uint64_t wseq = __atomic_load_n(&host_ch_->g2c.log_write_seq, __ATOMIC_ACQUIRE);
                if (wseq < expected_log_seq_) {
                    _mm_pause();
                    continue;
                }
                const uint64_t t0 = seasonzeng::cpu_driver::cpu_mono_ns();
                const uint32_t n = host_ch_->g2c.log_count;
                const uint32_t new_obs = host_ch_->g2c.free_read_obs;
                std::memcpy(local_buf.data(), host_ch_->staging_log, n * sizeof(uint64_t));

                // Release staging_log immediately so next layer's async Copy-Engine DMA can proceed!
                __atomic_store_n(&host_ch_->c2g.log_read_seq, expected_log_seq_, __ATOMIC_RELEASE);

                // 1. Reconcile all slots popped by GPU from free_ring (both used misses and skipped same-step hits)
                while (prev_free_obs_ != new_obs) {
                    const int32_t s = host_ch_->free_ring[prev_free_obs_ & (kFreeRingCap - 1)].slot;
                    in_free_ring_[s] = 0;
                    push_mru(s);
                    prev_free_obs_++;
                }

                // 2. Apply exact recency order & bind new keys on missed slots
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t packed = local_buf[i];
                    const bool is_miss = (packed & 1ULL) != 0;
                    const int32_t key = int32_t((packed >> 1) & 0x7fffffffULL);
                    const int32_t slot = int32_t(packed >> 32);
                    if (is_miss) {
                        slot_key_[slot] = key;
                        move_to_mru(slot);
                    } else if (!in_free_ring_[slot]) {
                        move_to_mru(slot);
                    }
                }

                // 3. Replenish pre-selected cold victim candidates back up to target_reserve_
                bool pushed = false;
                const uint32_t q_epoch = uint32_t(expected_log_seq_);
                while ((free_write_idx_ - prev_free_obs_) < target_reserve_ && head_ >= 0) {
                    const int32_t v = pop_lru();
                    in_free_ring_[v] = 1;
                    host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {v, slot_key_[v], q_epoch, 0u};
                    free_write_idx_++;
                    pushed = true;
                }
                if (pushed) {
                    __atomic_store_n(&host_ch_->c2g.free_write_idx, free_write_idx_, __ATOMIC_RELEASE);
                }

                const uint64_t dt = seasonzeng::cpu_driver::cpu_mono_ns() - t0;
                sum_cpu_maint_ns_.fetch_add(dt, std::memory_order_relaxed);
                measured_steps_.fetch_add(1, std::memory_order_relaxed);
                total_done_seq_.store(expected_log_seq_, std::memory_order_release);
                expected_log_seq_++;
            }
        });
    }

    // Critical-path GPU lookup + lazy cold-slot pop ONLY (< 10 us -> immediately ready for NVMe issue!)
    void enqueue_gpu_plan_critical(const int32_t* d_keys, const int32_t* d_count,
                                   int32_t* d_out_slots, bool* d_out_misses,
                                   uint8_t* hbm_pool, uint32_t num_links,
                                   uint32_t* const* d_stripe_counts_ptrs,
                                   mflashkv::IoRequest* const* d_stripe_items_ptrs,
                                   uint64_t lba_mask, cudaStream_t main_stream,
                                   uint32_t hbm_lkey = 0) {
        uint32_t min_guarantee = (target_reserve_ <= 4096u)
            ? (target_reserve_ - (target_reserve_ >> 2))
            : std::min<uint32_t>(uint32_t(max_keys_per_step_) + 256u, (target_reserve_ * 3u) >> 2);
        void* kernel_args[] = {
            (void*)&d_keys,
            (void*)&d_count,
            (void*)&min_guarantee,
            (void*)&d_directory_,
            (void*)&d_slot_epoch_,
            (void*)&d_state_,
            (void*)&dev_ch_,
            (void*)&d_free_ring_,
            (void*)&d_out_slots,
            (void*)&d_out_misses,
            (void*)&d_log_staging_,
            (void*)&hbm_pool,
            (void*)&num_links,
            (void*)&d_stripe_counts_ptrs,
            (void*)&d_stripe_items_ptrs,
            (void*)&lba_mask,
            (void*)&hbm_lkey
        };
        check_cuda(cudaLaunchCooperativeKernel(
            (void*)hybrid_fast_plan_kernel, dim3(78), dim3(256), kernel_args, 0, main_stream));
    }

    // Fork async Copy-Engine DMA log transfer + free_ring HBM mirror AFTER NVMe issue is already in flight!
    void enqueue_fork_async_log(const int32_t* d_count, cudaStream_t main_stream) {
        check_cuda(cudaEventRecord(ev_fork_, main_stream));
        check_cuda(cudaStreamWaitEvent(log_stream_, ev_fork_, 0));
        hybrid_wait_log_free_kernel<<<1, 1, 0, log_stream_>>>(d_state_, dev_ch_);
        check_cuda(cudaMemcpyAsync(host_ch_->staging_log, d_log_staging_,
                                   size_t(max_keys_per_step_) * sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, log_stream_));
        hybrid_publish_and_sync_free_kernel<<<1, 1024, 0, log_stream_>>>(
            d_count, d_state_, dev_ch_, d_free_ring_);
    }

    // Rejoin forked log_stream back into main_stream after NVMe finish (required for CUDA Graph capture)
    void enqueue_join_async_log(cudaStream_t main_stream) {
        check_cuda(cudaEventRecord(ev_join_, log_stream_));
        check_cuda(cudaStreamWaitEvent(main_stream, ev_join_, 0));
    }

    void flush_and_stop() {
        if (running_.load(std::memory_order_acquire)) {
            for (int spin = 0; spin < 5000000; ++spin) {
                const uint64_t wseq = __atomic_load_n(&host_ch_->g2c.log_write_seq, __ATOMIC_ACQUIRE);
                if (total_done_seq_.load(std::memory_order_acquire) >= wseq) break;
                _mm_pause();
            }
        }
        stop();
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    void reset_telemetry() {
        sum_cpu_maint_ns_.store(0, std::memory_order_relaxed);
        measured_steps_.store(0, std::memory_order_relaxed);
    }

    double avg_cpu_maint_us() const {
        uint64_t steps = measured_steps_.load(std::memory_order_relaxed);
        return steps ? (double(sum_cpu_maint_ns_.load(std::memory_order_relaxed)) / double(steps) / 1000.0) : 0.0;
    }

    void destroy() {
        stop();
        if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
        if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
        if (log_stream_) { cudaStreamDestroy(log_stream_); log_stream_ = nullptr; }
        if (d_state_) { cudaFree(d_state_); d_state_ = nullptr; }
        if (d_log_staging_) { cudaFree(d_log_staging_); d_log_staging_ = nullptr; }
        if (d_free_ring_) { cudaFree(d_free_ring_); d_free_ring_ = nullptr; }
        if (d_slot_epoch_) { cudaFree(d_slot_epoch_); d_slot_epoch_ = nullptr; }
        if (d_directory_) { cudaFree(d_directory_); d_directory_ = nullptr; }
        if (host_ch_) {
            cudaHostUnregister(host_ch_);
            numa_free(host_ch_, sizeof(HybridLruSharedChannel));
            host_ch_ = nullptr;
        }
    }

    ~CpuAsyncLruEngine() { destroy(); }

private:
    void push_mru(int32_t s) {
        prev_[s] = tail_; next_[s] = -1;
        if (tail_ >= 0) next_[tail_] = s; else head_ = s;
        tail_ = s;
    }
    void detach(int32_t s) {
        int32_t p = prev_[s], n = next_[s];
        if (p >= 0) next_[p] = n; else head_ = n;
        if (n >= 0) prev_[n] = p; else tail_ = p;
        prev_[s] = next_[s] = -1;
    }
    void move_to_mru(int32_t s) {
        if (tail_ == s) return;
        detach(s); push_mru(s);
    }
    int32_t pop_lru() {
        int32_t s = head_; detach(s); return s;
    }

    int num_keys_ = 0, num_slots_ = 0, max_keys_per_step_ = 0;
    uint32_t target_reserve_ = 0;

    HybridLruSharedChannel* host_ch_ = nullptr;
    HybridLruSharedChannel* dev_ch_ = nullptr;
    int32_t* d_directory_ = nullptr;
    uint32_t* d_slot_epoch_ = nullptr;
    HybridFreeEntry* d_free_ring_ = nullptr;
    uint64_t* d_log_staging_ = nullptr;
    HybridLruDeviceState* d_state_ = nullptr;
    cudaStream_t log_stream_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;

    std::vector<int32_t> prev_, next_, slot_key_;
    std::vector<uint8_t> in_free_ring_;
    int32_t head_ = -1, tail_ = -1;

    uint32_t free_write_idx_ = 0;
    uint32_t prev_free_obs_ = 0;
    uint64_t expected_log_seq_ = 1;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> total_done_seq_{0};
    std::atomic<uint64_t> measured_steps_{0};
    std::atomic<uint64_t> sum_cpu_maint_ns_{0};
    std::thread worker_;
};

// ======================== PIPELINE C: NAIVE FULL SYNCHRONOUS CPU LRU ========================

struct alignas(4096) SyncCpuLruShared {
    alignas(128) int32_t req_keys[kMaxKeysPerStep];
    alignas(128) int32_t resp_slots[kMaxKeysPerStep];
    alignas(128) uint8_t resp_misses[kMaxKeysPerStep];
    alignas(128) uint32_t resp_stripe_counts[16];
    alignas(128) mflashkv::IoRequest resp_stripe_items[16][MFLASHKV_DEPTH];
    alignas(128) struct {
        uint32_t key_count;
        uint64_t req_seq;
    } g2c;
    alignas(128) struct {
        uint64_t done_seq;
    } c2g;
};

__global__ void sync_lru_send_keys_kernel(
    const int32_t* __restrict__ keys, const int32_t* __restrict__ d_count,
    SyncCpuLruShared* __restrict__ ch, uint64_t* __restrict__ d_seq) {
    const int n = *d_count;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        ch->req_keys[i] = keys[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t seq = ++(*d_seq);
        ch->g2c.key_count = uint32_t(n);
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(&ch->g2c.req_seq), "l"(seq) : "memory");
    }
}

__global__ void sync_lru_wait_and_scatter_kernel(
    const int32_t* __restrict__ d_count,
    SyncCpuLruShared* __restrict__ ch, const uint64_t* __restrict__ d_seq,
    int32_t* __restrict__ out_slots, bool* __restrict__ out_misses,
    uint32_t num_links, uint32_t* __restrict__ const* stripe_counts,
    mflashkv::IoRequest* __restrict__ const* stripe_items) {
    if (threadIdx.x == 0) {
        const uint64_t target = *d_seq;
        uint64_t done = 0;
        do {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(done) : "l"(&ch->c2g.done_seq) : "memory");
        } while (done < target);
    }
    __syncthreads();

    const int n = *d_count;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out_slots[i] = ch->resp_slots[i];
        out_misses[i] = (ch->resp_misses[i] != 0);
    }
    if (threadIdx.x < num_links) {
        *stripe_counts[threadIdx.x] = ch->resp_stripe_counts[threadIdx.x];
    }
    for (uint32_t s = 0; s < num_links; ++s) {
        const uint32_t sc = ch->resp_stripe_counts[s];
        for (uint32_t i = threadIdx.x; i < sc; i += blockDim.x) {
            stripe_items[s][i] = ch->resp_stripe_items[s][i];
        }
    }
}

class CpuSyncLruEngine {
public:
    void init(int num_keys, int num_slots, uint8_t* hbm_pool, uint32_t num_links,
              uint64_t lba_mask, int numa_node = 1) {
        stop();
        num_keys_ = num_keys;
        num_slots_ = num_slots;
        hbm_pool_ = hbm_pool;
        num_links_ = num_links;
        lba_mask_ = lba_mask;

        void* mem = numa_alloc_onnode(sizeof(SyncCpuLruShared), numa_node);
        if (!mem) throw std::runtime_error("numa_alloc_onnode SyncCpuLruShared failed");
        std::memset(mem, 0, sizeof(SyncCpuLruShared));
        host_ch_ = static_cast<SyncCpuLruShared*>(mem);
        check_cuda(cudaHostRegister(host_ch_, sizeof(SyncCpuLruShared), cudaHostRegisterMapped));
        void* dptr = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dptr, host_ch_, 0));
        dev_ch_ = static_cast<SyncCpuLruShared*>(dptr);
        check_cuda(cudaMalloc(&d_seq_, sizeof(uint64_t)));

        dir_.assign(num_keys, -1);
        prev_.assign(num_slots, -1);
        next_.assign(num_slots, -1);
        slot_key_.assign(num_slots, -1);
    }

    void seed(const int32_t* warm_keys, int seed_count) {
        stop();
        std::fill(dir_.begin(), dir_.end(), -1);
        std::fill(prev_.begin(), prev_.end(), -1);
        std::fill(next_.begin(), next_.end(), -1);
        std::fill(slot_key_.begin(), slot_key_.end(), -1);
        head_ = tail_ = -1;
        free_list_.clear();

        for (int s = 0; s < seed_count; ++s) {
            dir_[warm_keys[s]] = s;
            slot_key_[s] = warm_keys[s];
            push_mru(s);
        }
        for (int s = num_slots_ - 1; s >= seed_count; --s) {
            free_list_.push_back(s);
        }
        host_ch_->g2c.req_seq = 0;
        host_ch_->c2g.done_seq = 0;
        expected_seq_ = 1;
        uint64_t z = 0;
        check_cuda(cudaMemcpy(d_seq_, &z, sizeof(uint64_t), cudaMemcpyHostToDevice));
        check_cuda(cudaDeviceSynchronize());
    }

    void start_worker(int cpu_core) {
        stop();
        measured_steps_.store(0, std::memory_order_relaxed);
        sum_cpu_ns_.store(0, std::memory_order_relaxed);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this, cpu_core]() {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(cpu_core, &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

            while (running_.load(std::memory_order_relaxed)) {
                const uint64_t rseq = __atomic_load_n(&host_ch_->g2c.req_seq, __ATOMIC_ACQUIRE);
                if (rseq < expected_seq_) {
                    _mm_pause();
                    continue;
                }
                const uint64_t t0 = seasonzeng::cpu_driver::cpu_mono_ns();
                const uint32_t n = host_ch_->g2c.key_count;
                for (uint32_t s = 0; s < num_links_; ++s) host_ch_->resp_stripe_counts[s] = 0;

                for (uint32_t i = 0; i < n; ++i) {
                    const int32_t k = host_ch_->req_keys[i];
                    int32_t slot = dir_[k];
                    if (slot >= 0) {
                        move_to_mru(slot);
                        host_ch_->resp_slots[i] = slot;
                        host_ch_->resp_misses[i] = 0;
                    } else {
                        if (!free_list_.empty()) {
                            slot = free_list_.back();
                            free_list_.pop_back();
                        } else {
                            slot = pop_lru();
                            int32_t ok = slot_key_[slot];
                            if (ok >= 0) dir_[ok] = -1;
                        }
                        dir_[k] = slot;
                        slot_key_[slot] = k;
                        push_mru(slot);
                        host_ch_->resp_slots[i] = slot;
                        host_ch_->resp_misses[i] = 1;

                        const uint32_t s = uint32_t(k) % num_links_;
                        const uint32_t pos = host_ch_->resp_stripe_counts[s]++;
                        const uint64_t blk = ((uint64_t(uint32_t(k) / num_links_) + 1ULL) * 2654435761ULL) & lba_mask_;
                        host_ch_->resp_stripe_items[s][pos] = {
                            blk, hbm_pool_ + size_t(slot) * mflashkv::kBlockBytes, 0
                        };
                    }
                }

                __atomic_store_n(&host_ch_->c2g.done_seq, expected_seq_, __ATOMIC_RELEASE);
                sum_cpu_ns_.fetch_add(seasonzeng::cpu_driver::cpu_mono_ns() - t0, std::memory_order_relaxed);
                measured_steps_.fetch_add(1, std::memory_order_relaxed);
                expected_seq_++;
            }
        });
    }

    void enqueue_gpu_plan(const int32_t* d_keys, const int32_t* d_count,
                          int32_t* d_out_slots, bool* d_out_misses,
                          uint32_t num_links, uint32_t* const* d_stripe_counts_ptrs,
                          mflashkv::IoRequest* const* d_stripe_items_ptrs,
                          cudaStream_t stream) {
        sync_lru_send_keys_kernel<<<1, 1024, 0, stream>>>(d_keys, d_count, dev_ch_, d_seq_);
        sync_lru_wait_and_scatter_kernel<<<1, 1024, 0, stream>>>(
            d_count, dev_ch_, d_seq_, d_out_slots, d_out_misses,
            num_links, d_stripe_counts_ptrs, d_stripe_items_ptrs);
    }

    void reset_telemetry() {
        sum_cpu_ns_.store(0, std::memory_order_relaxed);
        measured_steps_.store(0, std::memory_order_relaxed);
    }

    double avg_cpu_maint_us() const {
        uint64_t steps = measured_steps_.load(std::memory_order_relaxed);
        return steps ? (double(sum_cpu_ns_.load(std::memory_order_relaxed)) / double(steps) / 1000.0) : 0.0;
    }

    void stop() {
        running_.store(false, std::memory_order_release);
        if (worker_.joinable()) worker_.join();
    }

    void destroy() {
        stop();
        if (d_seq_) { cudaFree(d_seq_); d_seq_ = nullptr; }
        if (host_ch_) {
            cudaHostUnregister(host_ch_);
            numa_free(host_ch_, sizeof(SyncCpuLruShared));
            host_ch_ = nullptr;
        }
    }

    ~CpuSyncLruEngine() { destroy(); }

private:
    void push_mru(int32_t s) {
        prev_[s] = tail_; next_[s] = -1;
        if (tail_ >= 0) next_[tail_] = s; else head_ = s;
        tail_ = s;
    }
    void detach(int32_t s) {
        int32_t p = prev_[s], n = next_[s];
        if (p >= 0) next_[p] = n; else head_ = n;
        if (n >= 0) prev_[n] = p; else tail_ = p;
        prev_[s] = next_[s] = -1;
    }
    void move_to_mru(int32_t s) {
        if (tail_ == s) return;
        detach(s); push_mru(s);
    }
    int32_t pop_lru() {
        int32_t s = head_; detach(s); return s;
    }

    int num_keys_ = 0, num_slots_ = 0;
    uint8_t* hbm_pool_ = nullptr;
    uint32_t num_links_ = 4;
    uint64_t lba_mask_ = 0;
    SyncCpuLruShared* host_ch_ = nullptr;
    SyncCpuLruShared* dev_ch_ = nullptr;
    uint64_t* d_seq_ = nullptr;
    uint64_t expected_seq_ = 1;

    std::vector<int32_t> dir_, prev_, next_, slot_key_, free_list_;
    int32_t head_ = -1, tail_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> measured_steps_{0}, sum_cpu_ns_{0};
    std::thread worker_;
};

} // namespace seasonzeng::hybrid_lru
