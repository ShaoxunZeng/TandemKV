#pragma once
// SGLang-compatible Asynchronous CPU RadixTree Cache Engine for TandemKV.
// Reuses the EXACT unmodified GPU fast-lookup kernel (hybrid_fast_plan_kernel: flat directory[] +
// slot_epoch[] + d_free_ring[]) while maintaining a full prefix RadixTree, ancestor lock_ref pinning,
// ancestor recency propagation, and leaf-first min-heap eviction on 1 background CPU core.

#include "hybrid_async_lru.cuh"
#include <algorithm>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <vector>

namespace seasonzeng::hybrid_lru {

class CpuAsyncRadixEngine {
public:
    struct RadixNode {
        int32_t parent = -1;
        int32_t first_key = -1;
        std::vector<int32_t> keys; // Contiguous 16-token (4 KiB) KV block IDs on this edge
        std::unordered_map<int32_t, int32_t> children; // first_key -> child node id
        int32_t lock_ref = 0;          // Active request / pinned-prefix reference count (SGLang lock_ref)
        int32_t unqueued_resident = 0; // Resident blocks in keys[] not currently queued in free_ring
        int32_t active_subtrees = 0;   // Number of children with holds_parent == true
        uint64_t last_access_seq = 0;  // Monotonic access tick (propagated to ancestors)
        uint64_t heap_stamp = 0;
        bool holds_parent = false;
        bool in_heap = false;
    };

    struct HeapItem {
        uint64_t access_seq;
        uint64_t stamp;
        int32_t node_id;
        bool operator>(const HeapItem& o) const {
            if (access_seq != o.access_seq) return access_seq > o.access_seq;
            return stamp > o.stamp;
        }
    };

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

        reset_tree_structures();
    }

    // Insert a request's full prefix block sequence [blocks[0] .. blocks[len-1]] into the RadixTree
    // (performing SGLang-style edge splitting when sharing a partial edge) and return the terminal node id.
    int32_t insert_prefix(const int32_t* blocks, int len) {
        std::lock_guard<std::mutex> lk(tree_mu_);
        return insert_prefix_unlocked(blocks, len, expected_log_seq_);
    }

    // SGLang RadixCache::inc_lock_ref: pins node and all its ancestors up to root.
    // Any resident slot already sitting in free_ring gets a pending epoch bump so GPU skips it in O(1).
    void inc_lock_ref(int32_t node_id) {
        std::lock_guard<std::mutex> lk(tree_mu_);
        int32_t u = node_id;
        const uint32_t pin_ep = uint32_t(expected_log_seq_ + 1ULL);
        while (u > 0) {
            nodes_[u].lock_ref++;
            for (int32_t k : nodes_[u].keys) {
                int32_t s = key_slot_[k];
                if (s >= 0 && in_free_ring_[s]) {
                    pending_pin_bumps_.push_back({s, pin_ep});
                }
            }
            update_node_state(u);
            u = nodes_[u].parent;
        }
    }

    // SGLang RadixCache::dec_lock_ref: unpins node and all its ancestors; newly unpinned leaves enter min-heap.
    void dec_lock_ref(int32_t node_id) {
        std::lock_guard<std::mutex> lk(tree_mu_);
        int32_t u = node_id;
        while (u > 0) {
            if (nodes_[u].lock_ref > 0) nodes_[u].lock_ref--;
            update_node_state(u);
            u = nodes_[u].parent;
        }
    }

    void reset_tree_only() {
        std::lock_guard<std::mutex> lk(tree_mu_);
        nodes_.clear();
        nodes_.emplace_back(); // node 0 = root
        std::fill(key_to_node_.begin(), key_to_node_.end(), 0);
        leaf_heap_ = std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>();
        heap_ticket_ = 0;
        pending_pin_bumps_.clear();
    }

    // Seed initial warm blocks into GPU HBM directory[] and populate free_ring up to target_reserve_
    // using SGLang leaf-first eviction order (after optional prefix tree registration & lock_ref pinning!).
    void seed(const int32_t* warm_keys, int seed_count) {
        stop();
        std::lock_guard<std::mutex> lk(tree_mu_);

        std::vector<int32_t> h_dir(num_keys_, -1);
        std::fill(slot_key_.begin(), slot_key_.end(), -1);
        std::fill(key_slot_.begin(), key_slot_.end(), -1);
        std::fill(in_free_ring_.begin(), in_free_ring_.end(), 0);
        std::fill(orphan_prev_.begin(), orphan_prev_.end(), -1);
        std::fill(orphan_next_.begin(), orphan_next_.end(), -1);
        std::fill(orphan_seq_.begin(), orphan_seq_.end(), 0);
        orphan_head_ = orphan_tail_ = -1;

        for (auto& nd : nodes_) {
            nd.unqueued_resident = 0;
            nd.active_subtrees = 0;
            nd.holds_parent = false;
            nd.in_heap = false;
        }
        leaf_heap_ = std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>();
        pending_pin_bumps_.clear();

        for (int s = 0; s < seed_count; ++s) {
            const int32_t k = warm_keys[s];
            h_dir[k] = s;
            slot_key_[s] = k;
            key_slot_[k] = s;
            const int32_t nid = key_to_node_[k];
            if (nid > 0) {
                nodes_[nid].unqueued_resident++;
                nodes_[nid].last_access_seq = uint64_t(num_slots_ + s + 1);
            } else {
                orphan_seq_[s] = uint64_t(s + 1);
                orphan_push_mru(s);
            }
        }
        // Recompute bottom-up tree eligibility
        for (int32_t u = int32_t(nodes_.size()) - 1; u >= 1; --u) {
            update_node_state(u);
        }

        free_write_idx_ = 0;
        prev_free_obs_ = 0;
        expected_log_seq_ = 1;

        for (int s = seed_count; s < num_slots_; ++s) {
            in_free_ring_[s] = 1;
            host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {s, -1, 0u, 0u};
            free_write_idx_++;
        }
        replenish_free_ring_unlocked(0u);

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

                __atomic_store_n(&host_ch_->c2g.log_read_seq, expected_log_seq_, __ATOMIC_RELEASE);

                {
                    std::lock_guard<std::mutex> lk(tree_mu_);
                    const uint64_t cur_seq = expected_log_seq_;

                    // 1. Reconcile slots popped from free_ring (both claimed misses and epoch-skipped rescues)
                    while (prev_free_obs_ != new_obs) {
                        const int32_t s = host_ch_->free_ring[prev_free_obs_ & (kFreeRingCap - 1)].slot;
                        in_free_ring_[s] = 0;
                        const int32_t ok = slot_key_[s];
                        if (ok >= 0 && key_slot_[ok] == s) {
                            const int32_t nid = key_to_node_[ok];
                            if (nid > 0) {
                                nodes_[nid].unqueued_resident++;
                                update_node_state(nid);
                            } else {
                                orphan_seq_[s] = cur_seq * uint64_t(max_keys_per_step_);
                                orphan_push_mru(s);
                            }
                        }
                        prev_free_obs_++;
                    }

                    // 2. Apply GPU access log to RadixTree (O(1) key->node lookup + ancestor recency refresh)
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t packed = local_buf[i];
                        const bool is_miss = (packed & 1ULL) != 0;
                        const int32_t key = int32_t((packed >> 1) & 0x7fffffffULL);
                        const int32_t slot = int32_t(packed >> 32);

                        if (is_miss) {
                            const int32_t old_k = slot_key_[slot];
                            if (old_k >= 0) {
                                const int32_t old_nid = key_to_node_[old_k];
                                if (key_slot_[old_k] == slot) {
                                    key_slot_[old_k] = -1;
                                    if (old_nid > 0) {
                                        nodes_[old_nid].unqueued_resident--;
                                        update_node_state(old_nid);
                                    } else {
                                        orphan_detach(slot);
                                    }
                                }
                            }
                            slot_key_[slot] = key;
                            key_slot_[key] = slot;
                            const int32_t nid = key_to_node_[key];
                            if (nid > 0) {
                                nodes_[nid].unqueued_resident++;
                                touch_ancestors(nid, cur_seq * uint64_t(max_keys_per_step_) + i + 1ULL);
                                update_node_state(nid);
                            } else {
                                orphan_seq_[slot] = cur_seq * uint64_t(max_keys_per_step_) + i + 1ULL;
                                orphan_push_mru(slot);
                            }
                        } else {
                            const int32_t nid = key_to_node_[key];
                            if (nid > 0) {
                                touch_ancestors(nid, cur_seq * uint64_t(max_keys_per_step_) + i + 1ULL);
                            } else if (!in_free_ring_[slot]) {
                                orphan_seq_[slot] = cur_seq * uint64_t(max_keys_per_step_) + i + 1ULL;
                                orphan_move_to_mru(slot);
                            }
                        }
                    }

                    // 3. Replenish free_ring strictly from unpinned RadixTree leaf tails (and orphans)
                    if (replenish_free_ring_unlocked(uint32_t(cur_seq))) {
                        __atomic_store_n(&host_ch_->c2g.free_write_idx, free_write_idx_, __ATOMIC_RELEASE);
                    }
                }

                const uint64_t dt = seasonzeng::cpu_driver::cpu_mono_ns() - t0;
                sum_cpu_maint_ns_.fetch_add(dt, std::memory_order_relaxed);
                measured_steps_.fetch_add(1, std::memory_order_relaxed);
                total_done_seq_.store(expected_log_seq_, std::memory_order_release);
                expected_log_seq_++;
            }
        });
    }

    // Launches the EXACT SAME unmodified 30-line GPU kernel as CpuAsyncLruEngine!
    void enqueue_gpu_plan_critical(const int32_t* d_keys, const int32_t* d_count,
                                   int32_t* d_out_slots, bool* d_out_misses,
                                   uint8_t* hbm_pool, uint32_t num_links,
                                   uint32_t* const* d_stripe_counts_ptrs,
                                   mflashkv::IoRequest* const* d_stripe_items_ptrs,
                                   uint64_t lba_mask, cudaStream_t main_stream,
                                   uint32_t hbm_lkey = 0) {
        {
            std::lock_guard<std::mutex> lk(tree_mu_);
            if (!pending_pin_bumps_.empty()) {
                for (const auto& pr : pending_pin_bumps_) {
                    check_cuda(cudaMemcpyAsync(d_slot_epoch_ + pr.first, &pr.second, sizeof(uint32_t),
                                               cudaMemcpyHostToDevice, main_stream));
                }
                pending_pin_bumps_.clear();
            }
        }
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

    void enqueue_join_async_log(cudaStream_t main_stream) {
        check_cuda(cudaEventRecord(ev_join_, log_stream_));
        check_cuda(cudaStreamWaitEvent(main_stream, ev_join_, 0));
    }

    void wait_step_reconciled(uint64_t target_seq) {
        while (total_done_seq_.load(std::memory_order_acquire) < target_seq) {
            _mm_pause();
        }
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

    size_t num_tree_nodes() const { return nodes_.size(); }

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

    ~CpuAsyncRadixEngine() { destroy(); }

private:
    void reset_tree_structures() {
        nodes_.clear();
        nodes_.emplace_back(); // 0 = root
        key_to_node_.assign(num_keys_, 0);
        key_slot_.assign(num_keys_, -1);
        slot_key_.assign(num_slots_, -1);
        in_free_ring_.assign(num_slots_, 0);
        orphan_prev_.assign(num_slots_, -1);
        orphan_next_.assign(num_slots_, -1);
        orphan_seq_.assign(num_slots_, 0);
        orphan_head_ = orphan_tail_ = -1;
        leaf_heap_ = std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>();
        heap_ticket_ = 0;
        pending_pin_bumps_.clear();
    }

    int32_t insert_prefix_unlocked(const int32_t* blocks, int len, uint64_t ts) {
        int32_t curr = 0;
        int pos = 0;
        while (pos < len) {
            const int32_t fk = blocks[pos];
            auto it = nodes_[curr].children.find(fk);
            if (it == nodes_[curr].children.end()) {
                // Create new leaf edge [pos .. len-1]
                const int32_t nid = int32_t(nodes_.size());
                nodes_.emplace_back();
                RadixNode& nd = nodes_.back();
                nd.parent = curr;
                nd.first_key = fk;
                nd.last_access_seq = ts;
                nd.keys.assign(blocks + pos, blocks + len);
                nodes_[curr].children[fk] = nid;
                int32_t res = 0;
                for (int32_t k : nd.keys) {
                    key_to_node_[k] = nid;
                    int32_t s = key_slot_[k];
                    if (s >= 0 && !in_free_ring_[s]) {
                        orphan_detach(s);
                        res++;
                    }
                }
                nd.unqueued_resident = res;
                update_node_state(nid);
                return nid;
            }
            const int32_t child_id = it->second;
            int match_len = 0;
            const int edge_len = int(nodes_[child_id].keys.size());
            while (match_len < edge_len && (pos + match_len) < len &&
                   nodes_[child_id].keys[match_len] == blocks[pos + match_len]) {
                match_len++;
            }
            if (match_len < edge_len) {
                // SGLang _split_node: split child_id into mid_id [0..match_len-1] -> child_id [match_len..edge_len-1]
                const int32_t mid_id = int32_t(nodes_.size());
                nodes_.emplace_back();
                {
                    RadixNode& mid = nodes_[mid_id];
                    RadixNode& ch = nodes_[child_id];
                    mid.parent = curr;
                    mid.first_key = ch.first_key;
                    mid.lock_ref = ch.lock_ref;
                    mid.last_access_seq = std::max(ch.last_access_seq, ts);
                    mid.keys.assign(ch.keys.begin(), ch.keys.begin() + match_len);

                    std::vector<int32_t> suffix(ch.keys.begin() + match_len, ch.keys.end());
                    ch.keys.swap(suffix);
                    ch.first_key = ch.keys[0];
                    ch.parent = mid_id;

                    int32_t mid_res = 0;
                    for (int32_t k : mid.keys) {
                        key_to_node_[k] = mid_id;
                        int32_t s = key_slot_[k];
                        if (s >= 0 && !in_free_ring_[s]) mid_res++;
                    }
                    mid.unqueued_resident = mid_res;
                    ch.unqueued_resident -= mid_res;

                    mid.children[ch.first_key] = child_id;
                    mid.active_subtrees = ch.holds_parent ? 1 : 0;
                    mid.holds_parent = (mid.lock_ref > 0) || (mid.unqueued_resident > 0) || (mid.active_subtrees > 0);
                    nodes_[curr].children[mid.first_key] = mid_id;
                    // Adjust curr.active_subtrees if holds_parent changed across split
                    if (mid.holds_parent != ch.holds_parent && curr > 0) {
                        nodes_[curr].active_subtrees += (mid.holds_parent ? 1 : -1);
                    }
                    update_node_state(child_id);
                    update_node_state(mid_id);
                }
                curr = mid_id;
                pos += match_len;
            } else {
                nodes_[child_id].last_access_seq = std::max(nodes_[child_id].last_access_seq, ts);
                curr = child_id;
                pos += edge_len;
            }
        }
        touch_ancestors(curr, ts);
        return curr;
    }

    void touch_ancestors(int32_t u, uint64_t ts) {
        while (u > 0) {
            if (nodes_[u].last_access_seq < ts) nodes_[u].last_access_seq = ts;
            u = nodes_[u].parent;
        }
    }

    void update_node_state(int32_t u) {
        while (u > 0) {
            RadixNode& nd = nodes_[u];
            const bool new_holds = (nd.lock_ref > 0) || (nd.unqueued_resident > 0) || (nd.active_subtrees > 0);
            const bool evictable_leaf = (nd.lock_ref == 0) && (nd.active_subtrees == 0) && (nd.unqueued_resident > 0);
            if (evictable_leaf && !nd.in_heap) {
                nd.in_heap = true;
                nd.heap_stamp = ++heap_ticket_;
                leaf_heap_.push({nd.last_access_seq, nd.heap_stamp, u});
            }
            if (new_holds == nd.holds_parent) break;
            nd.holds_parent = new_holds;
            const int32_t p = nd.parent;
            if (p > 0) {
                nodes_[p].active_subtrees += (new_holds ? 1 : -1);
            }
            u = p;
        }
    }

    bool replenish_free_ring_unlocked(uint32_t q_epoch) {
        bool pushed = false;
        while ((free_write_idx_ - prev_free_obs_) < target_reserve_) {
            // Lazily validate & refresh top of RadixTree leaf min-heap so timestamps compare fairly
            while (!leaf_heap_.empty()) {
                const HeapItem top = leaf_heap_.top();
                RadixNode& nd = nodes_[top.node_id];
                if (top.stamp != nd.heap_stamp) {
                    leaf_heap_.pop();
                    continue;
                }
                if (nd.lock_ref > 0 || nd.active_subtrees > 0 || nd.unqueued_resident <= 0) {
                    leaf_heap_.pop();
                    nd.in_heap = false;
                    continue;
                }
                if (top.access_seq != nd.last_access_seq) {
                    leaf_heap_.pop();
                    nd.heap_stamp = ++heap_ticket_;
                    leaf_heap_.push({nd.last_access_seq, nd.heap_stamp, top.node_id});
                    continue;
                }
                break;
            }
            if (orphan_head_ >= 0 && (leaf_heap_.empty() || orphan_seq_[orphan_head_] <= leaf_heap_.top().access_seq)) {
                const int32_t s = orphan_pop_lru();
                in_free_ring_[s] = 1;
                host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {s, slot_key_[s], q_epoch, 0u};
                free_write_idx_++;
                pushed = true;
                continue;
            }
            if (!leaf_heap_.empty()) {
                const HeapItem top = leaf_heap_.top();
                leaf_heap_.pop();
                RadixNode& nd = nodes_[top.node_id];
                nd.in_heap = false;
                // Queue blocks from tail to head so prefix blocks survive longest!
                for (int idx = int(nd.keys.size()) - 1;
                     idx >= 0 && (free_write_idx_ - prev_free_obs_) < target_reserve_;
                     --idx) {
                    const int32_t k = nd.keys[idx];
                    const int32_t s = key_slot_[k];
                    if (s >= 0 && !in_free_ring_[s]) {
                        in_free_ring_[s] = 1;
                        nd.unqueued_resident--;
                        host_ch_->free_ring[free_write_idx_ & (kFreeRingCap - 1)] = {s, k, q_epoch, 0u};
                        free_write_idx_++;
                        pushed = true;
                    }
                }
                // Update node & cascade parent into leaf_heap_ if all leaf blocks are now queued!
                update_node_state(top.node_id);
                continue;
            }
            break;
        }
        return pushed;
    }

    void orphan_push_mru(int32_t s) {
        if (orphan_prev_[s] != -1 || orphan_next_[s] != -1 || orphan_head_ == s) return;
        orphan_prev_[s] = orphan_tail_;
        orphan_next_[s] = -1;
        if (orphan_tail_ >= 0) orphan_next_[orphan_tail_] = s; else orphan_head_ = s;
        orphan_tail_ = s;
    }
    void orphan_detach(int32_t s) {
        if (orphan_prev_[s] == -1 && orphan_next_[s] == -1 && orphan_head_ != s) return;
        int32_t p = orphan_prev_[s], n = orphan_next_[s];
        if (p >= 0) orphan_next_[p] = n; else orphan_head_ = n;
        if (n >= 0) orphan_prev_[n] = p; else orphan_tail_ = p;
        orphan_prev_[s] = orphan_next_[s] = -1;
    }
    void orphan_move_to_mru(int32_t s) {
        if (orphan_tail_ == s) return;
        orphan_detach(s);
        orphan_push_mru(s);
    }
    int32_t orphan_pop_lru() {
        int32_t s = orphan_head_;
        orphan_detach(s);
        return s;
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

    mutable std::mutex tree_mu_;
    std::vector<RadixNode> nodes_;
    std::vector<int32_t> key_to_node_;
    std::vector<int32_t> key_slot_;
    std::vector<int32_t> slot_key_;
    std::vector<uint8_t> in_free_ring_;
    std::vector<int32_t> orphan_prev_, orphan_next_;
    std::vector<uint64_t> orphan_seq_;
    int32_t orphan_head_ = -1, orphan_tail_ = -1;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> leaf_heap_;
    uint64_t heap_ticket_ = 0;
    std::vector<std::pair<int32_t, uint32_t>> pending_pin_bumps_;

    uint32_t free_write_idx_ = 0;
    uint32_t prev_free_obs_ = 0;
    uint64_t expected_log_seq_ = 1;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> total_done_seq_{0};
    std::atomic<uint64_t> measured_steps_{0};
    std::atomic<uint64_t> sum_cpu_maint_ns_{0};
    std::thread worker_;
};

} // namespace seasonzeng::hybrid_lru
