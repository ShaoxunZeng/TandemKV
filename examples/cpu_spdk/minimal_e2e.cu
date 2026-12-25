// Minimal end-to-end example showing how an LLM inference engine (e.g. SGLang / vLLM / Pika)
// captures [~35-line GPU Fast Lookup -> CPU SPDK NVMe Issue -> Layer Compute || Async LRU Log -> Finish TMA]
// inside a single CUDA Graph without any GPU-side NVMe driver or GPU-side LRU linked list.
//
// Usage:
//   ./build/cpu-spdk/sm_90/d2048/minimal_e2e /tmp/mflashkv_qid.sock
//   ./build/cpu-spdk/sm_90/d2048/minimal_e2e direct:0:9,1:9

#include "mflashkv/cpu_spdk.hpp"
#include "mflashkv/hybrid_lru.hpp"
#include <cstdio>
#include <numeric>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::cpu_spdk;
using namespace mflashkv::hybrid_lru;

__global__ void mock_intermediate_layer_kernel(int cycles) {
    clock_t t0 = clock64();
    while (clock64() - t0 < cycles) {}
}

int main(int argc, char** argv) {
    const char* uri = argc > 1 ? argv[1] : "/tmp/mflashkv_qid.sock";
    const int gpu_id = argc > 2 ? std::atoi(argv[2]) : 4;
    const int numa_node = 1, num_links = 2, spdk_core = 56, lru_core = 58;
    const int num_keys = 131072, num_slots = 16384, keys_per_step = 2400;

    seasonzeng::check_cuda(cudaSetDevice(gpu_id));
    cudaStream_t stream;
    seasonzeng::check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // 1. Open NVMe endpoints and launch 1-core CPU SPDK poller
    std::vector<SharedNvmeLink> links(num_links);
    std::vector<CpuSpdkLinkContext> spdk_ctxs(num_links);
    std::vector<CpuSpdkLinkContext*> spdk_ptrs;
    for (int k = 0; k < num_links; ++k) {
        links[k].open(uri, uint32_t(k), gpu_id);
        spdk_ctxs[k].init(&links[k], numa_node);
        spdk_ptrs.push_back(&spdk_ctxs[k]);
    }
    CpuSpdkWorkerPool spdk_pool;
    spdk_pool.start(spdk_ptrs, 1, {spdk_core}, /*streaming=*/true);

    // 2. Initialize ~35-line GPU fast lookup + CPU async LRU eviction worker
    CpuAsyncLruEngine lru;
    lru.init(num_keys, num_slots, /*target_reserve=*/4096, keys_per_step, numa_node);
    std::vector<int32_t> seed_keys(num_slots);
    std::iota(seed_keys.begin(), seed_keys.end(), 0);
    lru.seed(seed_keys.data(), num_slots);
    lru.start_worker(lru_core);

    // 3. Allocate HBM KV slot pool & striped IoBatch descriptors
    uint8_t* d_hbm_pool = nullptr;
    int32_t *d_keys = nullptr, *d_count = nullptr, *d_slots = nullptr;
    bool* d_misses = nullptr;
    seasonzeng::check_cuda(cudaMalloc(&d_hbm_pool, size_t(num_slots) * kBlockBytes));
    seasonzeng::check_cuda(cudaMalloc(&d_keys, keys_per_step * sizeof(int32_t)));
    seasonzeng::check_cuda(cudaMalloc(&d_count, sizeof(int32_t)));
    seasonzeng::check_cuda(cudaMemcpy(d_count, &keys_per_step, sizeof(int32_t), cudaMemcpyHostToDevice));
    seasonzeng::check_cuda(cudaMalloc(&d_slots, keys_per_step * sizeof(int32_t)));
    seasonzeng::check_cuda(cudaMalloc(&d_misses, keys_per_step * sizeof(bool)));

    std::vector<IoRequest*> d_items(num_links);
    std::vector<uint32_t*> d_scounts(num_links);
    std::vector<IoStatus*> d_status(num_links);
    std::vector<IoBatch> h_batches(num_links);
    for (int k = 0; k < num_links; ++k) {
        seasonzeng::check_cuda(cudaMalloc(&d_items[k], MFLASHKV_DEPTH * sizeof(IoRequest)));
        seasonzeng::check_cuda(cudaMalloc(&d_scounts[k], sizeof(uint32_t)));
        seasonzeng::check_cuda(cudaMalloc(&d_status[k], MFLASHKV_DEPTH * sizeof(IoStatus)));
        h_batches[k] = {spdk_ctxs[k].d_link, {d_items[k], d_scounts[k], MFLASHKV_DEPTH - 1}, d_status[k]};
    }
    IoRequest** d_items_ptrs = nullptr;
    uint32_t** d_scounts_ptrs = nullptr;
    IoBatch* d_batches = nullptr;
    seasonzeng::check_cuda(cudaMalloc(&d_items_ptrs, num_links * sizeof(IoRequest*)));
    seasonzeng::check_cuda(cudaMalloc(&d_scounts_ptrs, num_links * sizeof(uint32_t*)));
    seasonzeng::check_cuda(cudaMalloc(&d_batches, num_links * sizeof(IoBatch)));
    seasonzeng::check_cuda(cudaMemcpy(d_items_ptrs, d_items.data(), num_links * sizeof(IoRequest*), cudaMemcpyHostToDevice));
    seasonzeng::check_cuda(cudaMemcpy(d_scounts_ptrs, d_scounts.data(), num_links * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    seasonzeng::check_cuda(cudaMemcpy(d_batches, h_batches.data(), num_links * sizeof(IoBatch), cudaMemcpyHostToDevice));

    // 4. Capture the entire lookahead layer step into ONE CUDA Graph!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    seasonzeng::check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    lru.enqueue_gpu_plan_critical(d_keys, d_count, d_slots, d_misses, d_hbm_pool,
                                  num_links, d_scounts_ptrs, d_items_ptrs, (1ULL << 20) - 1, stream);
    submit_batches(d_batches, num_links, stream, Operation::Read, CpuFinishPolicy::Streaming);
    lru.enqueue_fork_async_log(d_count, stream);
    mock_intermediate_layer_kernel<<<1, 32, 0, stream>>>(500000); // Overlaps SSD DMA + CQE harvest + CPU LRU!
    finish_batches(d_batches, num_links, stream, CpuFinishPolicy::Streaming);
    lru.enqueue_join_async_log(stream);
    seasonzeng::check_cuda(cudaStreamEndCapture(stream, &graph));
    seasonzeng::check_cuda(cudaGraphInstantiate(&exec, graph, 0));

    // 5. Replay captured CUDA Graph across 10 decode steps
    std::vector<int32_t> h_keys(keys_per_step);
    for (int step = 0; step < 10; ++step) {
        for (int i = 0; i < keys_per_step; ++i) {
            h_keys[i] = (i < 2200) ? (num_slots - keys_per_step + i) : (num_slots + step * 200 + (i - 2200));
        }
        seasonzeng::check_cuda(cudaMemcpyAsync(d_keys, h_keys.data(), keys_per_step * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        seasonzeng::check_cuda(cudaGraphLaunch(exec, stream));
        seasonzeng::check_cuda(cudaStreamSynchronize(stream));
    }
    std::printf("[minimal_e2e] 10 CUDA Graph steps succeeded! Avg async CPU LRU time: %.2f us\n", lru.avg_cpu_maint_us());

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    spdk_pool.stop();
    lru.flush_and_stop();
    for (int k = 0; k < num_links; ++k) {
        links[k].checkpoint_cursor();
        spdk_ctxs[k].destroy();
        links[k].close(false);
    }
    return 0;
}
