.DEFAULT_GOAL := help

CUDA  ?= $(firstword $(wildcard /usr/local/cuda /usr/local/cuda-12.* /usr/local/cuda-*))
ARCH  ?= sm_90
DEPTH ?= 2048
CXX   ?= g++
NVCC  := $(CUDA)/bin/nvcc

DOCA  ?= /opt/mellanox/doca
HAVE_IBVERBS := $(shell test -f /usr/include/infiniband/verbs.h && echo 1 || echo 0)
HAVE_DOCA    := $(shell test -d $(DOCA)/include && echo 1 || echo 0)
HAVE_NCCL    := $(shell test -f /usr/include/nccl.h -o -f $(CUDA)/include/nccl.h && echo 1 || echo 0)
RDMA  ?= $(HAVE_IBVERBS)

BIN_DIR        := build/bin
CUDA_LOCAL_LIB := build/cuda-local/$(ARCH)/d$(DEPTH)/libmflashkv_cuda.a
CUDA_DOCA_LIB  := build/cuda/$(ARCH)/d$(DEPTH)/libmflashkv_cuda.a
LRU_CUDA_LIB   := build/lru/cuda/$(ARCH)/libmflashkv_lru_cuda.a
CPU_SPDK_LIB   := build/cpu-spdk/$(ARCH)/d$(DEPTH)/libtandemkv.a

NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) \
           -DMFLASHKV_IO_DEPTH=$(DEPTH) -DMFLASHKV_CUDA_LOCAL_ONLY \
           -Iinclude -Ilru/include -Itools -Isrc/cpu_spdk -ccbin $(CXX)
CPU_LDLIBS := -lnuma -lpthread
ifeq ($(RDMA),1)
NVFLAGS    += -DMFLASHKV_ENABLE_RDMA
CPU_LDLIBS += -libverbs -L$(CUDA)/lib64/stubs -lcuda
endif

LOCAL_PAPER_BINS := \
	$(BIN_DIR)/verify_sha256 \
	$(BIN_DIR)/sec3_local_breakdown_bench \
	$(BIN_DIR)/fig8_multistream_e2e_bench \
	$(BIN_DIR)/fig8_radix_nvme_bench \
	$(BIN_DIR)/radix_sglang_bench \
	$(BIN_DIR)/ab_bench \
	$(BIN_DIR)/lru_nvme_e2e_bench

RDMA_VERBS_BINS := $(if $(filter 1,$(RDMA)),$(BIN_DIR)/rdma_target)
DOCA_PAPER_BINS := $(if $(filter 1,$(HAVE_DOCA)),$(BIN_DIR)/sec3_remote_breakdown_bench $(BIN_DIR)/fig8_rdma_multistream_bench)
NCCL_PAPER_BINS := $(if $(filter 1,$(HAVE_NCCL)),$(BIN_DIR)/moe_alltoall_bench)

.PHONY: help all bench paper-bench doca-bench cpu cuda-local cuda-doca lru-cuda tools vfio rdma reproduce plots paper traces target target-hbm clean

help:
	@echo "TandemKV build & paper reproduction targets:"
	@echo "  make all             Build TandemKV SDK, MFlashKV baselines, host/RDMA tools, and all paper benchmarks"
	@echo "                       (auto-enables libibverbs RDMA=$(RDMA), Mellanox DOCA=$(HAVE_DOCA), NCCL=$(HAVE_NCCL))"
	@echo "  make tools           Build pure-C++ host queue & zero-SPDK vfio-pci NVMe tools (query_queues, qid_daemon, vfio_nvme_probe)"
	@echo "  make rdma            Build user-space real physical NVMe RoCEv2 RDMA storage target (rdma_target)"
	@echo "  make reproduce       Run full hardware benchmark suite (scripts/reproduce_paper.sh)"
	@echo "  make plots           Verify all paper metrics from CSVs & render all performance figures (results/plots/)"
	@echo "  make paper           Compile paper/TandemKV.pdf from LaTeX sources"
	@echo "  make traces          Re-download public Mooncake & Qwen-Bailian KV-cache traces"
	@echo "  make target          Build Linux kernel module target/mflashkv_target.ko for shared-QID A/B benchmarking"
	@echo "  make clean           Remove build/ artifacts"

all: paper-bench

paper-bench: cpu tools $(LOCAL_PAPER_BINS) $(RDMA_VERBS_BINS) $(DOCA_PAPER_BINS) $(NCCL_PAPER_BINS)

bench: paper-bench

doca-bench: $(BIN_DIR)/sec3_remote_breakdown_bench $(BIN_DIR)/fig8_rdma_multistream_bench

cpu: cuda-local
	$(MAKE) -C src/cpu_spdk CUDA="$(CUDA)" ARCH="$(ARCH)" DEPTH="$(DEPTH)" CXX="$(CXX)" RDMA="$(RDMA)"

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 CUDA="$(CUDA)" ARCH="$(ARCH)" DEPTH="$(DEPTH)" CXX="$(CXX)"

cuda-doca:
	$(MAKE) -C src/cuda CUDA="$(CUDA)" DOCA="$(DOCA)" ARCH="$(ARCH)" DEPTH="$(DEPTH)" CXX="$(CXX)"

lru-cuda:
	$(MAKE) -C lru/cuda CUDA="$(CUDA)" ARCH="$(ARCH)" CXX="$(CXX)"

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/query_queues: tools/query_queues.cc include/mflashkv/local_uapi.h | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude $< -o $@

$(BIN_DIR)/qid_daemon: tools/qid_daemon.cc tools/qid_protocol.hpp include/mflashkv/local_uapi.h | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude -Itools $< -o $@

$(BIN_DIR)/vfio_nvme_probe: tools/vfio_nvme_probe.cc src/cpu_spdk/vfio_nvme_driver.hpp include/mflashkv/nvme.hpp | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude -Isrc/cpu_spdk $< -o $@

vfio: $(BIN_DIR)/vfio_nvme_probe

tools: $(BIN_DIR)/query_queues $(BIN_DIR)/qid_daemon $(BIN_DIR)/vfio_nvme_probe

$(BIN_DIR)/rdma_target: tools/rdma_target.cc tools/rdma_target.hpp src/cpu_spdk/vfio_nvme_driver.hpp tools/qid_protocol.hpp include/mflashkv/local_uapi.h include/mflashkv/target_uapi.h include/mflashkv/nvme.hpp | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Iinclude -Itools -Isrc/cpu_spdk $< -libverbs -lpthread -o $@

rdma: $(BIN_DIR)/rdma_target

$(BIN_DIR)/verify_sha256: tools/verify_sha256.cu src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-local | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/ab_bench: bench/ab_bench.cu src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-local | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/lru_nvme_e2e_bench: bench/lru_nvme_e2e_bench.cu src/cpu_spdk/hybrid_async_lru.cuh src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-local lru-cuda | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(LRU_CUDA_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/radix_sglang_bench: bench/radix_sglang_bench.cu src/cpu_spdk/hybrid_async_radix.cuh src/cpu_spdk/hybrid_async_lru.cuh cuda-local lru-cuda | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(LRU_CUDA_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -shared $< $(CUDA_LOCAL_LIB) $(LRU_CUDA_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $(BIN_DIR)/libradix_sglang_bridge.so

$(BIN_DIR)/moe_alltoall_bench: bench/moe_alltoall_bench.cu | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -ccbin $(CXX) $< -lnccl $(if $(filter 1,$(RDMA)),-libverbs) -lpthread -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/fig8_multistream_e2e_bench: bench/fig8_multistream_e2e_bench.cu src/cpu_spdk/hybrid_async_lru.cuh src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-local lru-cuda | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(LRU_CUDA_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/fig8_rdma_multistream_bench: bench/fig8_rdma_multistream_bench.cu tools/rdma_target.hpp src/cpu_spdk/hybrid_async_lru.cuh src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-doca lru-cuda | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -DMFLASHKV_IO_DEPTH=$(DEPTH) -DMFLASHKV_ENABLE_RDMA \
		-Iinclude -Ilru/include -Itools -Isrc/cpu_spdk -ccbin $(CXX) \
		$< $(CUDA_DOCA_LIB) $(LRU_CUDA_LIB) \
		-L$(DOCA)/lib/x86_64-linux-gnu -Xlinker=-rpath,$(DOCA)/lib/x86_64-linux-gnu \
		-ldoca_verbs -ldoca_common -libverbs -lmlx5 -lnuma -lpthread \
		-L$(CUDA)/lib64/stubs -lcuda -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/fig8_radix_nvme_bench: bench/fig8_radix_nvme_bench.cu src/cpu_spdk/hybrid_async_radix.cuh src/cpu_spdk/hybrid_async_lru.cuh src/cpu_spdk/cpu_spdk_queue.cuh cuda-local lru-cuda | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(LRU_CUDA_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/sec3_local_breakdown_bench: bench/sec3_local_breakdown_bench.cu src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-local | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(CPU_LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@

$(BIN_DIR)/sec3_remote_breakdown_bench: bench/sec3_remote_breakdown_bench.cu tools/rdma_target.hpp src/cpu_spdk/cpu_spdk_queue.cuh src/cpu_spdk/cpu_rdma_link.hpp cuda-doca | $(BIN_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -DMFLASHKV_IO_DEPTH=$(DEPTH) -DMFLASHKV_ENABLE_RDMA \
		-Iinclude -Ilru/include -Itools -Isrc/cpu_spdk -ccbin $(CXX) \
		$< $(CUDA_DOCA_LIB) \
		-L$(DOCA)/lib/x86_64-linux-gnu -Xlinker=-rpath,$(DOCA)/lib/x86_64-linux-gnu \
		-ldoca_verbs -ldoca_common -libverbs -lmlx5 -lnuma -lpthread \
		-L$(CUDA)/lib64/stubs -lcuda -Xlinker=-rpath,$(CUDA)/lib64 -o $@

reproduce: paper-bench
	./scripts/reproduce_paper.sh

plots:
	python3 ./scripts/plot_paper_figures.py --results-dir results/paper --out-dir results/plots

paper:
	$(MAKE) -C paper

traces:
	./scripts/download_public_traces.sh

target:
	$(MAKE) -C target

target-hbm:
	$(MAKE) -C target hbm

clean:
	rm -rf build
