ROOT := ../..
CUDA ?= $(firstword $(wildcard /usr/local/cuda /usr/local/cuda-12.* /usr/local/cuda-*))
ARCH ?= sm_90
DEPTH ?= 2048
CXX ?= g++
NVCC := $(CUDA)/bin/nvcc

empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/cpu-spdk/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
CUDA_LOCAL_LIB := $(ROOT)/build/cuda-local/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)/libmflashkv_cuda.a

PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
HAVE_IBVERBS := $(shell test -f /usr/include/infiniband/verbs.h && echo 1 || echo 0)
RDMA ?= $(HAVE_IBVERBS)

CPPFLAGS := -I$(ROOT)/include -I$(ROOT)/tools -I$(ROOT)/src/cpu_spdk -DMFLASHKV_IO_DEPTH=$(DEPTH) -DMFLASHKV_CUDA_LOCAL_ONLY
LDLIBS   := -lnuma -lpthread
ifeq ($(RDMA),1)
CPPFLAGS += -DMFLASHKV_ENABLE_RDMA
LDLIBS   += -libverbs -L$(CUDA)/lib64/stubs -lcuda
endif
NVFLAGS := -std=c++17 -O3 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC

.PHONY: all
all: $(BUILD)/libtandemkv.a $(BUILD)/minimal_e2e

$(BUILD):
	mkdir -p $@

$(BUILD)/sdk.o: sdk.cu cpu_spdk_queue.cuh cpu_rdma_link.hpp hybrid_async_lru.cuh Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -c $< -o $@

$(BUILD)/libtandemkv.a: $(BUILD)/sdk.o
	$(RM) $@
	$(AR) rcs $@ $^

$(CUDA_LOCAL_LIB):
	$(MAKE) -C $(ROOT)/src/cuda LOCAL_ONLY=1 CUDA="$(CUDA)" ARCH="$(ARCH)" DEPTH="$(DEPTH)"

$(BUILD)/minimal_e2e: $(ROOT)/examples/cpu_spdk/minimal_e2e.cu $(BUILD)/libtandemkv.a $(CUDA_LOCAL_LIB) | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) $< $(CUDA_LOCAL_LIB) $(LDLIBS) -Xlinker=-rpath,$(CUDA)/lib64 -o $@
