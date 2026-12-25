ROOT := ../..
CUDA ?= /usr/local/cuda
ARCH ?= sm_90
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/lru/cuda/$(subst $(space),+,$(strip $(ARCH)))
NVCC ?= $(CUDA)/bin/nvcc
PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
NVFLAGS := -std=c++17 -O3 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC

.PHONY: all
all: $(BUILD)/libmflashkv_lru_cuda.a

$(BUILD):
	mkdir -p $@

$(BUILD)/lru.o: lru.cu Makefile | $(BUILD)
	$(NVCC) -I$(ROOT)/include $(NVFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/libmflashkv_lru_cuda.a: $(BUILD)/lru.o
	$(AR) rcs $@ $^

-include $(BUILD)/lru.d
