ROOT := ../..
CUDA ?= /usr/local/cuda
DOCA ?= /opt/mellanox/doca
ARCH ?= sm_90
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
ifeq ($(origin BUILD),undefined)
BUILD := $(ROOT)/build/$(if $(filter 1,$(LOCAL_ONLY)),cuda-local,cuda)/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
else ifeq ($(LOCAL_ONLY),1)
override BUILD := $(BUILD)/cuda-local
endif
# Honor caller overrides while using g++ for the default C++ compiler.
ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
NVCC := $(CUDA)/bin/nvcc
# Keep the public layout and SDK headers in sync with every caller.
override CPPFLAGS += -I$(ROOT)/include -I$(CUDA)/include -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
# Keep TMA and native write ordering in forward-compatible PTX for Hopper and newer.
PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
ifneq ($(filter compute_5% compute_6% compute_7% compute_8%,$(PTX)),)
PTX := compute_90
endif
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
NVFLAGS := -std=c++17 -O2 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC
CUDA_LDFLAGS := -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -Wl,-rpath,$(CUDA)/lib64
CUDA_LIBS := -lcudart
DOCA_LDFLAGS := -L$(DOCA)/lib/x86_64-linux-gnu -Wl,-rpath,$(DOCA)/lib/x86_64-linux-gnu
HOST_LIBS := -lcuda
OBJECTS := $(BUILD)/batch_kernels.o $(BUILD)/local_host.o
ifeq ($(LOCAL_ONLY),1)
override CPPFLAGS += -DMFLASHKV_CUDA_LOCAL_ONLY
else
override CPPFLAGS += -I$(DOCA)/include -DDOCA_ALLOW_EXPERIMENTAL_API
NVFLAGS += -DDOCA_GPUNETIO_VERBS_ENABLE_DEBUG=1
HOST_LIBS += $(DOCA_LDFLAGS) -ldoca_verbs -ldoca_common -libverbs -lmlx5
OBJECTS += $(BUILD)/host.o
endif

EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all
all: $(BUILD)/libmflashkv_cuda.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cu Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/cuda/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_cuda.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_cuda.a
	$(CXX) $(LDFLAGS) $(CUDA_LDFLAGS) $^ $(HOST_LIBS) $(CUDA_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
