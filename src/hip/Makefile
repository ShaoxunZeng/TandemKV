ROOT := ../..
HIPCC ?= hipcc
# A built ROCm/rocm-xio tree: its rdma-ep provides the GPU-resident queue pair.
XIO ?= $(HOME)/rocm-xio
XIO_BUILD ?= $(XIO)/build
XIO_LIB ?= $(XIO_BUILD)/librocm-xio.a
# rocm-xio's queue pair layout depends on the RDMA providers it was built
# with, so this build takes the same provider defines from its CMake cache.
XIO_DEFS ?= $(shell sed -n -e 's/^\(GDA_[A-Z0-9]*\):BOOL=ON$$/-D\1/p' \
	-e 's/^\(IONIC_FW_VERSION\):STRING=\(.*\)$$/-D\1=\2/p' $(XIO_BUILD)/CMakeCache.txt 2>/dev/null)
XIO_INCLUDES ?= -I$(XIO)/src/include -I$(XIO)/src/common -I$(XIO)/src/endpoints/rdma-ep \
	$(if $(wildcard $(XIO_BUILD)/_deps/rdma-core/install/include),-I$(XIO_BUILD)/_deps/rdma-core/install/include)
XIO_LIBS ?= -lhsa-runtime64 -lhsakmt -ldl -lpthread
# GPU architectures to generate code for, space separated.
ARCH ?= native
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/hip/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
# Keep the public layout and SDK headers in sync with every caller.
override CPPFLAGS += -I$(ROOT)/include $(XIO_INCLUDES) $(XIO_DEFS) -DMFLASHKV_IO_DEPTH=$(DEPTH)
# rocm-xio's device code is linked into the kernels at the final link (-fgpu-rdc).
HIPFLAGS := -x hip -std=c++17 -O2 -Wall -Wextra -fPIC -fgpu-rdc $(addprefix --offload-arch=,$(ARCH)) -MMD -MP
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)

EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all
all: $(BUILD)/libmflashkv_hip.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: %.hip Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/hip/%.cc Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_hip.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_hip.a
	$(HIPCC) --hip-link -fgpu-rdc $(addprefix --offload-arch=,$(ARCH)) $(LDFLAGS) $^ $(XIO_LIB) $(XIO_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
