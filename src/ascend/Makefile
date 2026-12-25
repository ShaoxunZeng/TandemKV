# Source CANN's set_env.sh before building.
ROOT := ../..
BUILD ?= $(ROOT)/build/ascend
CANN := $(ASCEND_HOME_PATH)
SHMEM_PREFIX ?= $(SHMEM_SRC)/install/shmem
HCCP_INCLUDE ?= $(CANN)/include
ASC := $(CANN)/compiler/tikcpp/tikcfw
BISHENG := $(CANN)/bin/bisheng
ARCH := --npu-arch=dav-3510
CPPFLAGS += -I$(ROOT)/include -I$(SHMEM_SRC)/include -I$(SHMEM_SRC)/src -I$(CANN)/include -I$(HCCP_INCLUDE)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC
DEV_INC := -I$(SHMEM_SRC)/src/device -I$(SHMEM_SRC)/src/device_simt \
           -I$(ASC) -I$(ASC)/impl -I$(ASC)/interface -I$(CANN)/aarch64-linux/pkg_inc
LIBS := -L$(CANN)/lib64 -L$(SHMEM_PREFIX)/lib -lshmem -lascendcl -lruntime -lra -lurma
LIB := $(BUILD)/libmflashkv_ascend.so
HOST_OBJ := $(addprefix $(BUILD)/,queue_host.o urma_host.o link.o)
PUBLIC := $(addprefix $(ROOT)/include/mflashkv/,ascend.hpp batch.hpp nvme.hpp urma_uapi.h target_uapi.h)
EXAMPLES := $(ROOT)/examples/ascend

.PHONY: all check-deps
all: $(LIB) $(BUILD)/read $(BUILD)/write

check-deps:
	@check() { test -f "$$2" || { printf 'Missing %s; check %s\n' "$$2" "$$1" >&2; exit 1; }; }; \
	check SHMEM_SRC "$(SHMEM_SRC)/src/device/gm2gm/engine/shmemi_device_udma.h"; \
	check SHMEM_PREFIX "$(SHMEM_PREFIX)/lib/libshmem.so"; \
	for h in hccp_ctx.h hccp_async.h hccp_async_ctx.h; do check HCCP_INCLUDE "$(HCCP_INCLUDE)/$$h"; done

$(BUILD)/queue_udma.o $(HOST_OBJ): | check-deps

$(BUILD):
	mkdir -p $@

$(BUILD)/queue_udma.o: queue_udma.cpp queue_protocol.hpp queue.hpp udma.hpp $(PUBLIC) | $(BUILD)
	$(BISHENG) -std=c++17 -O2 -fPIC -xasc $(ARCH) --cce-auto-infer-kernel-type=false \
	    -Wno-macro-redefined -Wno-ignored-attributes -DACLSHMEM_SOC_950 $(CPPFLAGS) $(DEV_INC) -c $< -o $@

$(BUILD)/%.o: %.cc queue.hpp udma.hpp $(PUBLIC) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(HOST_OBJ:.o=.d)

$(LIB): $(BUILD)/queue_udma.o $(HOST_OBJ)
	$(BISHENG) -shared --cce-fatobj-link $(ARCH) $^ $(LIBS) -o $@

$(BUILD)/%: $(EXAMPLES)/%.cc $(EXAMPLES)/block_io.hpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -L$(BUILD) -lmflashkv_ascend $(LIBS) -Wl,-rpath,'$$ORIGIN' -o $@
