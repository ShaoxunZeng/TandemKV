ROOT := ../..
MUSA ?= /usr/local/musa
ARCH ?= mp_31
ifneq ($(ARCH),mp_31)
$(error Native MUSA doorbell posting supports mp_31 only)
endif
# Maximum NVMe queue depth per link. Each link uses its endpoint's depth.
DEPTH ?= 2048
BUILD ?= $(ROOT)/build/musa/$(ARCH)/d$(DEPTH)
override CPPFLAGS += -I$(ROOT)/include -I$(MUSA)/include -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
MUSA_LIBS := -L$(MUSA)/lib -Wl,-rpath,$(MUSA)/lib -lmusart -lmusa -libverbs -lmlx5
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)
EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all
all: $(BUILD)/libmflashkv_musa.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.mu Makefile | $(BUILD)
	$(MUSA)/bin/mcc -std=c++17 -O2 -fPIC -MMD -MP --offload-arch=$(ARCH) $(CPPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_musa.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^
$(EXAMPLES): $(BUILD)/%: $(ROOT)/examples/musa/%.cc $(BUILD)/libmflashkv_musa.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(BUILD)/libmflashkv_musa.a $(LDFLAGS) $(MUSA_LIBS) $(LDLIBS) -o $@
-include $(wildcard $(BUILD)/*.d)
