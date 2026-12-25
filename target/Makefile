obj-m += mflashkv_target.o
TRANSPORT ?= verbs
OFED ?= /usr/src/ofa_kernel/default
CUDA ?= /usr/local/cuda
KERNEL_ARCH ?= $(shell uname -m | sed -e s/x86_64/x86/ -e s/aarch64/arm64/)
KDIR ?= /lib/modules/$(shell uname -r)/build
ifeq ($(TRANSPORT),verbs)
ccflags-y += -DMFLASHKV_TARGET_LOCAL -DMFLASHKV_TARGET_VERBS
ifneq ($(strip $(OFED)),)
NOSTDINC_FLAGS += -I$(OFED)/include -I$(OFED)/include/uapi -include $(OFED)/include/linux/compat-2.6.h
KBUILD_EXTRA_SYMBOLS := $(OFED)/Module.symvers
endif
else ifeq ($(TRANSPORT),urma)
ccflags-y += -DMFLASHKV_TARGET_URMA
else ifeq ($(TRANSPORT),local)
ccflags-y += -DMFLASHKV_TARGET_LOCAL
else
$(error TRANSPORT must be verbs, urma or local)
endif
ccflags-y += -I$(src)/../include
all:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) modules
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include target_ctl.c -o target_ctl
hbm: all target_hbm
.PHONY: target_hbm
target_hbm: target_hbm.c ../include/mflashkv/local_uapi.h ../include/mflashkv/target_uapi.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include -I$(CUDA)/include $< -L$(CUDA)/lib64/stubs -lcuda -o $@
clean:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) clean
	rm -f target_ctl target_hbm
