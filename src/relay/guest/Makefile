# Guest driver nvpv_guest.ko (built in the VM, or for the mini OS kernel)
#   make                 -> against the running kernel's headers
#   make KDIR=/path/...  -> against another kernel tree (mini OS)
ifneq ($(KERNELRELEASE),)
obj-m := nvpv_guest.o
else
KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

all: ../include/nvpv_nv_abi.h
	$(MAKE) -C $(KDIR) M=$(PWD) modules

../include/nvpv_nv_abi.h:
	@echo "missing $@: run 'make abi' in relay/ first" >&2; exit 1

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

.PHONY: all clean
endif
