# Makefile of the nv_paravirt_mdev.ko module
#   make            -> build against the running kernel's headers
#   make KDIR=...   -> another header tree
#   make clean

ifneq ($(KERNELRELEASE),)
# --- Kbuild part ----------------------------------------------------------
obj-m := nv_paravirt_mdev.o

# Kernels >= 6.19: VFIO_DEVICE_GET_REGION_INFO goes through .get_region_info_caps.
ifneq ($(shell grep -s get_region_info_caps $(srctree)/include/linux/vfio.h),)
ccflags-y += -DNVPV_HAVE_REGION_INFO_CAPS
endif

else
# --- User part ------------------------------------------------------------
KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

.PHONY: all clean
endif
