# Makefile du module nv_paravirt_mdev.ko
#   make            -> compile contre les headers du noyau courant
#   make KDIR=...   -> autre arbre de headers
#   make clean

ifneq ($(KERNELRELEASE),)
# --- Partie Kbuild --------------------------------------------------------
obj-m := nv_paravirt_mdev.o

# Noyaux >= 6.19 : VFIO_DEVICE_GET_REGION_INFO passe par .get_region_info_caps.
ifneq ($(shell grep -s get_region_info_caps $(srctree)/include/linux/vfio.h),)
ccflags-y += -DNVPV_HAVE_REGION_INFO_CAPS
endif

else
# --- Partie utilisateur ---------------------------------------------------
KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

.PHONY: all clean
endif
