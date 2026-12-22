# Guest Makefile (no NVIDIA dependency needed in the VM)
#   make            -> libcuda.so.1 (paravirtualized) + vecadd
#   make host-ref   -> vecadd-host linked to the real libcuda (host only)
CC      ?= gcc
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wextra -Werror
CUDA_HOME ?= /usr/local/cuda

all: libcuda.so.1 vecadd

# Same soname as the NVIDIA driver: a binary linked with -lcuda loads it.
libcuda.so.1: libcuda_nvpv.c nvpv_cuda.h ../include/nvpv_proto.h
	$(CC) $(CFLAGS) -fPIC -shared -fvisibility=hidden -Wl,-soname,libcuda.so.1 \
		-o $@ $< -lpthread
	ln -sf libcuda.so.1 libcuda.so

vecadd: vecadd.c nvpv_cuda.h libcuda.so.1
	$(CC) $(CFLAGS) -o $@ $< -L. -lcuda -lm -Wl,-rpath,'$$ORIGIN'

host-ref: vecadd.c
	$(CC) $(CFLAGS) -DUSE_REAL_CUDA -I$(CUDA_HOME)/include -o vecadd-host $< -lcuda -lm

clean:
	rm -f libcuda.so.1 libcuda.so vecadd vecadd-host

.PHONY: all host-ref clean
