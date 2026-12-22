# Makefile of the host daemon nv_virt_daemon
#   make                      -> CUDA in /usr/local/cuda
#   make CUDA_HOME=/opt/cuda  -> another toolkit installation (headers only)
CUDA_HOME ?= /usr/local/cuda
CC        ?= gcc
CFLAGS    ?= -O2 -g
CFLAGS    += -std=gnu11 -Wall -Wextra -Werror -I$(CUDA_HOME)/include
# libcuda.so comes from the NVIDIA driver (not from the toolkit).
LDLIBS    += -lcuda

nv_virt_daemon: nv_virt_daemon.c ../include/nvpv_proto.h ../include/nvpv_uapi.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

clean:
	rm -f nv_virt_daemon

.PHONY: clean
