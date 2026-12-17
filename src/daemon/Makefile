# Makefile du démon hôte nv_virt_daemon
#   make                      -> CUDA dans /usr/local/cuda
#   make CUDA_HOME=/opt/cuda  -> autre installation du toolkit (headers seuls)
CUDA_HOME ?= /usr/local/cuda
CC        ?= gcc
CFLAGS    ?= -O2 -g
CFLAGS    += -std=gnu11 -Wall -Wextra -Werror -I$(CUDA_HOME)/include
# libcuda.so est fournie par le pilote NVIDIA (pas par le toolkit).
LDLIBS    += -lcuda

nv_virt_daemon: nv_virt_daemon.c ../include/nvpv_proto.h ../include/nvpv_uapi.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LDLIBS)

clean:
	rm -f nv_virt_daemon

.PHONY: clean
