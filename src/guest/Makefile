# Makefile côté invité (aucune dépendance NVIDIA requise dans la VM)
#   make            -> libcuda.so.1 (paravirtualisée) + vecadd
#   make host-ref   -> vecadd-host lié à la vraie libcuda (sur l'hôte uniquement)
CC      ?= gcc
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wextra -Werror
CUDA_HOME ?= /usr/local/cuda

all: libcuda.so.1 vecadd

# Soname identique au pilote NVIDIA : un binaire lié à -lcuda la charge.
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
