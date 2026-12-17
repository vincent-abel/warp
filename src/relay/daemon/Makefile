# Host relay daemon: no NVIDIA dependency at build time (ABI generated).
CC     ?= gcc
CFLAGS ?= -O2 -g
CFLAGS += -std=gnu11 -Wall -Wextra -Werror

nv_relay_daemon: nv_relay_daemon.c ../include/nvpv_relay.h ../include/nvpv_nv_abi.h \
		 ../../include/nvpv_uapi.h ../../include/nvpv_proto.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f nv_relay_daemon

.PHONY: clean
