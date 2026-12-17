# v2 relay (NVIDIA ioctl forwarding)
#   make abi NV_VERSION=620.73.04   fetch NVIDIA's public headers and generate
#                                   include/nvpv_nv_abi.h for that version
#   make                            build the host daemon
#   make -C guest                   build the guest driver (in the VM)
NV_VERSION ?= $(shell sed -n 's/.*  \([0-9]*\.[0-9]*\.[0-9]*\)  .*/\1/p' /proc/driver/nvidia/version 2>/dev/null)
NV_HDR     ?= third_party/ogkm-$(NV_VERSION)

all:
	$(MAKE) -C daemon

abi:
	@test -n "$(NV_VERSION)" || { echo "NV_VERSION unknown: pass NV_VERSION=x.y.z" >&2; exit 1; }
	./tools/fetch_nv_headers.sh $(NV_VERSION) $(NV_HDR)
	./tools/gen_nv_abi.sh $(NV_HDR) include/nvpv_nv_abi.h $(NV_VERSION)

clean:
	$(MAKE) -C daemon clean

.PHONY: all abi clean
