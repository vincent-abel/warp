#!/bin/sh
# fetch_nv_headers.sh VERSION [DEST]
# Fetches, read-only, only the public headers of NVIDIA/open-gpu-kernel-modules
# (MIT/GPLv2) at tag VERSION. No NVIDIA binary is downloaded.
# The version MUST equal the driver loaded on the host (cat /proc/driver/nvidia/version).
set -eu
VERSION=${1:?usage: $0 VERSION [DEST]}
DEST=${2:-third_party/ogkm-$VERSION}
URL=https://github.com/NVIDIA/open-gpu-kernel-modules

if [ -d "$DEST/.git" ]; then
	echo "already present: $DEST"
	exit 0
fi
git clone -q --depth 1 --branch "$VERSION" --filter=blob:none --sparse "$URL" "$DEST"
git -C "$DEST" sparse-checkout set --no-cone \
	'/src/common/sdk/nvidia/inc/' \
	'/src/nvidia/arch/nvalloc/unix/include/' \
	'/kernel-open/common/inc/' \
	'/src/nvidia/generated/g_allclasses.h' \
	'/src/nvidia/src/kernel/rmapi/resource_list.h' \
	'/src/nvidia/src/kernel/rmapi/resource_list_required_includes.h' \
	'/kernel-open/nvidia-uvm/uvm_ioctl.h' \
	'/kernel-open/nvidia-uvm/uvm_linux_ioctl.h' \
	'/kernel-open/nvidia-uvm/uvm_types.h' \
	'/kernel-open/nvidia-uvm/uvm_user_types.h'
echo "headers $VERSION -> $DEST"
