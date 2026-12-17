#!/bin/sh
# gen_nv_abi.sh NV_HDR_DIR OUT_HEADER VERSION
#
# Generates include/nvpv_nv_abi.h: the sizes, offsets and constants of the
# NVIDIA ioctl ABI that the relay needs, computed by the compiler from the
# NVIDIA headers of the PINNED version (see fetch_nv_headers.sh).
# Nothing is copied by hand: changing the driver version = rerunning this.
set -eu
HDR=${1:?usage: $0 NV_HDR_DIR OUT_HEADER}
OUT=${2:?usage: $0 NV_HDR_DIR OUT_HEADER VERSION}
VERSION=${3:?usage: $0 NV_HDR_DIR OUT_HEADER VERSION}
HERE=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

INC="-I$HDR/src/common/sdk/nvidia/inc -I$HDR/kernel-open/common/inc \
     -I$HDR/kernel-open/nvidia-uvm -I$HDR/src/nvidia/arch/nvalloc/unix/include \
     -I$HDR/src/nvidia/generated -I$HDR/src/nvidia/src/kernel/rmapi"

# 0. RM sizes allocation parameters from ITS class table (resource_list.h),
#    not from the paramsSize passed by userspace. Find the header that
#    defines each parameter type named there.
SDK=$HDR/src/common/sdk/nvidia/inc
grep -oE 'RS_(REQUIRED|OPTIONAL)\([A-Za-z0-9_]+\)' "$HDR/src/nvidia/src/kernel/rmapi/resource_list.h" |
	sed -E 's/.*\((.*)\)/\1/' | sort -u |
	while read -r t; do
		grep -rlE "\}[ ]*$t[ ]*;|typedef [A-Za-z0-9_ ]+ $t;" "$SDK" | head -1
	done | sort -u | sed "s|^$SDK/||; s|.*|#include \"&\"|" > "$TMP/alloc_inc.h"

# 1. Active UVM ioctls (after preprocessing, so Windows-only ones drop
#    out) that have a UVM_<NAME>_PARAMS structure.
echo '#include "uvm_linux_ioctl.h"' > "$TMP/u.c"
${CC:-cc} -E -dM $INC "$TMP/u.c" |
	sed -n -e 's/^#define \(UVM_[A-Z0-9_]*\) UVM_IOCTL_BASE.*/\1/p' \
	       -e 's/^#define \(UVM_[A-Z0-9_]*\) 0x3000000[0-9a-f]$/\1/p' | sort -u > "$TMP/names"
${CC:-cc} -E $INC "$TMP/u.c" > "$TMP/u.i"
sed -n 's/^} \(UVM_[A-Z0-9_]*\)_PARAMS;/\1/p' "$TMP/u.i" | sort -u > "$TMP/structs"
comm -12 "$TMP/names" "$TMP/structs" > "$TMP/uvm"

# 2. File-descriptor fields (NvS32 *Fd) inside each UVM structure.
awk '
	/^typedef struct/ { n = 0; inside = 1; next }
	inside && /NvS32[ \t]+[A-Za-z]*[Ff]d[ \t]*;/ {
		f = $0; sub(/.*NvS32[ \t]+/, "", f); sub(/[ \t]*;.*/, "", f); fds[n++] = f; next }
	inside && /^}/ {
		name = $2; sub(/;/, "", name); sub(/_PARAMS$/, "", name)
		for (i = 0; i < n; i++) print name, fds[i]
		inside = 0 }
' "$TMP/u.i" > "$TMP/uvm_fds"

{
	while read -r n; do
		f1=$(awk -v n="$n" '$1 == n { print $2; exit }' "$TMP/uvm_fds")
		f2=$(awk -v n="$n" '$1 == n { c++; if (c == 2) { print $2; exit } }' "$TMP/uvm_fds")
		deny=0
		case "$n" in
		*TOOLS*|*DMA_BUF*) deny=1 ;;   # debug tools and dma-buf import: out of scope v1
		# Reads page addresses from user pointers (uvm_va_range.c).
		UVM_QUERY_RESIDENCY) deny=1 ;;
		esac
		e1=-1; e2=-1
		[ -n "$f1" ] && e1="offsetof(${n}_PARAMS, $f1)"
		[ -n "$f2" ] && e2="offsetof(${n}_PARAMS, $f2)"
		echo "UVM_ENTRY($n, $e1, $e2, $deny)"
	done < "$TMP/uvm"
} > "$TMP/uvm_list.h"

${CC:-cc} -std=gnu11 -Wall -Werror -D_GNU_SOURCE -DNVPV_GEN_VERSION=\"$VERSION\" $INC -I"$TMP" \
	-c -o "$TMP/gen_nv_abi.o" "$HERE/gen_nv_abi.c"
${CC:-cc} -std=gnu11 -w $INC -I"$TMP" -c -o "$TMP/gen_alloc_table.o" "$HERE/gen_alloc_table.c"
${CC:-cc} -o "$TMP/gen" "$TMP/gen_nv_abi.o" "$TMP/gen_alloc_table.o"
"$TMP/gen" > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
echo "generated $OUT ($(wc -l < "$TMP/uvm") UVM ioctls)"
