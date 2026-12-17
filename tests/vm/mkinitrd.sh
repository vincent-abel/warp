#!/bin/sh
# Builds $WORK/initrd.gz: busybox, virtiofs, the guest driver, a CUDA test binary
# and the test scripts. The guest boots the host's own kernel.
set -e
. "$(dirname "$(readlink -f "$0")")/common.sh"
K=$(uname -r)
I=$WORK/initrd
rm -rf "$I"; mkdir -p "$I/bin" "$I/mods" "$I/proc" "$I/sys" "$I/dev" "$I/mnt"

make -s -C "$REPO/src/relay/guest"
cp "$REPO/src/relay/guest/nvpv_guest.ko" "$I/mods/"
zstd -qdf /lib/modules/$K/kernel/fs/fuse/virtiofs.ko.zst -o "$I/mods/virtiofs.ko"
make -s -C "$REPO/src/guest" host-ref          # vecadd against the real libcuda
cp "$REPO/src/guest/vecadd-host" "$I/bin/vecadd"
cc -O2 -Wall -Wextra -Werror -I "$REPO/src/relay/include" -o "$I/bin/probe" "$D/probe.c"
cc -O2 -Wall -Wextra -Werror -I "$CUDA_HOME/include" -o "$I/bin/vramfill" "$D/vramfill.c" -lcuda

BB=$(command -v busybox)
cp "$BB" "$I/bin/busybox"
for lib in $(ldd "$BB" | grep -o '/[^ ]*'); do
	mkdir -p "$I$(dirname "$lib")"; cp "$lib" "$I$lib"
done

cp "$D/guest/init" "$D/guest/m3.sh" "$D/guest/quota.sh" "$D/bench.sh" "$D/par.sh" "$I/"
chmod +x "$I/init"
(cd "$I" && find . | cpio -o -H newc --quiet | gzip -1) > "$WORK/initrd.gz"
echo "built $WORK/initrd.gz"
