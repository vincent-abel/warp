#!/bin/sh
# Boots the test VM (run as root, after host-up.sh). M0: device and relay,
# M1: nvidia-smi, M2: CUDA vecadd. M3=1 also runs the Basalt server and par.sh.
# QUOTA_TEST=1 fills the VRAM up to VRAM_QUOTA (host-up.sh must use the same).
# PIN_FIRST=n pins vCPU i to host core n+i. The VM sees the host's root
# filesystem read-only over virtiofs, so it loads NVIDIA's userspace from disk.
# GUI=1 opens a window on the guest screen and ends in a shell there instead
# of powering off (no timeout; type poweroff -f to stop).
. "$(dirname "$(readlink -f "$0")")/common.sh"
UUID=$(cat "$WORK/uuid")
rm -f "$WORK"/vfs.sock*
$VIRTIOFSD --socket-path="$WORK/vfs.sock" --shared-dir=/ --readonly --sandbox=chroot --seccomp=none --cache=auto > "$WORK/virtiofsd.log" 2>&1 </dev/null &
for i in 1 2 3 4 5 6 7 8 9 10; do [ -S "$WORK/vfs.sock" ] && break; sleep 0.5; done
APPEND="console=ttyS0 rdinit=/init panic=-1 module_blacklist=nvidia,nvidia_uvm,nvidia_drm,nvidia_modeset loglevel=4"
if [ "$GUI" = 1 ]; then
	APPEND="$APPEND console=tty0 warp_shell"; TMO=0
	VIEW="-display gtk,zoom-to-fit=on -vga std"
else
	VIEW="-nographic -display none"
fi
[ "$QUOTA_TEST" = 1 ] && APPEND="$APPEND warp_quota=$VRAM_QUOTA"
[ "$M3" = 1 ] && APPEND="$APPEND warp_m3 warp_engine=$ENGINE_DIR warp_modeldir=$MODEL_DIR warp_model=$MODEL_FILE warp_alias=$MODEL_ALIAS"
if [ -n "$PIN_FIRST" ]; then
	(	for i in $(seq 1 80); do
			Q=$(pgrep -f "^qemu-system.*$RAM_FILE" | head -1)
			[ -n "$Q" ] && grep -q "CPU $((SMP-1))/KVM" /proc/$Q/task/*/comm 2>/dev/null && break; sleep 0.25
		done
		for t in /proc/$Q/task/*; do
			c=$(cat $t/comm)
			case "$c" in "CPU "*"/KVM") n=${c#CPU }; n=${n%/KVM}; taskset -pc $((PIN_FIRST+n)) ${t##*/} >/dev/null;; esac
		done ) &
fi
# --foreground: QEMU sets up the terminal, and would be stopped in a background process group.
timeout --foreground $TMO qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp $SMP -m $MEM \
  -object memory-backend-file,id=mem,size=$MEM,share=on,mem-path=$RAM_FILE -numa node,memdev=mem \
  -chardev socket,id=vfs,path="$WORK/vfs.sock" \
  -device vhost-user-fs-pci,chardev=vfs,tag=hostroot \
  -device vfio-pci,sysfsdev=/sys/bus/mdev/devices/$UUID,display=off \
  -kernel "$KERNEL" -initrd "$WORK/initrd.gz" -append "$APPEND" \
  $VIEW -no-reboot -serial stdio -monitor none "$@"
