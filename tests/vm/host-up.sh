#!/bin/sh
# Loads the host side: signed module, mdev instance, guest RAM file, relay daemon.
set -e
. "$(dirname "$(readlink -f "$0")")/common.sh"
make -s -C "$REPO/src/kernel"
make -s -C "$REPO/src/relay"
sudo rm -f "$WORK/nv_paravirt_mdev.ko"     # a signed copy from an earlier run belongs to root
cp "$REPO/src/kernel/nv_paravirt_mdev.ko" "$WORK/"
if [ -n "$MOK_KEY" ]; then
	sudo /usr/src/linux-headers-$(uname -r)/scripts/sign-file sha256 "$MOK_KEY" "$MOK_CERT" "$WORK/nv_paravirt_mdev.ko"
fi
sudo modprobe -a vfio mdev vfio_iommu_type1
sudo insmod "$WORK/nv_paravirt_mdev.ko" window_mb=$WINDOW_MB
UUID=$(cat /proc/sys/kernel/random/uuid); echo $UUID > "$WORK/uuid"
echo $UUID | sudo tee /sys/class/mdev_bus/nv_paravirt_mdev/mdev_supported_types/nv_paravirt-1/create >/dev/null
sudo sh -c "rm -f $RAM_FILE; truncate -s $MEM $RAM_FILE; chmod 600 $RAM_FILE"
sudo -b sh -c "$REPO/src/relay/daemon/nv_relay_daemon --uuid $UUID --guest-ram $RAM_FILE ${RAM_LOW:+--guest-ram-low $RAM_LOW} --user $WARP_USER ${VRAM_QUOTA:+--vram-quota $VRAM_QUOTA} -v -v > $WORK/daemon.log 2>&1" </dev/null >/dev/null 2>&1
echo "host up: $UUID (daemon log: $WORK/daemon.log)"
