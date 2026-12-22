# Manual setup

This page starts WARP step by step, with your own VM. To see it work first, use the quick start in the [README](../README.md).

Tested on: host kernel 7.3, NVIDIA driver 620.73.04, QEMU 11.0.3. The host kernel needs `vfio`, `mdev` and `vfio_iommu_type1`. Run the commands from the root of the repository.

## 1. Build

On the host, build the kernel module, generate the ABI header for your driver version, and build the daemon. Generating the header downloads only NVIDIA's public open-source kernel headers.

```bash
make -C src/kernel
make -C src/relay abi
make -C src/relay
```

`make abi` reads the driver version from `/proc/driver/nvidia/version`; pass `NV_VERSION=x.y.z` to choose another one.

Build the guest driver for the VM's kernel. Pass `KDIR=<path>` to build against a kernel tree other than the running one.

```bash
make -C src/relay/guest
```

## 2. Start the host side

With Secure Boot on, sign `src/kernel/nv_paravirt_mdev.ko` with your enrolled MOK key first (`scripts/sign-file` from your kernel headers). Then:

```bash
sudo modprobe -a vfio mdev vfio_iommu_type1
sudo insmod src/kernel/nv_paravirt_mdev.ko window_mb=8192
UUID=$(cat /proc/sys/kernel/random/uuid)
echo $UUID | sudo tee /sys/class/mdev_bus/nv_paravirt_mdev/mdev_supported_types/nv_paravirt-1/create
```

The VM's RAM lives in a shared file that both QEMU and the daemon open, so the GPU can read and write it directly:

```bash
sudo truncate -s 16G <ram-file>        # for example a file on /dev/shm
sudo ./src/relay/daemon/nv_relay_daemon --uuid $UUID --guest-ram <ram-file> --guest-ram-low 2048 --user <user> [--vram-quota 12G]
```

`--guest-ram-low` is the amount of RAM, in MiB, that QEMU places below 4 GiB. On the `q35` machine with more than 2.75 GiB of RAM it is 2048. `--user` runs the workers as an unprivileged user: pick a dedicated one. Add `-v` for logs.

## 3. Start the VM

Back the guest RAM with the same file (`share=on`), and attach the virtual device:

```bash
sudo qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 4 -m 16G \
  -object memory-backend-file,id=mem,size=16G,share=on,mem-path=<ram-file> -numa node,memdev=mem \
  -device vfio-pci,sysfsdev=/sys/bus/mdev/devices/$UUID,display=off \
  -drive file=<disk-image>,if=virtio
```

Inside the VM, NVIDIA's kernel modules must not load: add `module_blacklist=nvidia,nvidia_uvm,nvidia_drm,nvidia_modeset` to the guest kernel command line. The VM needs the NVIDIA userspace of the same version as the host driver, installed or shared from the host.

## 4. Check inside the VM

```bash
sudo insmod nvpv_guest.ko
dmesg | grep "relay active"
nvidia-smi
```

`nvidia-smi` should list the host's GPU. CUDA applications then run unchanged.
