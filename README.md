# WARP: Wrapped API Relay for Paravirtualization

WARP lets a QEMU/KVM virtual machine on Linux use your NVIDIA GPU while the host desktop keeps using it, much like GPU-P on Windows and WSL2. Unlike VFIO passthrough, the card is never taken away from the host: your display keeps running while the VM runs CUDA on the same GPU.

## How it works

The VM runs NVIDIA's real, unmodified userspace (`libcuda`, `nvidia-smi`, CUDA applications), loaded from disk. NVIDIA's libraries are not included in this repository. Only the host runs NVIDIA's kernel driver, and three parts connect the two sides:

- **Host kernel module** (`src/kernel/`, `nv_paravirt_mdev.ko`): gives the VM a virtual PCI device through Linux's `vfio-mdev` framework, with shared memory windows.
- **Guest kernel driver** (`src/relay/guest/`, `nvpv_guest.ko`): creates `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm` and `/proc/driver/nvidia/*` inside the VM, and forwards the driver calls to the host.
- **Host relay daemon** (`src/relay/daemon/`, `nv_relay_daemon`): starts one unprivileged worker process for each guest process. The worker checks each call and replays it on the host's real NVIDIA driver.

GPU memory and guest RAM are shared without copies. Once memory is mapped, GPU work goes straight to the hardware: the daemon only handles setup calls such as allocations.

## Benchmark

Test machine: RTX 5070 Ti (driver 620.73.04), 6-core Intel i5-9600KF, Linux 7.3, QEMU 11.0.3, with the host desktop on the same GPU.

The workload is an LLM inference server (Qwen4-35B-A3B, NVFP4, 19.6 GiB: 12 GiB in VRAM and 7.6 GiB in RAM), with 32K context and greedy decoding. It serves 3 parallel requests of about 3,700 generated tokens in total. Each run is done twice, and the second run is warm.

| Setup | Run 1 | Run 2 |
|---|---|---|
| Host, engine on 4 cores | 303 tok/s | 404 tok/s |
| **VM, 4 vCPUs** | **265–269 tok/s** | **341–372 tok/s** |
| Host, engine on all 6 cores | 260 tok/s | 333 tok/s |
| VM, 6 vCPUs | 169–191 tok/s | 206–240 tok/s |

The VM reaches about 85–90 % of the host's speed with the same number of CPU threads. The relay is not on the generation path: it sees about 8 calls a second, all periodic status queries. What matters most is leaving CPU cores to the host. On a 6-core machine, give the VM 4 vCPUs. Pinning vCPUs and huge pages made no measurable difference.

`nvidia-smi` and a CUDA test program also run in the VM. The model loads in 35–50 s, read from the host disk over virtiofs at about 1.3 GB/s.

## Status and limits

- **Same version everywhere:** the host NVIDIA driver, the generated ABI header and the NVIDIA userspace in the VM must be the exact same version.
- **Not supported:** managed memory (`cudaMallocManaged`), CUDA IPC between processes, `fork()` after CUDA is initialised, and passing NVIDIA file descriptors between guest processes.
- **Not tested:** `cudaHostRegister`, Vulkan and graphics.
- **Security:** the daemon treats the guest as hostile. See "Security model" in `src/relay/README.md`. Run the workers as a dedicated user (`--user`), not your desktop account.
- **VRAM quota:** `--vram-quota 12G` caps the video memory a VM can hold, across all its processes. Past the quota, CUDA gets an ordinary out-of-memory error, as on a full GPU, and the host desktop keeps the rest. The quota counts video memory objects (what `cudaMalloc` and model weights use). It does not count the small amount the driver allocates for channels and contexts (tens of MiB per process).
- **No asynchronous GPU error events yet:** `poll()` on the device always reports "nothing pending".
- **One relay request at a time per VM:** this only affects setup calls, not GPU execution.

## Build and launch

Tested on: host kernel 7.3, NVIDIA driver 620.73.04, QEMU 11.0.3. The host kernel needs `vfio`, `mdev` and `vfio_iommu_type1`.

### 1. Build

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

### 2. Start the host side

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

### 3. Start the VM

Back the guest RAM with the same file (`share=on`), and attach the virtual device:

```bash
sudo qemu-system-x86_64 -machine q35,accel=kvm -cpu host -smp 4 -m 16G \
  -object memory-backend-file,id=mem,size=16G,share=on,mem-path=<ram-file> -numa node,memdev=mem \
  -device vfio-pci,sysfsdev=/sys/bus/mdev/devices/$UUID,display=off \
  -drive file=<disk-image>,if=virtio
```

Inside the VM, NVIDIA's kernel modules must not load: add `module_blacklist=nvidia,nvidia_uvm,nvidia_drm,nvidia_modeset` to the guest kernel command line. The VM needs the NVIDIA userspace of the same version as the host driver, installed or shared from the host.

### 4. Check inside the VM

```bash
sudo insmod nvpv_guest.ko
dmesg | grep "relay active"
nvidia-smi
```

`nvidia-smi` should list the host's GPU. CUDA applications then run unchanged.

## Automated test

`tests/vm/` boots the host's own kernel in a throwaway VM that sees the host's root filesystem read-only over virtiofs, so the NVIDIA userspace comes straight from the host's disk. It checks the device and the relay, runs `nvidia-smi` and a CUDA program, plays a hostile guest to check that the daemon refuses the dangerous calls, and can optionally run the LLM benchmark above.

```bash
cp tests/vm/warp-test.conf tests/vm/warp-test.local.conf    # then set your values
tests/vm/mkinitrd.sh
tests/vm/host-up.sh
sudo tests/vm/run-vm.sh            # M3=1 adds the LLM benchmark, PIN_FIRST=n pins the vCPUs
# VRAM quota test: VRAM_QUOTA=4096 for both host-up.sh and run-vm.sh, plus QUOTA_TEST=1 for run-vm.sh
tests/vm/host-down.sh
```

## Repository layout

- `src/kernel/`: host `vfio-mdev` kernel module.
- `src/relay/`: guest driver, relay daemon and ABI generator. Design notes and test results are in [src/relay/README.md](src/relay/README.md).
- `src/guest/`, `src/daemon/`, `src/include/`: an earlier CUDA API-remoting prototype, kept for reference.
- `tests/vm/`: the VM test harness and the benchmark scripts.

## License

GPL-3.0 (see [LICENSE](LICENSE)). The two kernel modules are GPL-2.0-only, as the Linux kernel requires; some shared headers are dual-licensed. Each file's `SPDX-License-Identifier` line gives its license.

---

*Not affiliated with or endorsed by NVIDIA. NVIDIA's libraries are not included in this repository.*
