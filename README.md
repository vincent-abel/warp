# WARP

**Share one NVIDIA GPU with a Linux VM. Keep your desktop. Run real CUDA inside.**

WARP (Wrapped API Relay for Paravirtualization) gives a QEMU/KVM virtual machine access to the host's NVIDIA GPU while the host keeps using it. It brings the idea behind GPU-P on Windows and WSL2 to a Linux host.

- **One card is enough.** No second GPU, no integrated graphics, no reboot. Your screen stays on.
- **Unmodified CUDA.** The VM runs NVIDIA's own `libcuda` and `nvidia-smi`, not a reimplementation.
- **Close to host speed.** A 35B LLM runs in the VM at about 85–90 % of the host's speed, with the same number of CPU threads.
- **The VM is not trusted.** The host checks every relayed driver call, in sandboxed worker processes.

> **Experimental.** WARP has been tested on one machine, with an RTX 5070 Ti. It runs CUDA in Linux guests. It does not support Windows guests, and graphics (games, Vulkan) are untested.

[![Demo: a 3D game runs on the host while a 35B LLM answers in the VM, on the same GPU](docs/demo.webp)](https://github.com/vincent-abel/warp/releases/download/v0.1.1/warp-demo.mp4)

<sub>One RTX 5070 Ti: a 3D game on the host (left), a 35B LLM in the VM (right). Commands are typed by a script, and only the model loading is sped up. One answer at 24 tokens/s while the game renders; the [benchmark](#benchmark) adds up 3 parallel requests, with no game. [Full video](https://github.com/vincent-abel/warp/releases/download/v0.1.1/warp-demo.mp4) (50 s, no sound).</sub>

## What it is for

- **Isolate an AI agent or untrusted code** that needs CUDA, in a VM with its own kernel.
- **Run an LLM or Whisper server in a VM** on a homelab machine with a single GPU.
- **Try another distribution or CUDA toolkit** without touching your main system.

If you don't need a VM, use Docker with the NVIDIA Container Toolkit: it is simpler and runs at native speed.

## How it compares

| | Host keeps the GPU | Works with GeForce | Isolation | CUDA in the guest |
|---|---|---|---|---|
| **WARP** | Yes | Yes (RTX 5070 Ti tested) | VM | Yes |
| VFIO passthrough | No | Yes | VM | Yes |
| NVIDIA vGPU | Yes | Not officially | VM | Yes, licensed |
| Docker + NVIDIA toolkit | Yes | Yes | Container, shared kernel | Yes |

## Quick start

This boots a throwaway VM that reads your system disk **read-only**, so there is no disk image to prepare and no driver to install in the VM.

> **For testing only.** This VM can read every file on your system disk. Don't run untrusted code in it: use your own VM for that.

You need:
- an x86-64 Linux host with KVM, and kernel headers (tested on kernel 7.3);
- the NVIDIA driver and the CUDA toolkit (tested with driver 620.73.04);
- QEMU (tested with 11.0.3), `virtiofsd`, `busybox`, `zstd`, `cpio` and a C compiler;
- 16 GiB of free RAM with the default settings (`MEM` in the config file).

```bash
git clone https://github.com/vincent-abel/warp.git && cd warp
cp tests/vm/warp-test.conf tests/vm/warp-test.local.conf
```

Edit `tests/vm/warp-test.local.conf`: set `WARP_USER` to an unprivileged user, and the two `MOK_` paths if Secure Boot is on. Then:

```bash
make -C src/relay abi         # match your NVIDIA driver version
tests/vm/mkinitrd.sh          # build the VM's boot image
tests/vm/host-up.sh           # load the host module, start the relay
sudo GUI=1 tests/vm/run-vm.sh # boot the VM in a window
```

The VM checks the GPU, runs a CUDA program, then leaves you in a shell. Your desktop keeps running on the same card. In the VM window, type:

```bash
chroot /mnt /usr/bin/nvidia-smi   # your GPU, seen from the VM
poweroff -f                       # stop the VM
```

Without `GUI=1`, the VM prints the results in your terminal and powers off by itself, in a few seconds.

To stop everything, once the VM is off:

```bash
tests/vm/host-down.sh
```

To use WARP with your own VM, follow [docs/manual-setup.md](docs/manual-setup.md).

### Let an AI agent do it

Paste this into a coding agent that can run commands on your machine:

```text
Set up WARP on this Linux machine and show me that it works.
WARP shares my NVIDIA GPU with a QEMU/KVM virtual machine.

1. Clone https://github.com/vincent-abel/warp, unless it is already here.
2. Read docs/agent-setup.md in full, then follow it step by step.
3. Check my machine first, and tell me what is missing before changing anything.
4. Ask me before installing packages, using sudo or loading the kernel module.
   Never ask for my password: give me the command to run instead.
5. Do not change my NVIDIA driver, kernel, bootloader or Secure Boot settings.
6. Finish with a short report: what works, what you changed, and how to stop WARP.
7. Then offer to send the result to the project as a GitHub issue, whether it
   worked or not. Show me the exact text first, and post it only if I say yes.
```

The agent follows [docs/agent-setup.md](docs/agent-setup.md), which you can read first. It loads an experimental kernel module, so save your work before you say yes.

## Benchmark

An LLM inference server runs Qwen4-35B-A3B (NVFP4, 19.6 GiB: 12 GiB in VRAM, 7.6 GiB in RAM) and answers 3 requests in parallel. The second run is warm.

| Setup | Run 1 | Run 2 |
|---|---|---|
| Host, engine on 4 cores | 303 tok/s | 404 tok/s |
| **VM, 4 vCPUs** | **265–269 tok/s** | **341–372 tok/s** |
| Host, engine on all 6 cores | 260 tok/s | 333 tok/s |
| VM, 6 vCPUs | 169–191 tok/s | 206–240 tok/s |

Leave CPU cores to the host: on this 6-core machine, 4 vCPUs beat 6.

<sub>RTX 5070 Ti, driver 620.73.04, Intel i5-9600KF, Linux 7.3, QEMU 11.0.3, host desktop on the same GPU. 32K context, greedy decoding, about 3,700 generated tokens in total. Full measurements in [src/relay/README.md](src/relay/README.md).</sub>

## How it works

```mermaid
flowchart LR
    subgraph vm["Virtual machine"]
        app["CUDA application"] --> lib["NVIDIA libraries<br>(unmodified)"]
        lib --> drv["WARP guest driver"]
    end
    subgraph host["Linux host"]
        daemon["WARP relay daemon<br>(checks every call)"] --> nv["NVIDIA kernel driver"]
        desktop["Host desktop"] --> nv
        nv --> gpu["GPU"]
    end
    drv -- "setup calls" --> daemon
    lib == "GPU work, through mapped memory" ==> gpu
```

The guest driver provides the `/dev/nvidia*` devices that NVIDIA's libraries expect, and forwards their calls to the host. A daemon on the host checks each call and replays it on the real driver.

Only setup calls, such as allocations, take that path. Once memory is mapped, the application submits work straight to the GPU, with no copy. During LLM generation, the relay sees about 8 calls a second.

The design, the security model and what each milestone taught us are in [src/relay/README.md](src/relay/README.md).

## Limits

- **Matching versions:** the host driver, the generated ABI header and the NVIDIA libraries in the VM must have the exact same version. Regenerate the header after each driver update.
- **Not supported:** managed memory (`cudaMallocManaged`), CUDA IPC, `fork()` after CUDA starts, and passing NVIDIA file descriptors between guest processes.
- **Not tested:** `cudaHostRegister`, Vulkan and graphics, several VMs at once.
- **GPU errors:** the VM is not notified of asynchronous GPU errors yet.
- **GPU time is not limited:** a VM can slow down the host's own GPU work. Video memory can be capped with `--vram-quota 12G`.
- **Security:** the daemon treats the VM as hostile, but nobody outside the project has audited it. Run its workers as a dedicated user.

## Repository layout

- `src/kernel/`: host kernel module, which provides the virtual PCI device.
- `src/relay/`: guest driver, relay daemon and ABI generator.
- `tests/vm/`: test VM, hostile-guest checks and benchmark scripts.
- `src/guest/`, `src/daemon/`, `src/include/`: an earlier CUDA API prototype. The relay and the tests still use some of its files.

## Report your result

WARP has only been tested on one machine, so **every report helps, including "it works"**. [Open an issue](https://github.com/vincent-abel/warp/issues/new) titled `[Report] <GPU>, driver <version>: works` (or `fails at <step>`), with:

- the output of these commands, run from the repository:

  ```bash
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  uname -r
  grep PRETTY_NAME /etc/os-release
  qemu-system-x86_64 --version | head -n 1
  lscpu | grep 'Model name'
  mokutil --sb-state
  git rev-parse --short HEAD
  ```

- the result of each check: `relay active`, `nvidia-smi`, `vecadd` and `probe`;
- anything you had to install, change or guess;
- if it failed: the step, the error message, and the last 30 lines of `daemon.log` (in the `WORK` directory of your config file).

Issues are public: remove usernames, personal paths, the hostname and the GPU's UUID first. If you used an AI agent, it offers to write the issue for you, and only posts it if you agree.

## License

GPL-3.0 (see [LICENSE](LICENSE)). The two kernel modules are GPL-2.0-only, and some shared headers are dual-licensed: see each file's `SPDX-License-Identifier` line.

*Not affiliated with or endorsed by NVIDIA. NVIDIA's libraries are not included in this repository.*
