# Setup guide for AI agents

You are a coding agent, and your user asked you to try WARP on their Linux machine. Follow this page in order. The goal is the test VM of the [README](../README.md): it shows the host's GPU in `nvidia-smi` and passes a CUDA test, while the host desktop keeps running.

WARP loads an experimental kernel module. A bug in it can freeze or crash the machine.

## Rules

1. **Ask before you change the system.** Before step 3, and before installing any package, show the user the exact commands and wait for a yes. Before step 3, also tell them to save their work.
2. **Never handle a password.** If `sudo` needs one, give the user the command to run and ask for its output.
3. **Do not touch these:** the NVIDIA driver, the kernel, the bootloader, and the Secure Boot settings. Do not create or enrol a signing key. If one of them blocks the setup, stop and explain.
4. **Do not bypass a check.** If WARP refuses a version or a call, report it. Do not edit the source to get past it.
5. **Stop on a crash sign.** If `sudo dmesg` shows a kernel `Oops`, `BUG` or a new NVIDIA `Xid` line, do not retry. Do not run `host-down.sh` either: show the lines to the user.
6. **Run nothing else in the test VM.** It can read every file on the host's system disk.

## 1. Check the machine (read-only)

Run the commands from the root of the repository.

| Check | Command | Expected |
|---|---|---|
| Architecture | `uname -m` | `x86_64` |
| Virtual machine support | `ls -l /dev/kvm` | the device exists |
| NVIDIA driver | `cat /proc/driver/nvidia/version` | a version; tested with 620.73.04 |
| Kernel headers | `ls -d /lib/modules/$(uname -r)/build` | the directory exists |
| Kernel modules | `modinfo -n vfio mdev vfio_iommu_type1` | three results |
| virtiofs module | `ls /lib/modules/$(uname -r)/kernel/fs/fuse/virtiofs.ko.zst` | the file exists |
| Tools | `command -v qemu-system-x86_64 busybox zstd cpio gzip git make cc` | a path for each |
| virtiofsd | `ls /usr/libexec/virtiofsd /usr/lib/virtiofsd /usr/lib/qemu/virtiofsd` | at least one exists; keep the config default, `/usr/libexec/virtiofsd`, if it is there |
| CUDA headers | `ls ${CUDA_HOME:-/usr/local/cuda}/include/cuda.h` | the file exists |
| Free RAM | `free -g` | more than 16 GiB available, or lower `MEM` in step 2 |
| Secure Boot | `mokutil --sb-state` | see below |
| Leftovers | `grep nv_paravirt_mdev /proc/modules` | nothing; otherwise WARP is already running: ask the user before you run step 5 |

Tell the user what is missing, with the packages to install for their distribution.

If Secure Boot is **on**, the module must be signed with a key that is already enrolled on this machine. Ask the user for the paths of the key and the certificate. If they have none, stop: this setup cannot continue. Check the certificate with `mokutil --test-key <certificate>`: it must say `is already enrolled`. A line about the `kernel trusted keyring` before that is harmless.

If the driver, the kernel or the card differs from the tested ones (RTX 5070 Ti, driver 620.73.04, kernel 7.3), tell the user that the combination is untested, then continue if they agree.

## 2. Configure and build (no root)

```bash
cp -n tests/vm/warp-test.conf tests/vm/warp-test.local.conf
```

Edit `tests/vm/warp-test.local.conf`, and only that file:

- `WARP_USER`: an existing unprivileged user. A dedicated one is safer. The user's own account works for this test, if they agree.
- `VIRTIOFSD`: the path found in step 1.
- `MOK_KEY` and `MOK_CERT`: the paths given by the user if Secure Boot is on, empty otherwise.
- `MEM`: `16G` by default. Below 2.75 GiB, leave `RAM_LOW` empty.

Leave the `ENGINE_DIR` and `MODEL_` settings alone: they are for the benchmark.

If the CUDA toolkit is not in `/usr/local/cuda`, run `export CUDA_HOME=<path>` in the same shell first. Then build:

```bash
make -C src/relay abi
make -C src/kernel
make -C src/relay
tests/vm/mkinitrd.sh
```

`make abi` downloads NVIDIA's public kernel headers from GitHub. The last command must print `built …/initrd.gz`. Warnings about the compiler, `pahole`, BTF or `is not a commit` are harmless.

## 3. Start the host side (root, ask first)

Save the kernel log first, to recognise new errors later. Old `Xid` lines from other programs are common.

```bash
sudo dmesg > /tmp/warp-dmesg-before.txt
tests/vm/host-up.sh
```

This script calls `sudo` itself. It loads the kernel module, creates the virtual device and starts the relay daemon. Then read `daemon.log` in the `WORK` directory of the config file. It must contain `relay ready`.

## 4. Boot the test VM (root)

```bash
sudo tests/vm/run-vm.sh
```

The VM runs its checks and powers off by itself. The setup works if the output has all of these:

- `relay active`
- `nvidia-smi rc=0`, just after a line that names the user's GPU
- `vecadd rc=0`
- `probe rc=0`: the host refused every dangerous call

These messages are harmless: `module verification failed` in the VM (its driver is not signed, and does not need to be), and QEMU's warnings about error recovery and `VFIO dma-buf`.

Then check that the host kernel has no new error (rule 5):

```bash
sudo dmesg | diff /tmp/warp-dmesg-before.txt - | grep -E '^>.*(Xid|Oops|BUG)'
```

It must print nothing.

To let the user look around in a window, give them this command to run from their desktop session. They type `poweroff -f` in the VM to stop it.

```bash
sudo GUI=1 tests/vm/run-vm.sh
```

## 5. Stop everything

Once the VM is off:

```bash
tests/vm/host-down.sh
```

It must print `host down`. Two things stay behind, and both are harmless: the `WORK` directory (logs and build files, some owned by root), and the standard `vfio` and `mdev` kernel modules, until the next reboot.

## If something fails

| Symptom | Likely cause |
|---|---|
| `insmod`: `Key was rejected by service` | Secure Boot is on and the module is not signed with an enrolled key |
| `regenerate the ABI` in `daemon.log` | The driver version changed: run `make -C src/relay abi`, then `make -C src/relay` and `tests/vm/mkinitrd.sh` again |
| `unknown user` in `daemon.log` | `WARP_USER` does not exist |
| `nv_relay_daemon is not attached on the host` in the VM | The daemon stopped: read `daemon.log` |
| `virtiofs mount FAILED` in the VM | Wrong `VIRTIOFSD` path: read `virtiofsd.log` in the `WORK` directory |

Try one fix at a time. After two failed attempts at the same step, run step 5 and report.

## Report to the user

Say whether each of the four checks of step 4 passed, what you installed or changed, and whether WARP is still running.

## Offer to send the result to the project

Do this after the report, **whether the setup worked or failed**. WARP has been tested on very few machines, so both results are useful. It is an offer: the user decides, and "no" ends the matter.

1. **Ask** the user if they want to share the result as a public GitHub issue.
2. **If they say yes, write the issue** with the title and the content listed in [Report your result](../README.md#report-your-result). Say that an AI agent ran the setup.
3. **Clean it.** Remove usernames, home and key paths, the hostname, IP addresses and the GPU's UUID. Never include the signing key, or a whole log file.
4. **Show the exact title and text**, and ask if you may post it. The yes of point 1 is not enough.
5. **Post it only after that second yes**, from the user's own account:

   ```bash
   gh issue create --repo vincent-abel/warp --title "<title>" --body-file <file>
   ```

   If `gh` is missing or not signed in, do not install it or sign in. Give the user the text and this link: https://github.com/vincent-abel/warp/issues/new

If the same problem already has an open issue, tell the user and offer to add a comment there instead.
