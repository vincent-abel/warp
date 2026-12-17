# nvpv relay (v2): GPU-P-style paravirtualisation for NVIDIA on Linux

The VM runs the **unmodified NVIDIA userspace**: `libcuda`, `libnvidia-ml`, `nvidia-smi`, and the inference engine on top. They talk to `/dev/nvidia*` nodes provided by a small guest driver, which relays every call to the host's real NVIDIA driver. This is the same split as Hyper-V GPU-P and WSL2: the vendor userspace in the guest, the vendor kernel driver on the host only.

Status: **M0, M1, M2 and M3 pass** on the RTX 5070 Ti (driver 620.73.04, host kernel 7.3), with the host desktop running on the same GPU the whole time.
- M1: in the VM, the unmodified `nvidia-smi`, loaded from disk, shows the real GPU with live temperature, power and memory.
- M2: in the VM, the real CUDA driver creates a context, loads a PTX module, allocates, copies 2 × 64 MiB, launches a kernel and reads back 16,777,216 correct results. No Xid on the host, reproducible; the whole VM boots, computes and powers off in 1.2 s.

- M3: in a VM with 16 GiB of RAM and 8 vCPUs, an unmodified third-party inference server (a CUDA 13 + cuBLAS engine with a Python front end) loads a 35B mixture-of-experts model (NVFP4, 19.6 GiB) from the host disk, mounted read-only at `/srv/infer/model/`. It places 12.0 GiB on the GPU and 7.6 GiB in VM RAM, is ready after 50 s (weights read at 1.27 GB/s over virtiofs), and answers over its OpenAI API (speeds below). No Xid on the host, and no relay change was needed after M2.

Speed against the same engine on the host, same settings (32K context, greedy, same prompts). The first table uses 6 vCPUs on a 6-core host, which turned out to be too many (see below):

| Load | Host | VM | VM / host |
|---|---|---|---|
| 1 request, code | 159–190 t/s | 137–145 t/s | ~80–90 % |
| 1 request, prose | 115–147 t/s | 90–92 t/s | ~65–80 % |
| 1 request, list (high draft acceptance) | 284–333 t/s | 162–211 t/s | ~60–70 % |
| 3 parallel requests | 333 t/s | 222–240 t/s | ~67–72 % |

What the measurements say:
- **The relay is not on the generation path.** During generation the daemon sees about 8 calls a second, all periodic statistics queries. Work submission and completion go through the mapped doorbell and memory, with no VM exit.
- **The GPU is not the limit, on the host either.** With 3 parallel requests the card averages 128 W on the host and 111 W in the VM, fans at 30 %, out of about 300 W. This model (3B active parameters) is latency-bound at this batch size.
- **The gap is on the CPU side.** The engine computes the experts that do not fit in VRAM on the CPU (about 6 % of them), and its threads synchronise often. In the VM, the 6 vCPUs run at 67–90 % each on a 6-core host that also runs the desktop. KVM sees about 10,000 external-interrupt exits and 5,000 guest timer writes (TSC deadline) a second.
- **Huge pages do not help.** Guest RAM was put on a `huge=always` tmpfs, with `shmem_enabled` set to `advise` for the test, and the backend mapped with `align=2M`; without `align=2M` QEMU's mapping gets no huge pages. 7.8 GiB of guest RAM was then mapped with 2 MiB pages, and the 3-request run gave 191 and 232 t/s, the same as with 4 KiB pages. Address translation is not the limit.
- **The number of CPU threads is what matters, not pinning.** With 3 parallel requests (two runs each; the second run is warm):

| Setup | Run 1 | Run 2 |
|---|---|---|
| VM, 6 vCPUs, not pinned | 169–191 t/s | 222–240 t/s |
| VM, 6 vCPUs pinned 1:1 | 171 t/s | 206 t/s |
| VM, 5 vCPUs pinned to cores 1–5 | 182 t/s | 290 t/s |
| VM, 5 vCPUs, not pinned | 248 t/s | 322 t/s |
| VM, 4 vCPUs pinned to cores 2–5 | 265–268 t/s | 348–372 t/s |
| VM, 4 vCPUs, not pinned | 269 t/s | 341 t/s |
| Host, engine on all 6 cores | 260 t/s | 333 t/s |
| Host, engine on cores 2–5 (`taskset`) | 303 t/s | 404 t/s |

  On this 6-core CPU, the engine is faster with 4 threads than with 6, on the host as well, because it then leaves cores to the desktop and to the threads that feed the GPU. Compared with the same 4-thread setup on the host, the VM reaches about 85–90 % of the host's speed. Pinning brings no measurable gain. Recommendation for a 6-core host: give the VM 4 vCPUs.

## Components

```
VM                                         HOST
┌──────────────────────────────┐           ┌───────────────────────────────────────────┐
│ inference engine / nvidia-smi│           │ nv_relay_daemon (main)                    │
│ NVIDIA userspace 620.73.04   │           │   rings, HELLO, session routing           │
│   (loaded from disk)         │           │   ├─ worker (guest pid 812) ─┐ real fds:  │
│        │ open/ioctl/mmap     │           │   ├─ worker (guest pid 977) ─┼ /dev/nvidia│
│ nvpv_guest.ko                │  BAR2     │   └─ ...                     ┘ ctl,0,uvm  │
│  /dev/nvidiactl  (195:255)   │◄─rings───►│                                           │
│  /dev/nvidia0    (195:0)     │  BAR0     │ nv_paravirt_mdev.ko                       │
│  /dev/nvidia-uvm             │◄doorbell─►│   BAR4 window: re-exports the pages the   │
│  /proc/driver/nvidia/*       │  BAR4     │   workers mapped (sysmem, BAR1, USERD)    │
│        mmap ─────────────────┼──────────►│                                           │
└──────────────────────────────┘ (no exit) │ nvidia.ko / nvidia-uvm.ko (unchanged)     │
                                           └───────────────────────────────────────────┘
```

| File | Role |
|---|---|
| `guest/nvpv_guest.c` | guest driver: device nodes, ioctl relay with fd and pointer translation, mmap through BAR4 |
| `daemon/nv_relay_daemon.c` | host daemon: one worker process per guest process, allowlists, replays on the real nodes |
| `../kernel/nv_paravirt_mdev.c` | host module (brick 1) + BAR4 window: `NVPV_IOC_EXPORT/UNEXPORT` |
| `include/nvpv_relay.h` | relay protocol (messages, embedded buffers, fds) |
| `include/nvpv_nv_abi.h` | **generated**: sizes, offsets and tables of the NVIDIA ABI at the pinned version |
| `tools/gen_nv_abi.{sh,c}` | generator, compiled against NVIDIA's public headers (MIT/GPLv2) |

## The NVIDIA interface, as read in the 620.73.04 sources

- **RM ioctls** (`/dev/nvidiactl`, `/dev/nvidia0`) use `_IOWR('F', nr, size)`, plus `NV_ESC_IOCTL_XFER_CMD` for blocks too big to encode. Most structures are fixed. Three kinds need special handling:
  - **Second-level pointers.** `RM_CONTROL` (`params`/`paramsSize`) and `RM_ALLOC` (`pAllocParms`/`paramsSize`, `pRightsRequested`) point to a block. Some controls point to a third level: RM's own list is `rmapi/embedded_param_copy.c`. We allow 17 read-only queries and refuse 24 (debug, I2C, ACPI, firmware, register access).
  - **File descriptors** in the parameters: `REGISTER_FD`, `ALLOC_MEMORY`, `MAP_MEMORY`, `ALLOC/FREE_OS_EVENT`. The guest turns them into session ids, and the worker turns those into its own fds.
  - **mmap protocol:** `RM_MAP_MEMORY` returns a cookie, then userspace `mmap`s an fd with that offset. Since the worker replays both steps on the same host fds, the cookie stays consistent with no translation.
- **UVM ioctls** (`/dev/nvidia-uvm`) are raw numbers with no size encoded. The generator extracts 63 commands, their sizes and their fd fields (`rmCtrlFd`, `uvmFd`).

## UVM: the feasibility analysis

The risk identified earlier: `nvidia-uvm` binds a VA space to the `mm` of the process that opens it, which on the host would be a daemon process, not the guest app. Here is what the sources show, and the answer in the code:

1. **One worker process per guest process.** Each guest process gets its own host process, holding its own RM and UVM fds. UVM sees one client per `mm`, exactly as on bare metal. It also isolates guest processes from each other, and when a guest process exits, its host process exits too and the driver cleans up.
2. **`cudaMalloc` memory does not need CPU mappings on the host.** `uvm_create_external_range()` and `MAP_EXTERNAL_ALLOCATION` work on GPU VAs. They don't look for a CPU `vma` (`uvm_map_external.c`): the `mm` is only used to clean up HMM blocks. CUDA can therefore place its device allocations at the same addresses as in the guest process, with no conflict in the worker.
3. **HMM is switched off through the relay.** The daemon adds `UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS` to every `UVM_INITIALIZE`, and answers "no" to `UVM_PAGEABLE_MEM_ACCESS`. Without that, the GPU would fault in pages from the worker's memory instead of the guest's (see the security model below).
4. **`mmap` of `/dev/nvidia-uvm`** (semaphore pools, managed memory) is mirrored at the **same address** in the worker (`MAP_FIXED_NOREPLACE`). The worker's address space is almost empty, so collisions are unlikely.
5. **Not supported in v1:**
   - managed memory (`cudaMallocManaged`), because CPU/GPU migrations can't stay coherent with a copy pinned for the guest;
   - CUDA IPC between processes (`OS_UNIX` controls are refused).

   llama.cpp and PyTorch use none of these by default. `cudaMallocHost` / pinned memory is fine: it is RM sysmem, exported through BAR4.

What **only a real run can tell**: whether `cuInit` uses an RM call, a control, or a UVM path the relay refuses. Every refusal is logged (guest `dmesg`, and the daemon with `-v`), so the gaps show up immediately.

## Memory path (BAR4)

1. The guest app calls `mmap(fd, cookie)`.
2. `nvpv_guest` sends `MMAP` to the daemon.
3. The worker does the same `mmap` on its real fd.
4. The worker calls `NVPV_IOC_EXPORT`. The module resolves each page of the worker's mapping:
   - `follow_pfnmap_start` for raw device pages (`VM_IO|VM_PFNMAP`: BAR1, registers, USERD);
   - `pin_user_pages` for sysmem RAM (`vm_insert_page`).

   It records them in the window with the **same cache type** as the original mapping (WB/WC/UC).
5. Back in the guest, `io_remap_pfn_range` maps that slice of BAR4 into the app.

When QEMU and KVM access BAR4, they fault into `nvpv_win_fault`, which inserts the right pfn. GPU work submission (USERD writes and doorbell) then goes straight to the hardware, with no VM exit.

On unmap, the order is guest `munmap`, then `UNEXPORT` (`unmap_mapping_range` on the vfio inode, which also invalidates KVM's EPT entries through the mmu notifiers), then unpin, then the worker's `munmap`. An empty slot maps a private scratch page, so a stale access by the guest cannot crash QEMU.

## Driver version

The NVIDIA userspace in the VM, the generated ABI, and the host driver must all be **the same version**. This is checked at three points:
- the daemon refuses to start if `/proc/driver/nvidia/version` doesn't match the generated ABI;
- the guest driver refuses to bind if the version returned by `HELLO` doesn't match;
- `/proc/driver/nvidia/version` in the guest is the host's.

To change versions:

```bash
make abi NV_VERSION=620.73.04
```

`make abi` fetches **only the public headers** of `NVIDIA/open-gpu-kernel-modules` (into `third_party/`, which is gitignored) and regenerates `include/nvpv_nv_abi.h`.

## Test plan (milestones)

Each milestone below says what it validates.

**M0: transport**
1. Load the host module and the daemon; boot the VM.
2. `modprobe nvpv_guest` in the VM.

Validates: `dmesg` shows "relay active", and `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm` and `/proc/driver/nvidia/version` exist.

**M1: `nvidia-smi` in the VM**

Uses the control path only: RM ioctls plus a few `mmap`s. It validates the relay, the fd translation and the allowlists. Anything refused shows up in `dmesg` or in the daemon log with `-v -v`. That log is the list of what to add.

**M2: `cuInit` + `cuMemAlloc` + `cuLaunchKernel`** (the `vecadd` from v1, built against the real `cuda.h`)

Validates UVM (`INITIALIZE`, `REGISTER_GPU`, `REGISTER_GPU_VASPACE`, `CREATE_EXTERNAL_RANGE`, `MAP_EXTERNAL_ALLOCATION`) and the BAR4 window (USERD, doorbell, pushbuffers).

**M3: inference engine**

llama.cpp built with CUDA in the VM, a small model fully offloaded to the GPU, measuring tokens/s against bare metal. The mini OS is the target here: the same userspace, with the libs loaded from disk.

## What M1 taught us

Each was visible in the logs (guest `dmesg`, daemon `-v -v`) and fixed in the generator, not by hand:

- **RM sizes allocation parameters from its own class table**, not from the `paramsSize` given by userspace (NVML passes 0). The generator now compiles RM's `resource_list.h` into a class → size table (224 classes), used by the guest to copy the block and by the daemon to check it.
- `UVM_INITIALIZE` / `UVM_DEINITIALIZE` are defined with raw numbers in `uvm_linux_ioctl.h`. The first is now relayed; the second is a no-op in nvidia-uvm and answered locally.
- `NV_ESC_NUMA_INFO` is allowed; the daemon blanks the host physical addresses in it.
- Two controls with nested pointers were missing: `NV2080_CTRL_CMD_BUS_GET_INFO` and `NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION`.
- Still failing, as on bare metal: two controls the driver answers `NOT_FOUND` / `NOT_SUPPORTED` for this board, and `NV_ESC_SYS_PARAMS` (`-EBUSY`: the VM's memory block size differs from the host's; it only matters for NUMA-coherent platforms).

Test setup used: the host kernel booted in QEMU with a tiny initramfs (busybox, virtiofs, `nvpv_guest.ko`), then a chroot into the host's root shared **read-only** over virtiofs. The VM therefore runs the host's own NVIDIA userspace from disk, the model planned for the mini OS. The NVIDIA kernel modules are blacklisted in the VM (`module_blacklist=nvidia,...`).

## What M2 taught us

- **CUDA registers its own process memory with RM** (`NV01_MEMORY_SYSTEM_OS_DESCRIPTOR`) during context creation, so this is not optional. The guest pins the pages (`FOLL_LONGTERM`) and sends their guest-physical addresses. The daemon maps those pages from QEMU's guest RAM file (`memory-backend-file,share=on`, daemon option `--guest-ram`) into the worker, merging contiguous runs, and gives that address to RM. The GPU then reads and writes guest RAM directly, with no copy. The daemon only accepts addresses inside that VM's RAM.
- **OS event objects** (`NV01_EVENT_OS_EVENT`) carry an fd in their `data` field, which looks like a pointer. It is translated like the other fds.
- **RM sizes allocation parameters from its own class table.** The generator compiles `resource_list.h` into that table (see M1).
- **`poll()` must be implemented.** Without a handler, Linux reports the fd as always readable. CUDA's event thread took that as a pending RM error event and reset its own channel (Xid 43, `RESETCHANNEL_VERIF_ERROR`), with no GPU fault at all. The guest now answers "no event pending"; relaying real RM events is still to do.
- Also relayed now: `NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO` (RM only records the address as a label) and the cgroup query `MEMACCT_GET_IMPL`.
- **Checked by measurement, not assumed:**
  - KVM honours the guest's cache attributes on BAR4: EPT entries were traced and IPAT = 0 everywhere.
  - The guest sees through BAR4 exactly what the worker sees. A diagnostic option, `verify_maps=1` on the guest module, compares a checksum of each mapping.

Diagnostics kept in the code: `verify_maps=1` (guest), `NVPV_DUMP_CTRL=0x<cmd>` (daemon, dumps one control's result), and `-v -v` (daemon, every call with its RM status).

## Known limits and risks

- **Not yet supported:**
  - RM events: `poll()` always answers "nothing pending". Error notifications (for example after a GPU fault) therefore don't wake the guest app; they have to be relayed (asynchronous notification over MSI).
  - `fork()` in the guest after CUDA is initialised: mappings are `VM_DONTCOPY`.
  - fds passed between guest processes (`SCM_RIGHTS`).
- **Cache attributes on the guest side.** KVM decides the effective memory type of BAR4 for the guest (EPT). WC mappings of BAR1 may end up UC in the guest, which is slower but correct. To measure at M2.
- **One request in flight for the whole VM.** That's fine for the control path. The data path (mmap) doesn't go through the relay.

## Security model

The guest kernel is untrusted: everything the guest driver checks, the daemon checks again. The threat to guard against is the guest making the NVIDIA driver touch **host** memory. A worker runs as the `--user` account, so any read or write of a worker address that the guest chooses, or code execution in a worker, would reach that account. Use a dedicated user with no other files for `--user`.

What the daemon enforces:

- **Every block is copied** out of the shared memory before it is checked, so the guest cannot change it after the check.
- **Allowlists** cover RM escapes and UVM commands, plus a size check for each.
- **No guest pointer reaches the driver.** Each pointer RM follows is either replaced by the address of a checked local copy, or set to NULL. The list of pointers comes from RM itself:
  - `embedded_param_copy.c` for controls;
  - the deprecated `_V2` converters (`GPU_GET_INFO`, `FB_GET_INFO`, `NVDEC/NVENC_GET_CAPS`);
  - the allocation parameters;
  - the OS descriptor page list, which is translated from guest-physical pages.
- **Host-memory paths are refused:**
  - `VID_HEAP_CONTROL` / `ALLOC_OS_DESCRIPTOR`, and `RM_ALLOC` of an OS descriptor, which both pin pages at a user address;
  - memory-list classes (page numbers read from a pointer), the console framebuffer and privileged video memory;
  - `IDLE_CHANNELS`, which reads handle lists from user memory and can stall other clients' channels;
  - the debug, register, I2C, ACPI and firmware controls;
  - `UVM_QUERY_RESIDENCY`, the UVM tools and dma-buf commands.
- **No HMM:** without it, a guest GPU kernel cannot fault in the worker's pages.
- **Sandboxed workers:**
  - `no_new_privs`;
  - Landlock: a worker can open only `/dev/nvidiactl`, `/dev/nvidiaN` and `/dev/nvidia-uvm`, cannot use TCP, and cannot signal processes outside its sandbox.
- **No guest-visible host addresses:** worker addresses are restored before the reply, and NUMA physical addresses are zeroed.

VRAM quota (`--vram-quota`):

- **Accounting.** Each worker keeps the tree of the RM objects its guest process created. Freeing an object frees its children, a dup shares the memory of its source, and a process that exits gives everything back.
- **Shared total.** Workers publish their video memory in a page shared with the main process, so the quota covers the whole VM.
- **What is counted:** `NV01_MEMORY_LOCAL_USER` objects. Allocations explicitly placed in system memory are not counted.
- **Over the quota:** the daemon answers with RM's own `NV_ERR_NO_MEMORY` without calling the driver, so CUDA sees an ordinary out-of-memory error.
- **`VID_HEAP_CONTROL`:** with a quota set, it can only query and free. CUDA does not allocate through it.
- **Test** (`QUOTA_TEST=1`, `tests/vm/guest/quota.sh`). With a 4096 MiB quota:
  - one process gets 3840 MiB (the rest is its CUDA context);
  - a second run gets the same 3840 MiB back;
  - with 2048 MiB held by another process, a process gets 1600 MiB.
- **Under load:** basalt, with its model, runs unchanged under a 14 GiB quota. It holds 13.4 GiB.

How it is tested: `tests/vm/probe.c` plays a hostile guest. The guest driver's `host_policy_test=1` makes it forward the calls it would normally refuse, and each one must come back `EPERM` from the daemon. The method that found these paths: list every user copy (`rmapiParamsCopyIn`, `CopyUser`, `copy_from_user`, `os_lock_user_pages`) in the RM and UVM sources of the pinned version, and match it against the daemon's policy.

Not covered yet:

- GPU-time quotas: a guest's kernels share the GPU with the host's under the driver's normal scheduling.
- Asynchronous error events (`poll()`).
