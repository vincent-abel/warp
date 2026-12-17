/* SPDX-License-Identifier: (GPL-2.0 OR MIT) */
/*
 * nvpv_relay.h - v2 protocol: relaying the NVIDIA kernel-driver interface
 * (/dev/nvidiactl, /dev/nvidia0, /dev/nvidia-uvm) between the guest driver
 * nvpv_guest.ko and the host daemon nv_relay_daemon.
 *
 * Transport: same BAR2 as v1 (header, 2 rings of 256-byte messages, heap).
 * Each message is a struct nvpv_rmsg; its data (ioctl parameters and
 * embedded buffers) lives in the heap. v1 allows ONE request in flight at
 * a time for the whole VM: the heap belongs to that request.
 *
 * BAR4: mmap window. Host pages (RM sysmem, BAR1, USERD/doorbell) mapped
 * by the daemon are re-exported there by nv_paravirt_mdev.ko; the guest
 * maps them into the application with io_remap_pfn_range. No copies.
 */
#ifndef NVPV_RELAY_H
#define NVPV_RELAY_H

#include "../../include/nvpv_proto.h"

#define NVPV_RELAY_MAGIC   0x59414c52u   /* "RLAY" */
#define NVPV_RELAY_VERSION 1u

/* Device nodes relayed. */
enum nvpv_node {
	NVPV_NODE_CTL = 0,   /* /dev/nvidiactl  (major 195, minor 255) */
	NVPV_NODE_GPU0,      /* /dev/nvidia0    (major 195, minor 0)   */
	NVPV_NODE_UVM,       /* /dev/nvidia-uvm (dynamic major)         */
	NVPV_NODE_MAX
};

enum nvpv_rop {
	NVPV_ROP_HELLO = 1,  /* -> heap: struct nvpv_hello                     */
	NVPV_ROP_OPEN,       /* session, node, tgid                            */
	NVPV_ROP_CLOSE,      /* session                                        */
	NVPV_ROP_IOCTL,      /* session, cmd, arg + aux[] in heap              */
	NVPV_ROP_MMAP,       /* session, offset, len, prot, guest_va
	                        -> window_off, cache                           */
	NVPV_ROP_MUNMAP,     /* session, window_off, len                       */
};

/* Cache type of an exported mapping (guest side: pgprot to apply). */
enum nvpv_cache {
	NVPV_CACHE_WB = 0,
	NVPV_CACHE_WC,
	NVPV_CACHE_UC,
};

#define NVPV_MAX_AUX 4
#define NVPV_MAX_FDS 4
#define NVPV_AUX_PARENT_MAIN 0xffu

/*
 * Embedded buffer: its address in the parameters (u64 at ptr_off inside the
 * parent block: the main block, or another aux) is replaced by the daemon
 * with the address of its local copy.
 */
struct nvpv_raux {
	nvpv_u64 heap_off;
	nvpv_u32 len;
	nvpv_u32 ptr_off;      /* offset of the u64 pointer in the parent block */
	nvpv_u8  parent;       /* NVPV_AUX_PARENT_MAIN or aux index             */
	nvpv_u8  copy_in;      /* 1: content provided by the guest              */
	nvpv_u8  copy_out;     /* 1: content returned to the guest              */
	nvpv_u8  _pad[5];
};

struct nvpv_rmsg {
	nvpv_u32 magic;        /* NVPV_RELAY_MAGIC                               */
	nvpv_u32 op;           /* enum nvpv_rop                                  */
	nvpv_u32 seq;
	nvpv_s32 ret;          /* reply: 0 or -errno (host ioctl/mmap result)    */
	nvpv_u32 session;      /* guest session id (one per open guest file)     */
	nvpv_u32 node;         /* enum nvpv_node (OPEN)                          */
	nvpv_u32 tgid;         /* guest process (OPEN): one host worker per tgid */
	nvpv_u32 cmd;          /* ioctl number as seen by nvidia.ko/nvidia-uvm   */
	nvpv_u64 arg_off;      /* main block in the heap                         */
	nvpv_u32 arg_len;
	nvpv_u32 naux;
	struct nvpv_raux aux[NVPV_MAX_AUX];
	/* int fields (in the main block) holding a guest session id,
	 * which the daemon replaces with the matching host fd. */
	nvpv_u32 fd_off[NVPV_MAX_FDS];
	nvpv_u32 nfd;
	nvpv_u32 prot;         /* MMAP: PROT_READ/WRITE                          */
	nvpv_u64 offset;       /* MMAP: mmap offset (RM cookie)                  */
	nvpv_u64 len;          /* MMAP/MUNMAP                                    */
	nvpv_u64 guest_va;     /* MMAP: guest address (mirrored for UVM)         */
	nvpv_u64 window_off;   /* MMAP reply / MUNMAP: offset in BAR4            */
	nvpv_u32 cache;        /* MMAP reply: enum nvpv_cache                    */
	nvpv_u32 _pad;
};

#ifdef __KERNEL__
static_assert(sizeof(struct nvpv_rmsg) <= NVPV_MSG_SIZE, "nvpv_rmsg too large");
#else
_Static_assert(sizeof(struct nvpv_rmsg) <= NVPV_MSG_SIZE, "nvpv_rmsg too large");
#endif

/* HELLO reply in the heap: what the guest exposes in /proc/driver/nvidia. */
struct nvpv_hello {
	nvpv_u32 relay_version;
	nvpv_u32 _pad;
	char nv_version[64];       /* "620.73.04", checked against the guest's ABI */
	char proc_version[512];    /* host /proc/driver/nvidia/version             */
	char proc_params[4096];    /* host /proc/driver/nvidia/params              */
};

/* Relay limits. */
#define NVPV_MAX_ARG_LEN   (64u << 10)   /* main block           */
#define NVPV_MAX_AUX_LEN   (4u << 20)    /* each embedded buffer */

#endif /* NVPV_RELAY_H */
