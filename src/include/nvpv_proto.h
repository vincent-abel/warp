/* SPDX-License-Identifier: (GPL-2.0 OR MIT) */
/*
 * nvpv_proto.h - Protocol shared by:
 *   - the host kernel module (nv_paravirt_mdev.ko)
 *   - the host daemon        (nv_virt_daemon)
 *   - the guest library      (replacement libcuda.so.1)
 *
 * This file only uses fixed-size types: it compiles in kernel space
 * (<linux/types.h>) as well as in user space (<stdint.h>).
 *
 * Virtual PCI device shown to the guest:
 *
 *   BAR0  4 KiB, trapped MMIO (each access = VM exit -> QEMU -> module)
 *         control registers, including the doorbell.
 *   BAR2  N MiB, 64-bit prefetchable, direct mmap (no VM exit)
 *         = memory shared by guest and daemon: header, 2 rings, heap.
 *
 * BAR2 layout:
 *
 *   0x00000  struct nvpv_shm_hdr       (1 page)
 *   0x00200  struct nvpv_evt_ring      (inside page 0) host -> guest
 *   0x01000  command ring              (NVPV_RING_ENTRIES x 256 bytes) guest -> host
 *   0x11000  response ring             (NVPV_RING_ENTRIES x 256 bytes) host  -> guest
 *   0x21000  data heap                 (rest of the BAR)
 */
#ifndef NVPV_PROTO_H
#define NVPV_PROTO_H

#ifdef __KERNEL__
#include <linux/build_bug.h>
#include <linux/stddef.h>
#include <linux/types.h>
#define NVPV_STATIC_ASSERT(c, m) static_assert(c, m)
typedef __u8  nvpv_u8;
typedef __u32 nvpv_u32;
typedef __s32 nvpv_s32;
typedef __u64 nvpv_u64;
#else
#include <stddef.h>
#include <stdint.h>
#define NVPV_STATIC_ASSERT(c, m) _Static_assert(c, m)
typedef uint8_t  nvpv_u8;
typedef uint32_t nvpv_u32;
typedef int32_t  nvpv_s32;
typedef uint64_t nvpv_u64;
#endif

/*
 * PCI IDs. 0x1b36 is the "Red Hat, Inc." vendor used by QEMU devices;
 * 0x00f0 is not assigned there so far.
 * Laboratory use only: change it before any wide distribution.
 */
#define NVPV_PCI_VENDOR_ID      0x1b36
#define NVPV_PCI_DEVICE_ID      0x00f0
#define NVPV_PCI_CLASS          0x038000   /* Display controller, other */

#define NVPV_MAGIC              0x5650564eu /* "NVPV" in little-endian */
#define NVPV_VERSION            1u

/* ---------------------------------------------------------------- BAR0 */
#define NVPV_BAR0_SIZE          0x1000

#define NVPV_REG_MAGIC          0x00 /* RO  NVPV_MAGIC                         */
#define NVPV_REG_VERSION        0x04 /* RO  NVPV_VERSION                       */
#define NVPV_REG_SHM_SIZE_LO    0x08 /* RO  size of BAR2                       */
#define NVPV_REG_SHM_SIZE_HI    0x0c /* RO                                     */
#define NVPV_REG_DOORBELL       0x10 /* WO  any write wakes the daemon         */
#define NVPV_REG_IRQ_STATUS     0x14 /* RO  pending interrupt bits             */
#define NVPV_REG_IRQ_ACK        0x18 /* WO  writing 1 clears the bit           */
#define NVPV_REG_HOST_STATUS    0x1c /* RO  NVPV_HOST_*                        */

#define NVPV_IRQ_RSP            (1u << 0) /* responses available */
#define NVPV_IRQ_EVENT          (1u << 1) /* RM events: event ring */
#define NVPV_HOST_DAEMON_READY  (1u << 0) /* a daemon is attached */

/* ---------------------------------------------------------------- BAR2 */
#define NVPV_RING_ENTRIES       256u                /* power of 2 */
#define NVPV_MSG_SIZE           256u
#define NVPV_HDR_OFF            0x00000u
#define NVPV_CMD_RING_OFF       0x01000u
#define NVPV_RSP_RING_OFF       (NVPV_CMD_RING_OFF + NVPV_RING_ENTRIES * NVPV_MSG_SIZE)
#define NVPV_HEAP_OFF           (NVPV_RSP_RING_OFF + NVPV_RING_ENTRIES * NVPV_MSG_SIZE)

/*
 * Shared memory header. Each index has its own cache line (64 bytes) and
 * a single writer:
 *   cmd_head: guest     cmd_tail: daemon
 *   rsp_head: daemon    rsp_tail: guest
 * Indices are free-running counters (u32); position = idx & (N-1).
 * Producer: writes the entry, then publishes head with a release barrier.
 * Consumer: reads head with acquire, consumes, publishes tail with release.
 */
struct nvpv_shm_hdr {
	nvpv_u32 magic;
	nvpv_u32 version;
	nvpv_u32 ring_entries;
	nvpv_u32 msg_size;
	nvpv_u64 cmd_ring_off;
	nvpv_u64 rsp_ring_off;
	nvpv_u64 heap_off;
	nvpv_u64 heap_size;
	/* Incremented by the kernel on each device reset (VM reboot): the
	 * daemon then frees all the guest's GPU resources. */
	nvpv_u32 generation;
	nvpv_u32 _pad0[5];
	/* 64 */ nvpv_u32 cmd_head; nvpv_u32 _pad1[15];
	/* 128 */ nvpv_u32 cmd_tail; nvpv_u32 _pad2[15];
	/* 192 */ nvpv_u32 rsp_head; nvpv_u32 _pad3[15];
	/* 256 */ nvpv_u32 rsp_tail; nvpv_u32 _pad4[15];
};

/*
 * RM event ring (host -> guest), in page 0 of BAR2, after the header.
 * Each entry is the id of the guest session whose host fd became readable
 * (pending RM OS event). The daemon writes the entry, publishes head
 * (release), then raises NVPV_IRQ_EVENT; the guest reads head (acquire),
 * consumes, publishes tail (release). Free-running indices (u32),
 * position = idx & mask. Ring full: the event is lost and drop is
 * incremented (the guest must then wake all its sessions).
 * The daemon (re)initialises the ring when it starts and on each reset.
 */
#define NVPV_EVT_MAGIC        0x544e5645u /* "EVNT" */
#define NVPV_EVT_RING_OFF     0x200u
#define NVPV_EVT_RING_ENTRIES 256u        /* power of 2 */

struct nvpv_evt_ring {
	nvpv_u32 magic;     /* written by daemon on init: NVPV_EVT_MAGIC */
	nvpv_u32 mask;      /* NVPV_EVT_RING_ENTRIES - 1 */
	nvpv_u32 head;      /* daemon producer, release store */
	nvpv_u32 tail;      /* guest consumer, release store */
	nvpv_u32 drop;      /* incremented by daemon when ring full */
	nvpv_u32 _pad[11];  /* 64-byte header */
	nvpv_u32 sessions[NVPV_EVT_RING_ENTRIES];
};

NVPV_STATIC_ASSERT((NVPV_EVT_RING_ENTRIES & (NVPV_EVT_RING_ENTRIES - 1)) == 0,
		   "NVPV_EVT_RING_ENTRIES must be a power of 2");
NVPV_STATIC_ASSERT(sizeof(struct nvpv_shm_hdr) <= NVPV_EVT_RING_OFF,
		   "event ring overlaps struct nvpv_shm_hdr");
NVPV_STATIC_ASSERT(sizeof(struct nvpv_evt_ring) == 64u + 4u * NVPV_EVT_RING_ENTRIES,
		   "struct nvpv_evt_ring layout");
NVPV_STATIC_ASSERT(NVPV_EVT_RING_OFF + sizeof(struct nvpv_evt_ring) <= NVPV_CMD_RING_OFF,
		   "event ring overlaps the command ring");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, magic) == 0, "nvpv_evt_ring.magic");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, mask) == 4, "nvpv_evt_ring.mask");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, head) == 8, "nvpv_evt_ring.head");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, tail) == 12, "nvpv_evt_ring.tail");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, drop) == 16, "nvpv_evt_ring.drop");
NVPV_STATIC_ASSERT(offsetof(struct nvpv_evt_ring, sessions) == 64, "nvpv_evt_ring.sessions");

/*
 * Message (command or response), fixed 256 bytes.
 *  - command:  opcode, seq, ctx (current context handle), a[] = arguments
 *  - response: same opcode/seq, status = CUresult, a[] = return values
 * Large data goes through the heap: a[i] is then an offset from the start
 * of the heap, and a[i+1] a length.
 */
#define NVPV_MSG_NARGS 29
struct nvpv_msg {
	nvpv_u32 opcode;
	nvpv_u32 seq;
	nvpv_s32 status;
	nvpv_u32 flags;
	nvpv_u64 ctx;
	nvpv_u64 a[NVPV_MSG_NARGS];
};

/* Maximum number of CUDA kernel parameters returned by GET_FUNCTION. */
#define NVPV_MAX_KPARAMS 26

enum nvpv_opcode {
	NVPV_OP_NOP = 0,
	NVPV_OP_INIT,               /* a0=flags                                   */
	NVPV_OP_DRIVER_VERSION,     /* -> a0=version                              */
	NVPV_OP_DEVICE_COUNT,       /* -> a0=count                                */
	NVPV_OP_DEVICE_GET,         /* a0=ordinal -> a0=device                    */
	NVPV_OP_DEVICE_NAME,        /* a0=dev a1=heap_off a2=len                  */
	NVPV_OP_DEVICE_TOTAL_MEM,   /* a0=dev -> a0=bytes                         */
	NVPV_OP_DEVICE_ATTRIBUTE,   /* a0=attrib a1=dev -> a0=value               */
	NVPV_OP_CTX_CREATE,         /* a0=flags a1=dev -> a0=ctx handle           */
	NVPV_OP_CTX_DESTROY,        /* a0=ctx handle                              */
	NVPV_OP_CTX_SYNCHRONIZE,    /* ctx                                        */
	NVPV_OP_MODULE_LOAD_DATA,   /* a0=heap_off a1=len -> a0=module handle     */
	NVPV_OP_MODULE_UNLOAD,      /* a0=module handle                           */
	NVPV_OP_MODULE_GET_FUNCTION,/* a0=module a1=name_off a2=name_len
	                               -> a0=func handle a1=nparams a2..=sizes    */
	NVPV_OP_MEM_ALLOC,          /* a0=size -> a0=dptr                         */
	NVPV_OP_MEM_FREE,           /* a0=dptr                                    */
	NVPV_OP_MEMCPY_HTOD,        /* a0=dptr a1=heap_off a2=size                */
	NVPV_OP_MEMCPY_DTOH,        /* a0=heap_off a1=dptr a2=size                */
	NVPV_OP_LAUNCH_KERNEL,      /* a0=func a1..3=grid a4..6=block a7=shmem
	                               a8=params_off a9=params_len a10=nparams   */
	NVPV_OP_MEM_GET_INFO,       /* -> a0=free a1=total (quota applied)        */
	NVPV_OP_MAX
};

#endif /* NVPV_PROTO_H */
