// SPDX-License-Identifier: GPL-3.0-only
/*
 * nv_relay_daemon.c - Host side of the v2 relay.
 *
 * Replays on the REAL /dev/nvidiactl, /dev/nvidia0 and /dev/nvidia-uvm the
 * calls that the unmodified NVIDIA userspace makes inside the VM, received
 * through nvpv_guest.ko and the virtual PCI device.
 *
 * Process model (the core of the UVM approach):
 *
 *   main process     : rings, doorbell, HELLO, routes sessions -> workers
 *   1 worker / guest process (tgid): holds the host fds of that guest process
 *
 * nvidia-uvm binds a VA space to the mm of the process that opens it. With
 * one worker per guest process, each guest process has its own host mm, as
 * on bare metal. Device-memory ranges (cudaMalloc: CREATE_EXTERNAL_RANGE,
 * MAP_EXTERNAL_ALLOCATION) do not require a CPU mapping in that mm. The
 * rare mmaps of /dev/nvidia-uvm are mirrored at the SAME address
 * (MAP_FIXED_NOREPLACE) in the worker, which is almost empty.
 *
 * Security: the guest kernel is untrusted.
 *  - every block is copied out of the shared memory before use;
 *  - allowlist of RM escapes / controls / UVM commands (generated tables);
 *  - embedded pointers that are not declared are forced to NULL: RM can
 *    never be made to read or write an arbitrary worker address;
 *  - fds come only from this worker's session table;
 *  - workers run as an unprivileged user (--user), as an ordinary local
 *    CUDA client: nvidia.ko applies its own checks to them.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <grp.h>
#include <poll.h>
#include <pthread.h>
#include <pwd.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/landlock.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../../include/nvpv_uapi.h"
#include "../include/nvpv_relay.h"
#include "../include/nvpv_nv_abi.h"

#define MAX_WORKERS        64
#define MAX_SESSIONS       4096
#define MAX_WSESS          1024
#define MAX_MAPS           8192

/* ------------------------------------------------------------- journal */

static int g_verbose;
static uint32_t g_dump_ctrl;   /* NVPV_DUMP_CTRL, diagnostics only */

static void logmsg(int lvl, const char *fmt, ...)
{
	va_list ap;

	if (lvl > g_verbose)
		return;
	va_start(ap, fmt);
	fprintf(stderr, "nv_relay_daemon[%d]: ", getpid());
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static void hexdump(const char *what, const uint8_t *p, uint32_t len)
{
	if (g_verbose < 1)
		return;
	for (uint32_t i = 0; i < len; i += 16) {
		char line[80];
		int n = 0;
		bool zero = true;

		for (uint32_t j = i; j < i + 16 && j < len; j++)
			zero &= !p[j];
		if (zero && i)
			continue;   /* only non-zero lines (and the first) */

		for (uint32_t j = i; j < i + 16 && j < len; j++)
			n += snprintf(line + n, sizeof(line) - n, "%02x ", p[j]);
		logmsg(1, "  %s +%03x: %s", what, i, line);
	}
}

/* --------------------------------------------------------- shared memory */

struct shm {
	uint8_t *base;
	uint64_t size;
	struct nvpv_shm_hdr *hdr;
	struct nvpv_msg *cmd, *rsp;
	uint8_t *heap;
	uint64_t heap_size;
};

static struct shm S;
static int g_ctl_fd = -1;          /* /dev/nvpv, inherited by workers */

/* RM event relay: the BAR2 event ring (main is its only producer) and the
 * pipe through which the workers hand main the sessions with an event. */
static struct nvpv_evt_ring *g_evt;
static int g_evt_pipe[2] = { -1, -1 };
static int g_gpu_minor;            /* guest /dev/nvidia0 -> host /dev/nvidia<N> */

/* Guest RAM, shared with QEMU (memory-backend-file,share=on). Guest-physical
 * [0, low) is file [0, low); [4 GiB, ...) is file [low, size). */
static int g_ram_fd = -1;
static uint64_t g_ram_size, g_ram_low;

static bool gpa_to_off(uint64_t gpa, uint64_t *off)
{
	if (gpa < g_ram_low)
		*off = gpa;
	else if (gpa >= (4ULL << 30) && gpa - (4ULL << 30) < g_ram_size - g_ram_low)
		*off = gpa - (4ULL << 30) + g_ram_low;
	else
		return false;
	return *off + 4096 <= g_ram_size;
}

static bool heap_ok(uint64_t off, uint64_t len)
{
	return off <= S.heap_size && len <= S.heap_size - off;
}

static uint32_t load_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void store_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }

/* =================================================================== */
/*                               WORKER                                 */
/* =================================================================== */

/* nevt: OS events registered through this session (NV_ESC_ALLOC_OS_EVENT
 * issued on it); while non-zero, its fd is watched for RM events. */
struct wsess { uint32_t id; uint32_t node; int fd; uint32_t nevt; };
struct wmap  { uint32_t session; uint64_t window_off, len; void *va; };

static struct wsess W_sess[MAX_WSESS];
static struct wmap  W_map[MAX_MAPS];

/* OS descriptors: guest pages mapped from the RAM file, handed to RM. */
struct wosd { uint32_t session, hroot, hobj; void *va; size_t len; };
static struct wosd W_osd[MAX_MAPS];

struct lbuf {
	uint8_t *p;
	uint32_t len;
};

/* ------------------------------------------------------- VRAM accounting
 *
 * The quota is per VM: every worker publishes the video memory its guest
 * process holds in a page shared with the main process (mapped before any
 * fork), and checks the VM total before each allocation. Requests are
 * handled one at a time for the whole VM, so check and update cannot race.
 *
 * What counts: video memory objects (NV01_MEMORY_LOCAL_USER), which is
 * where cudaMalloc and model weights live. Memory RM allocates on its own
 * for channels, contexts and page tables is not counted (tens of MiB).
 *
 * To know what a free releases, each worker keeps the tree of the objects
 * its guest process created: freeing an object frees its children, and a
 * dup shares the memory of its source until the last handle is gone.
 */
struct vram_shared {
	uint64_t quota;                 /* bytes, 0 = no quota */
	uint64_t used[MAX_WORKERS];     /* bytes held by each worker */
};
static struct vram_shared *g_vram;
static int W_slot;                      /* this worker's index in used[] */

struct wobj { uint32_t client, parent, handle; int grp; };
struct wgrp { uint64_t bytes; uint32_t refs; };
static struct wobj *W_obj;
static size_t W_nobj, W_capobj;
static struct wgrp *W_grp;
static size_t W_ngrp;
static uint64_t W_vram;

static uint64_t vm_vram(void)
{
	uint64_t sum = 0;

	for (int i = 0; i < MAX_WORKERS; i++)
		sum += __atomic_load_n(&g_vram->used[i], __ATOMIC_RELAXED);
	return sum;
}

static void vram_publish(void)
{
	__atomic_store_n(&g_vram->used[W_slot], W_vram, __ATOMIC_RELAXED);
	logmsg(2, "VRAM: guest process %llu MiB, VM %llu MiB", (unsigned long long)(W_vram >> 20),
	       (unsigned long long)(vm_vram() >> 20));
}

static int grp_new(uint64_t bytes)
{
	size_t g = 0;
	uint64_t total;

	if (__builtin_add_overflow(W_vram, bytes, &total))
		return -1;
	while (g < W_ngrp && W_grp[g].refs)
		g++;
	if (g == W_ngrp) {
		struct wgrp *n = realloc(W_grp, (W_ngrp + 64) * sizeof(*n));

		if (!n)
			return -1;
		memset(n + W_ngrp, 0, 64 * sizeof(*n));
		W_grp = n;
		W_ngrp += 64;
	}
	W_grp[g] = (struct wgrp){ .bytes = bytes, .refs = 0 };
	W_vram = total;
	vram_publish();
	return (int)g;
}

static void grp_put(int g)
{
	if (g < 0 || --W_grp[g].refs)
		return;
	W_vram -= W_grp[g].bytes;
	W_grp[g].bytes = 0;
	vram_publish();
}

static struct wobj *obj_find(uint32_t client, uint32_t handle)
{
	for (size_t i = 0; i < W_nobj; i++)
		if (W_obj[i].client == client && W_obj[i].handle == handle)
			return &W_obj[i];
	return NULL;
}

static void obj_add(uint32_t client, uint32_t parent, uint32_t handle, int grp)
{
	if (W_nobj == W_capobj) {
		size_t cap = W_capobj ? W_capobj * 2 : 1024;
		struct wobj *n = realloc(W_obj, cap * sizeof(*n));

		if (!n) {
			/* Out of host memory: keep the bytes counted rather than lose them. */
			logmsg(0, "VRAM accounting: object table full");
			return;
		}
		W_obj = n;
		W_capobj = cap;
	}
	W_obj[W_nobj++] = (struct wobj){ client, parent, handle, grp };
	if (grp >= 0)
		W_grp[grp].refs++;
}

/* RM_FREE of (client, handle): the object and everything below it. */
static void obj_free(uint32_t client, uint32_t handle)
{
	uint32_t *dead = NULL;
	size_t ndead = 0, cap = 0, k = 0;
	bool changed = true;

	/* Handles of the subtree, collected breadth first. */
	while (changed) {
		changed = false;
		for (size_t i = 0; i < W_nobj; i++) {
			struct wobj *o = &W_obj[i];
			bool in = false;

			if (o->client != client)
				continue;
			if (handle == client || o->handle == handle) {
				in = true;
			} else {
				for (size_t d = 0; d < ndead && !in; d++)
					in = o->parent == dead[d];
			}
			if (!in)
				continue;
			for (size_t d = 0; d < ndead && in; d++)
				in = dead[d] != o->handle;
			if (!in)
				continue;
			if (ndead == cap) {
				uint32_t *n = realloc(dead, (cap ? cap * 2 : 16) * sizeof(*n));

				if (!n)
					break;
				dead = n;
				cap = cap ? cap * 2 : 16;
			}
			dead[ndead++] = o->handle;
			changed = handle != client;   /* a whole client needs one pass */
		}
	}
	for (size_t i = 0; i < W_nobj; i++) {
		struct wobj *o = &W_obj[i];
		bool gone = false;

		for (size_t d = 0; o->client == client && d < ndead && !gone; d++)
			gone = dead[d] == o->handle;
		if (gone)
			grp_put(o->grp);
		else
			W_obj[k++] = *o;
	}
	W_nobj = k;
	free(dead);
}

/* Video memory an allocation would add (0 if none), from what RM reads. */
static uint64_t vram_request(const struct nvpv_rmsg *m, const uint8_t *mainb, uint32_t mlen,
			     const struct lbuf *aux)
{
	if (m->cmd == NVPV_NV_ESC_RM_ALLOC) {
		bool v21 = mlen == NVPV_SZ_NVOS21_PARAMETERS;
		uint32_t cls = rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hClass :
						     NVPV_OFF_NVOS64_PARAMETERS_hClass));
		uint32_t poff = v21 ? NVPV_OFF_NVOS21_PARAMETERS_pAllocParms :
				      NVPV_OFF_NVOS64_PARAMETERS_pAllocParms;

		if (cls != NVPV_NV01_MEMORY_LOCAL_USER)
			return 0;
		for (uint32_t i = 0; i < m->naux; i++) {
			uint32_t attr;

			if (m->aux[i].parent != NVPV_AUX_PARENT_MAIN || m->aux[i].ptr_off != poff ||
			    aux[i].len != NVPV_SZ_NV_MEMORY_ALLOCATION_PARAMS)
				continue;
			attr = rd32(aux[i].p + NVPV_OFF_NV_MEMORY_ALLOCATION_PARAMS_attr);
			if (((attr >> NVPV_NVOS32_ATTR_LOCATION_SHIFT) & NVPV_NVOS32_ATTR_LOCATION_MASK) ==
			    NVPV_NVOS32_ATTR_LOCATION_PCI)
				return 0;   /* system memory */
			return rd64(aux[i].p + NVPV_OFF_NV_MEMORY_ALLOCATION_PARAMS_size);
		}
		return 0;
	}
	if (m->cmd == NVPV_NV_ESC_RM_ALLOC_MEMORY &&
	    rd32(mainb + NVPV_OFF_NVOS02FD_hClass) == NVPV_NV01_MEMORY_LOCAL_USER) {
		uint64_t limit = rd64(mainb + NVPV_OFF_NVOS02FD_limit);

		return limit == UINT64_MAX ? UINT64_MAX : limit + 1;
	}
	return 0;
}

/* After a successful call: record the objects it created or freed. */
static void vram_track(const struct nvpv_rmsg *m, const uint8_t *mainb, uint32_t mlen,
		       const struct lbuf *aux, uint64_t want)
{
	int grp = -1;

	switch (m->cmd) {
	case NVPV_NV_ESC_RM_ALLOC: {
		bool v21 = mlen == NVPV_SZ_NVOS21_PARAMETERS;
		uint32_t cls = rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hClass :
						     NVPV_OFF_NVOS64_PARAMETERS_hClass));
		uint32_t h = rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hObjectNew :
						   NVPV_OFF_NVOS64_PARAMETERS_hObjectNew));

		if (rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_status :
				       NVPV_OFF_NVOS64_PARAMETERS_status)))
			return;
		if (cls == NVPV_NV01_ROOT || cls == NVPV_NV01_ROOT_NON_PRIV ||
		    cls == NVPV_NV01_ROOT_CLIENT) {
			obj_add(h, h, h, -1);
			return;
		}
		if (want) {
			/* RM returns the size it actually allocated. */
			uint64_t got = vram_request(m, mainb, mlen, aux);

			grp = grp_new(got > want ? got : want);
			if (grp < 0)
				logmsg(0, "VRAM accounting: group table full");
		}
		obj_add(rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hRoot :
					    NVPV_OFF_NVOS64_PARAMETERS_hRoot)),
			rd32(mainb + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hObjectParent :
					    NVPV_OFF_NVOS64_PARAMETERS_hObjectParent)), h, grp);
		return;
	}
	case NVPV_NV_ESC_RM_ALLOC_MEMORY:
		if (rd32(mainb + NVPV_OFF_NVOS02FD_status))
			return;
		if (want) {
			grp = grp_new(want);
			if (grp < 0)
				logmsg(0, "VRAM accounting: group table full");
		}
		obj_add(rd32(mainb + NVPV_OFF_NVOS02FD_hRoot),
			rd32(mainb + NVPV_OFF_NVOS02FD_hObjectParent),
			rd32(mainb + NVPV_OFF_NVOS02FD_hObjectNew), grp);
		return;
	case NVPV_NV_ESC_RM_ALLOC_OBJECT:
		if (rd32(mainb + NVPV_OFF_NVOS05_PARAMETERS_status))
			return;
		obj_add(rd32(mainb + NVPV_OFF_NVOS05_PARAMETERS_hRoot),
			rd32(mainb + NVPV_OFF_NVOS05_PARAMETERS_hObjectParent),
			rd32(mainb + NVPV_OFF_NVOS05_PARAMETERS_hObjectNew), -1);
		return;
	case NVPV_NV_ESC_RM_DUP_OBJECT: {
		const struct wobj *src;

		if (rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_status))
			return;
		src = obj_find(rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_hClientSrc),
			       rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_hObjectSrc));
		obj_add(rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_hClient),
			rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_hParent),
			rd32(mainb + NVPV_OFF_NVOS55_PARAMETERS_hObject), src ? src->grp : -1);
		return;
	}
	case NVPV_NV_ESC_RM_FREE:
		if (rd32(mainb + NVPV_OFF_NVOS00_PARAMETERS_status))
			return;
		obj_free(rd32(mainb + NVPV_OFF_NVOS00_PARAMETERS_hRoot),
			 rd32(mainb + NVPV_OFF_NVOS00_PARAMETERS_hObjectOld));
		return;
	}
}

/* Maps the guest pages listed in gpa[] at a fresh address of this worker,
 * merging physically contiguous runs into one mapping. */
static void *osd_map(const uint64_t *gpa, size_t n)
{
	uint8_t *base;

	if (g_ram_fd < 0)
		return NULL;
	base = mmap(NULL, n * 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (base == MAP_FAILED)
		return NULL;
	for (size_t i = 0; i < n;) {
		uint64_t off, off2;
		size_t run = 1;

		if (!gpa_to_off(gpa[i], &off))
			goto fail;
		while (i + run < n && gpa_to_off(gpa[i + run], &off2) && off2 == off + run * 4096)
			run++;
		if (mmap(base + i * 4096, run * 4096, PROT_READ | PROT_WRITE,
			 MAP_SHARED | MAP_FIXED, g_ram_fd, (off_t)off) == MAP_FAILED)
			goto fail;
		i += run;
	}
	return base;
fail:
	munmap(base, n * 4096);
	return NULL;
}

static void osd_freed(uint32_t hroot, uint32_t hobj)
{
	for (int i = 0; i < MAX_MAPS; i++) {
		struct wosd *o = &W_osd[i];

		if (o->len && o->hroot == hroot && (hobj == hroot || o->hobj == hobj)) {
			munmap(o->va, o->len);
			memset(o, 0, sizeof(*o));
		}
	}
}

/* ------------------------------------------------------------ RM events
 *
 * nvidia.ko queues an OS event on the file the NV_ESC_ALLOC_OS_EVENT ioctl
 * was issued on (nv_post_event: event->nvfp) and wakes its poll waitqueue;
 * the "fd" field of that ioctl is only the key NV01_EVENT_OS_EVENT names.
 * So the fd to watch is the issuing session's.
 *
 * Each worker watches its sessions' fds from a thread of its own, so an
 * event is seen even while the worker sits in a long ioctl. The thread only
 * writes session ids to g_evt_pipe; main pushes them to the guest.
 *
 * Edge-triggered, not one-shot: one notification per RM wake-up, with no
 * re-arming. Re-arming on GET_EVENT_DATA would stall sessions whose events
 * carry no data (NV01_EVENT_WITHOUT_EVENT_DATA): nothing ever reads those.
 * Note that nvidia_poll() clears the "dataless event pending" flag: the
 * guest must report readiness from our notification, not from the host.
 * The host fds stay blocking: nvidia_poll() skips poll_wait on O_NONBLOCK
 * files, and epoll would then never be woken.
 */
static int W_evt_epfd = -1;

static void *evt_watcher(void *arg)
{
	sigset_t all;

	(void)arg;
	sigfillset(&all);
	pthread_sigmask(SIG_BLOCK, &all, NULL);
	for (;;) {
		struct epoll_event ev[64];
		uint32_t sid[64];
		int n = epoll_wait(W_evt_epfd, ev, 64, -1);

		if (n < 0) {
			if (errno == EINTR)
				continue;
			logmsg(0, "RM events: epoll_wait: %s", strerror(errno));
			return NULL;
		}
		for (int i = 0; i < n; i++)
			sid[i] = ev[i].data.u32;
		/* <= PIPE_BUF: written whole or not at all, never interleaved. */
		if (n && write(g_evt_pipe[1], sid, (size_t)n * sizeof(sid[0])) < 0) {
			/* main is far behind: tell the guest events were lost. */
			__atomic_fetch_add(&g_evt->drop, (uint32_t)n, __ATOMIC_RELAXED);
			logmsg(1, "RM events: %d lost (%s)", n, strerror(errno));
		}
	}
}

/* Starts watching s's fd, on the first OS event registered through it. */
static void evt_arm(struct wsess *s)
{
	struct epoll_event ev = { .events = EPOLLIN | EPOLLET, .data.u32 = s->id };

	if (s->nevt++)
		return;
	if (W_evt_epfd < 0) {
		pthread_t t;
		int ep = epoll_create1(EPOLL_CLOEXEC);

		if (ep < 0) {
			logmsg(0, "RM events: epoll_create1: %s", strerror(errno));
			return;
		}
		W_evt_epfd = ep;
		if (pthread_create(&t, NULL, evt_watcher, NULL)) {
			logmsg(0, "RM events: no watcher thread, events not relayed");
			close(ep);
			W_evt_epfd = -1;
			return;
		}
		pthread_detach(t);
	}
	if (epoll_ctl(W_evt_epfd, EPOLL_CTL_ADD, s->fd, &ev) < 0 && errno != EEXIST)
		logmsg(0, "RM events: watching session %u: %s", s->id, strerror(errno));
	else
		logmsg(2, "RM events: watching session %u", s->id);
}

static void evt_disarm(struct wsess *s)
{
	if (W_evt_epfd >= 0 &&
	    epoll_ctl(W_evt_epfd, EPOLL_CTL_DEL, s->fd, NULL) < 0 && errno != ENOENT)
		logmsg(0, "RM events: unwatching session %u: %s", s->id, strerror(errno));
}

static struct wsess *w_find(uint32_t id)
{
	for (int i = 0; i < MAX_WSESS; i++)
		if (W_sess[i].id == id)
			return &W_sess[i];
	return NULL;
}

static int w_open(const struct nvpv_rmsg *m)
{
	char path[64];
	struct wsess *s = w_find(0);
	int fd;

	if (!s || w_find(m->session))
		return -EMFILE;
	switch (m->node) {
	case NVPV_NODE_CTL:  snprintf(path, sizeof(path), "/dev/nvidiactl"); break;
	case NVPV_NODE_GPU0: snprintf(path, sizeof(path), "/dev/nvidia%d", g_gpu_minor); break;
	case NVPV_NODE_UVM:  snprintf(path, sizeof(path), "/dev/nvidia-uvm"); break;
	default: return -EINVAL;
	}
	fd = open(path, O_RDWR | O_CLOEXEC);
	if (fd < 0)
		return -errno;
	*s = (struct wsess){ .id = m->session, .node = m->node, .fd = fd };
	logmsg(2, "session %u -> %s (fd %d)", m->session, path, fd);
	return 0;
}

static void w_unmap(struct wmap *mp)
{
	struct nvpv_unexport u = { .window_off = mp->window_off, .len = mp->len };

	/* Order matters: remove the guest's view BEFORE freeing the host mapping. */
	ioctl(g_ctl_fd, NVPV_IOC_UNEXPORT, &u);
	munmap(mp->va, mp->len);
	memset(mp, 0, sizeof(*mp));
}

static int w_close(const struct nvpv_rmsg *m)
{
	struct wsess *s = w_find(m->session);

	if (!s)
		return -EBADF;
	for (int i = 0; i < MAX_MAPS; i++)
		if (W_map[i].len && W_map[i].session == m->session)
			w_unmap(&W_map[i]);
	for (int i = 0; i < MAX_MAPS; i++)
		if (W_osd[i].len && W_osd[i].session == m->session) {
			munmap(W_osd[i].va, W_osd[i].len);
			memset(&W_osd[i], 0, sizeof(W_osd[i]));
		}
	/* Explicitly: epoll drops an fd only once its file is released, and
	 * a stale entry would keep reporting this session id. */
	if (s->nevt)
		evt_disarm(s);
	close(s->fd);
	memset(s, 0, sizeof(*s));
	return 0;
}

static int w_mmap(struct nvpv_rmsg *m)
{
	struct wsess *s = w_find(m->session);
	struct nvpv_export e;
	struct wmap *mp = NULL;
	void *want = NULL, *va;
	int flags = MAP_SHARED;

	if (!s)
		return -EBADF;
	if (!m->len || m->len % 4096 || m->offset % 4096 ||
	    (m->prot & ~(uint32_t)(PROT_READ | PROT_WRITE)))
		return -EINVAL;
	for (int i = 0; i < MAX_MAPS && !mp; i++)
		if (!W_map[i].len)
			mp = &W_map[i];
	if (!mp)
		return -ENOMEM;

	/* UVM: same address as in the guest (UVM reasons in process VAs). */
	if (s->node == NVPV_NODE_UVM) {
		want = (void *)(uintptr_t)m->guest_va;
		flags |= MAP_FIXED_NOREPLACE;
	}
	va = mmap(want, m->len, (int)m->prot, flags, s->fd, (off_t)m->offset);
	if (va == MAP_FAILED)
		return -errno;

	e = (struct nvpv_export){ .va = (uintptr_t)va, .len = m->len };
	if (ioctl(g_ctl_fd, NVPV_IOC_EXPORT, &e) < 0) {
		int err = -errno;

		munmap(va, m->len);
		return err;
	}
	*mp = (struct wmap){ .session = m->session, .window_off = e.window_off,
			     .len = m->len, .va = va };
	m->window_off = e.window_off;
	m->cache = e.cache;
	/* Diagnostics for the guest (verify_maps=1): checksum of the first page
	 * as the worker sees it. RAM only: never read device registers. */
	m->guest_va = 0;
	if (e.cache != NVPV_CACHE_UC && (m->prot & PROT_READ))
		for (int i = 0; i < 512; i++)
			m->guest_va += ((volatile uint64_t *)va)[i] * (uint64_t)(i + 1);
	logmsg(2, "mmap session %u off 0x%llx len 0x%llx -> BAR4+0x%llx cache %u",
	       m->session, (unsigned long long)m->offset, (unsigned long long)m->len,
	       (unsigned long long)e.window_off, e.cache);
	return 0;
}

static int w_munmap(const struct nvpv_rmsg *m)
{
	for (int i = 0; i < MAX_MAPS; i++) {
		if (W_map[i].len && W_map[i].session == m->session &&
		    W_map[i].window_off == m->window_off && W_map[i].len == m->len) {
			w_unmap(&W_map[i]);
			return 0;
		}
	}
	return -EINVAL;
}

/* -------------------------------------------------- ioctl: policy */

/*
 * Layouts the generated ABI does not cover (checked against nvos.h and
 * nv-ioctl.h of 620.73.04):
 *   NVOS41_PARAMETERS (NV_ESC_RM_GET_EVENT_DATA, 0x52), 16 bytes:
 *     NvP64 pEvent @0 (-> NvUnixEvent, 16 bytes), NvV32 MoreEvents @8,
 *     NvV32 status @12. No fd: it reads the queue of the fd it is issued on.
 *   nv_ioctl_{alloc,free}_os_event_t, 16 bytes: hClient @0, hDevice @4,
 *     fd @8, Status @12.
 */
#define EVT_SZ_NVOS41_PARAMETERS              16u
#define EVT_OFF_NVOS41_PARAMETERS_pEvent      0u
#define EVT_OFF_NVOS41_PARAMETERS_MoreEvents  8u
#define EVT_OFF_NVOS41_PARAMETERS_status      12u
#define EVT_SZ_NvUnixEvent                    16u
#define EVT_OFF_os_event_Status               12u

_Static_assert(NVPV_SZ_nv_ioctl_alloc_os_event_t == 16 &&
	       NVPV_OFF_nv_ioctl_alloc_os_event_t_fd == 8 &&
	       NVPV_SZ_nv_ioctl_free_os_event_t == 16 &&
	       NVPV_OFF_nv_ioctl_free_os_event_t_fd == 8,
	       "OS event ioctl layout changed: update EVT_OFF_os_event_Status");
_Static_assert(NVPV_NV_ESC_RM_GET_EVENT_DATA == 0x52, "NV_ESC_RM_GET_EVENT_DATA");

static bool rm_escape_allowed(uint32_t nr)
{
	switch (nr) {
	case NVPV_NV_ESC_RM_FREE:            case NVPV_NV_ESC_RM_ALLOC_OBJECT:
	case NVPV_NV_ESC_RM_UNMAP_MEMORY:    case NVPV_NV_ESC_RM_ALLOC_CONTEXT_DMA2:
	case NVPV_NV_ESC_RM_MAP_MEMORY_DMA:  case NVPV_NV_ESC_RM_UNMAP_MEMORY_DMA:
	case NVPV_NV_ESC_RM_BIND_CONTEXT_DMA: case NVPV_NV_ESC_RM_DUP_OBJECT:
	case NVPV_NV_ESC_RM_SHARE:           case NVPV_NV_ESC_STATUS_CODE:
	case NVPV_NV_ESC_CHECK_VERSION_STR:  case NVPV_NV_ESC_SYS_PARAMS:
	case NVPV_NV_ESC_NUMA_INFO:          case NVPV_NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO:
	case NVPV_NV_ESC_QUERY_DEVICE_INTR:  case NVPV_NV_ESC_WAIT_OPEN_COMPLETE:
	case NVPV_NV_ESC_CARD_INFO:          case NVPV_NV_ESC_ATTACH_GPUS_TO_FD:
	case NVPV_NV_ESC_RM_CONTROL:         case NVPV_NV_ESC_RM_ALLOC:
	case NVPV_NV_ESC_RM_ALLOC_MEMORY:    case NVPV_NV_ESC_RM_MAP_MEMORY:
	case NVPV_NV_ESC_RM_VID_HEAP_CONTROL: case NVPV_NV_ESC_REGISTER_FD:
	case NVPV_NV_ESC_ALLOC_OS_EVENT:     case NVPV_NV_ESC_FREE_OS_EVENT:
	case NVPV_NV_ESC_RM_GET_EVENT_DATA:
		return true;
	default:
		return false;
	}
}

/* Memory classes whose parameters name host memory: a page list read from a
 * pointer (MEMORY_LIST_*), the host console framebuffer, privileged video
 * memory, or an OS descriptor built from a worker address (RM_ALLOC path;
 * the guest's own pages go through ALLOC_MEMORY, translated below). */
static bool memory_class_denied(uint32_t cls, bool via_alloc)
{
	switch (cls) {
	case NVPV_NV01_MEMORY_LOCAL_PRIVILEGED:
	case NVPV_NV01_MEMORY_FRAMEBUFFER_CONSOLE:
	case NVPV_NV01_MEMORY_LIST_SYSTEM:
	case NVPV_NV01_MEMORY_LIST_FBMEM:
	case NVPV_NV01_MEMORY_LIST_OBJECT:
		return true;
	case NVPV_NV01_MEMORY_SYSTEM_OS_DESCRIPTOR:
		return via_alloc;
	default:
		return false;
	}
}

static const struct nvpv_uvm_desc *uvm_desc(uint32_t cmd)
{
	for (size_t i = 0; i < sizeof(nvpv_uvm_table) / sizeof(nvpv_uvm_table[0]); i++)
		if (nvpv_uvm_table[i].cmd == cmd)
			return &nvpv_uvm_table[i];
	return NULL;
}

/* Expected size of a fixed-size escape (0 = variable or checked elsewhere). */
static uint32_t rm_fixed_size(uint32_t nr)
{
	switch (nr) {
	case NVPV_NV_ESC_RM_FREE:            return NVPV_SZ_NVOS00_PARAMETERS;
	case NVPV_NV_ESC_RM_ALLOC_OBJECT:    return NVPV_SZ_NVOS05_PARAMETERS;
	case NVPV_NV_ESC_RM_UNMAP_MEMORY:    return NVPV_SZ_NVOS34_PARAMETERS;
	case NVPV_NV_ESC_RM_ALLOC_CONTEXT_DMA2: return NVPV_SZ_NVOS39_PARAMETERS;
	case NVPV_NV_ESC_RM_MAP_MEMORY_DMA:  return NVPV_SZ_NVOS46_PARAMETERS;
	case NVPV_NV_ESC_RM_UNMAP_MEMORY_DMA: return NVPV_SZ_NVOS47_PARAMETERS;
	case NVPV_NV_ESC_RM_BIND_CONTEXT_DMA: return NVPV_SZ_NVOS49_PARAMETERS;
	case NVPV_NV_ESC_RM_DUP_OBJECT:      return NVPV_SZ_NVOS55_PARAMETERS;
	case NVPV_NV_ESC_RM_SHARE:           return NVPV_SZ_NVOS57_PARAMETERS;
	case NVPV_NV_ESC_RM_CONTROL:         return NVPV_SZ_NVOS54_PARAMETERS;
	case NVPV_NV_ESC_RM_ALLOC_MEMORY:    return NVPV_SZ_nv_ioctl_nvos02_parameters_with_fd;
	case NVPV_NV_ESC_RM_MAP_MEMORY:      return NVPV_SZ_nv_ioctl_nvos33_parameters_with_fd;
	case NVPV_NV_ESC_RM_VID_HEAP_CONTROL: return NVPV_SZ_NVOS32_PARAMETERS;
	case NVPV_NV_ESC_REGISTER_FD:        return NVPV_SZ_nv_ioctl_register_fd_t;
	case NVPV_NV_ESC_ALLOC_OS_EVENT:     return NVPV_SZ_nv_ioctl_alloc_os_event_t;
	case NVPV_NV_ESC_FREE_OS_EVENT:      return NVPV_SZ_nv_ioctl_free_os_event_t;
	case NVPV_NV_ESC_RM_GET_EVENT_DATA:  return EVT_SZ_NVOS41_PARAMETERS;
	case NVPV_NV_ESC_STATUS_CODE:        return NVPV_SZ_nv_ioctl_status_code_t;
	case NVPV_NV_ESC_CHECK_VERSION_STR:  return NVPV_SZ_nv_ioctl_rm_api_version_t;
	case NVPV_NV_ESC_SYS_PARAMS:         return NVPV_SZ_nv_ioctl_sys_params_t;
	case NVPV_NV_ESC_NUMA_INFO:          return NVPV_SZ_nv_ioctl_numa_info_t;
	case NVPV_NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO: return NVPV_SZ_NVOS56_PARAMETERS;
	case NVPV_NV_ESC_QUERY_DEVICE_INTR:  return NVPV_SZ_nv_ioctl_query_device_intr_t;
	case NVPV_NV_ESC_WAIT_OPEN_COMPLETE: return NVPV_SZ_nv_ioctl_wait_open_complete_t;
	default:                             return 0;
	}
}

/* Expected pointer fields of a block. Any pointer not covered by a
 * declared aux is forced to NULL before RM sees it. */
struct ptr_field { uint8_t parent; uint32_t off; };

static int expected_ptrs(uint32_t node, uint32_t nr, const uint8_t *main, uint32_t len,
			 struct ptr_field *pf, int max)
{
	int n = 0;

	if (node == NVPV_NODE_UVM)
		return 0;
	switch (nr) {
	case NVPV_NV_ESC_RM_CONTROL:
		pf[n++] = (struct ptr_field){ NVPV_AUX_PARENT_MAIN, NVPV_OFF_NVOS54_PARAMETERS_params };
		break;
	case NVPV_NV_ESC_RM_ALLOC:
		if (len == NVPV_SZ_NVOS21_PARAMETERS) {
			pf[n++] = (struct ptr_field){ NVPV_AUX_PARENT_MAIN,
						      NVPV_OFF_NVOS21_PARAMETERS_pAllocParms };
		} else {
			pf[n++] = (struct ptr_field){ NVPV_AUX_PARENT_MAIN,
						      NVPV_OFF_NVOS64_PARAMETERS_pAllocParms };
			pf[n++] = (struct ptr_field){ NVPV_AUX_PARENT_MAIN,
						      NVPV_OFF_NVOS64_PARAMETERS_pRightsRequested };
		}
		break;
	case NVPV_NV_ESC_RM_GET_EVENT_DATA:
		pf[n++] = (struct ptr_field){ NVPV_AUX_PARENT_MAIN, EVT_OFF_NVOS41_PARAMETERS_pEvent };
		break;
	}
	(void)main;
	(void)max;
	return n;
}

/* ------------------------------------------------------ ioctl: execution */


static int w_ioctl(struct nvpv_rmsg *m)
{
	struct wsess *s = w_find(m->session);
	struct lbuf mainb = { 0 }, aux[NVPV_MAX_AUX] = { 0 };
	uint64_t saved_ptr[NVPV_MAX_AUX];
	uint32_t saved_fd[NVPV_MAX_FDS];
	struct ptr_field pf[4];
	int npf, ret = 0, evt_aux = -1, osd_aux = -1;
	void *osd_va = NULL;
	size_t osd_len = 0;
	uint64_t evt_sid = 0, vram_want = 0;
	bool is_uvm, over_quota = false, aux_ok[NVPV_MAX_AUX] = { false };

	if (!s)
		return -EBADF;
	is_uvm = s->node == NVPV_NODE_UVM;

	/* ---- 1. Policy */
	if (!m->arg_len || m->arg_len > NVPV_MAX_ARG_LEN || !heap_ok(m->arg_off, m->arg_len) ||
	    m->naux > NVPV_MAX_AUX || m->nfd > NVPV_MAX_FDS)
		return -EINVAL;
	if (is_uvm) {
		const struct nvpv_uvm_desc *d = uvm_desc(m->cmd);

		if (!d || d->deny || m->arg_len != d->size || m->naux) {
			logmsg(0, "refused: UVM command 0x%x", m->cmd);
			return -EPERM;
		}
	} else {
		uint32_t fixed = rm_fixed_size(m->cmd);

		if (!rm_escape_allowed(m->cmd)) {
			logmsg(0, "refused: RM escape 0x%x", m->cmd);
			return -EPERM;
		}
		if (fixed && m->arg_len != fixed)
			return -EINVAL;
		if (m->cmd == NVPV_NV_ESC_RM_ALLOC && m->arg_len != NVPV_SZ_NVOS21_PARAMETERS &&
		    m->arg_len != NVPV_SZ_NVOS64_PARAMETERS)
			return -EINVAL;
	}

	/* ---- 2. Local copies (the guest may rewrite the heap concurrently) */
	mainb.len = m->arg_len;
	mainb.p = malloc(mainb.len);
	if (!mainb.p)
		return -ENOMEM;
	memcpy(mainb.p, S.heap + m->arg_off, mainb.len);

	for (uint32_t i = 0; i < m->naux; i++) {
		const struct nvpv_raux *a = &m->aux[i];
		uint32_t plen;

		if (!a->len || a->len > NVPV_MAX_AUX_LEN || !heap_ok(a->heap_off, a->len) ||
		    (a->parent != NVPV_AUX_PARENT_MAIN && a->parent >= i)) {
			ret = -EINVAL;
			goto out;
		}
		plen = a->parent == NVPV_AUX_PARENT_MAIN ? mainb.len : aux[a->parent].len;
		if (a->ptr_off > plen || plen - a->ptr_off < 8) {
			ret = -EINVAL;
			goto out;
		}
		for (uint32_t j = 0; j < i; j++) {
			if (m->aux[j].parent == a->parent && m->aux[j].ptr_off == a->ptr_off) {
				ret = -EINVAL;
				goto out;
			}
		}
		aux[i].len = a->len;
		aux[i].p = a->copy_in ? malloc(a->len) : calloc(1, a->len);
		if (!aux[i].p) {
			ret = -ENOMEM;
			goto out;
		}
		if (a->copy_in)
			memcpy(aux[i].p, S.heap + a->heap_off, a->len);
	}

	/* CONTROL: policy on the command and on its embedded pointers. */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_CONTROL) {
		uint32_t cmd = rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_cmd);
		uint32_t flags = rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_flags);

		if ((cmd >> 8) == NVPV_CTRL_OS_UNIX_INTERFACE &&
		    cmd != NVPV_CTRL_OS_UNIX_MEMACCT_GET_IMPL) {
			ret = -EPERM;
			goto out;
		}
		/* aux[0], if present, must be the control's parameter block. */
		if (m->naux) {
			if (m->aux[0].parent != NVPV_AUX_PARENT_MAIN ||
			    m->aux[0].ptr_off != NVPV_OFF_NVOS54_PARAMETERS_params ||
			    m->aux[0].len != rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_paramsSize)) {
				ret = -EINVAL;
				goto out;
			}
			aux_ok[0] = true;
		}
		for (size_t k = 0; k < sizeof(nvpv_emb_table) / sizeof(nvpv_emb_table[0]); k++) {
			const struct nvpv_emb_desc *d = &nvpv_emb_table[k];
			bool declared = false;

			if (d->cmd != cmd)
				continue;
			if (d->flags & NVPV_EMB_DENY) {
				logmsg(0, "refused: control 0x%08x", cmd);
				ret = -EPERM;
				goto out;
			}
			if (flags & NVPV_NVOS54_FLAGS_FINN_SERIALIZED || !m->naux)
				continue;
			if (aux[0].len != d->params_size) {
				ret = -EINVAL;
				goto out;
			}
			for (uint32_t i = 1; i < m->naux; i++) {
				if (m->aux[i].parent == 0 && m->aux[i].ptr_off == d->ptr_off) {
					uint64_t cnt = d->count_size == 8 ?
						rd64(aux[0].p + d->count_off) :
						rd32(aux[0].p + d->count_off);

					/* The buffer must cover what RM will access. */
					if (cnt > UINT32_MAX / (d->elem_size ? d->elem_size : 1) ||
					    cnt * d->elem_size > aux[i].len) {
						ret = -EINVAL;
						goto out;
					}
					aux_ok[i] = true;
					declared = true;
				}
			}
			if (!declared)
				wr64(aux[0].p + d->ptr_off, 0);   /* undeclared pointer -> NULL */
		}
	}

	/* Memory classes that would reach host memory: refused on every path. */
	if (!is_uvm && (m->cmd == NVPV_NV_ESC_RM_ALLOC || m->cmd == NVPV_NV_ESC_RM_ALLOC_MEMORY)) {
		bool via_alloc = m->cmd == NVPV_NV_ESC_RM_ALLOC;
		uint32_t off = !via_alloc ? NVPV_OFF_NVOS02FD_hClass :
			       mainb.len == NVPV_SZ_NVOS21_PARAMETERS ? NVPV_OFF_NVOS21_PARAMETERS_hClass :
									  NVPV_OFF_NVOS64_PARAMETERS_hClass;
		uint32_t cls = rd32(mainb.p + off);

		if (memory_class_denied(cls, via_alloc)) {
			logmsg(0, "refused: %s of memory class 0x%x",
			       via_alloc ? "RM_ALLOC" : "ALLOC_MEMORY", cls);
			ret = -EPERM;
			goto out;
		}
	}

	/* VID_HEAP_CONTROL: ALLOC_OS_DESCRIPTOR pins the pages at a user
	 * address, which would be one of this worker's. */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_VID_HEAP_CONTROL &&
	    rd32(mainb.p + NVPV_OFF_NVOS32_PARAMETERS_function) ==
	    NVPV_NVOS32_FUNCTION_ALLOC_OS_DESCRIPTOR) {
		logmsg(0, "refused: VID_HEAP_CONTROL ALLOC_OS_DESCRIPTOR");
		ret = -EPERM;
		goto out;
	}

	/* With a quota, VID_HEAP_CONTROL may not allocate: its allocations are
	 * not counted. CUDA does not use it (it allocates with RM_ALLOC). */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_VID_HEAP_CONTROL && g_vram->quota) {
		uint32_t fn = rd32(mainb.p + NVPV_OFF_NVOS32_PARAMETERS_function);

		if (fn != NVPV_NVOS32_FUNCTION_INFO && fn != NVPV_NVOS32_FUNCTION_FREE &&
		    fn != NVPV_NVOS32_FUNCTION_GET_MEM_ALIGNMENT) {
			logmsg(0, "refused: VID_HEAP_CONTROL function %u (VRAM quota set)", fn);
			ret = -EPERM;
			goto out;
		}
	}

	/* UVM_INITIALIZE: no pageable memory access (HMM/ATS). Otherwise the
	 * GPU, driven by the guest, could fault in any page of this worker. */
	if (is_uvm && m->cmd == NVPV_UVM_INITIALIZE)
		wr64(mainb.p + NVPV_OFF_UVM_INITIALIZE_PARAMS_flags,
		     rd64(mainb.p + NVPV_OFF_UVM_INITIALIZE_PARAMS_flags) |
		     NVPV_UVM_INIT_FLAGS_DISABLE_PAGEABLE_ACCESS);

	/* OS descriptor: the only aux is the guest-physical page list. */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_ALLOC_MEMORY &&
	    rd32(mainb.p + NVPV_OFF_NVOS02FD_hClass) == NVPV_NV01_MEMORY_SYSTEM_OS_DESCRIPTOR) {
		uint64_t gva = rd64(mainb.p + NVPV_OFF_NVOS02FD_pMemory);
		uint64_t limit = rd64(mainb.p + NVPV_OFF_NVOS02FD_limit);
		size_t n;

		if (m->naux != 1 || m->aux[0].parent != NVPV_AUX_PARENT_MAIN ||
		    m->aux[0].ptr_off != NVPV_OFF_NVOS02FD_pMemory || aux[0].len % 8 ||
		    limit >= (4ULL << 30) ||
		    (gva & 4095) + limit + 1 > (uint64_t)aux[0].len / 8 * 4096) {
			ret = -EINVAL;
			goto out;
		}
		n = aux[0].len / 8;
		osd_va = osd_map((const uint64_t *)aux[0].p, n);
		if (!osd_va) {
			logmsg(1, "OS descriptor: %zu guest pages could not be mapped%s", n,
			       g_ram_fd < 0 ? " (no --guest-ram)" : "");
			ret = g_ram_fd < 0 ? -EPERM : -EFAULT;
			goto out;
		}
		osd_len = n * 4096;
		osd_aux = 0;
		aux_ok[0] = true;
	}

	/* ALLOC: the parameter block must have the size RM will read for this
	 * class (RM's own table), never more, never less. */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_ALLOC) {
		bool v21 = mainb.len == NVPV_SZ_NVOS21_PARAMETERS;
		uint32_t cls = rd32(mainb.p + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hClass :
						     NVPV_OFF_NVOS64_PARAMETERS_hClass));
		uint32_t poff = v21 ? NVPV_OFF_NVOS21_PARAMETERS_pAllocParms :
				      NVPV_OFF_NVOS64_PARAMETERS_pAllocParms;
		uint32_t want = 0;

		for (size_t k = 0; k < sizeof(nvpv_alloc_table) / sizeof(nvpv_alloc_table[0]); k++)
			if (nvpv_alloc_table[k].cls == cls) {
				want = nvpv_alloc_table[k].size;
				break;
			}
		for (uint32_t i = 0; i < m->naux; i++) {
			if (m->aux[i].parent != NVPV_AUX_PARENT_MAIN) {
				ret = -EINVAL;
				goto out;
			}
			if ((m->aux[i].ptr_off == poff && aux[i].len != want) ||
			    (!v21 && m->aux[i].ptr_off == NVPV_OFF_NVOS64_PARAMETERS_pRightsRequested &&
			     aux[i].len != NVPV_SZ_RS_ACCESS_MASK)) {
				logmsg(1, "alloc class 0x%x: block of %u bytes, RM expects %u",
				       cls, aux[i].len, want);
				ret = -EINVAL;
				goto out;
			}
			if (m->aux[i].ptr_off == poff ||
			    (!v21 && m->aux[i].ptr_off == NVPV_OFF_NVOS64_PARAMETERS_pRightsRequested))
				aux_ok[i] = true;
			/* OS event: "data" is an fd (session id from the guest). */
			if (cls == NVPV_NV01_EVENT_OS_EVENT && m->aux[i].ptr_off == poff) {
				struct wsess *t;

				evt_sid = rd64(aux[i].p + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data);
				t = evt_sid <= UINT32_MAX ? w_find((uint32_t)evt_sid) : NULL;
				if (!t || !evt_sid) {
					ret = -EBADF;
					goto out;
				}
				wr64(aux[i].p + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data,
				     (uint64_t)t->fd);
				evt_aux = (int)i;
			}
		}
	}

	/* GET_EVENT_DATA: the only aux is the NvUnixEvent RM writes to. */
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_GET_EVENT_DATA && m->naux) {
		if (m->naux != 1 || m->aux[0].parent != NVPV_AUX_PARENT_MAIN ||
		    m->aux[0].ptr_off != EVT_OFF_NVOS41_PARAMETERS_pEvent ||
		    aux[0].len != EVT_SZ_NvUnixEvent) {
			ret = -EINVAL;
			goto out;
		}
		aux_ok[0] = true;
	}

	/* Reject any aux[] entry that was not explicitly validated above. */
	for (uint32_t i = 0; i < m->naux; i++) {
		if (!aux_ok[i]) {
			logmsg(0, "refused: undeclared aux[%u] (cmd 0x%x parent %u ptr_off %u)",
			       i, m->cmd, m->aux[i].parent, m->aux[i].ptr_off);
			ret = -EINVAL;
			goto out;
		}
	}

	/* Top-level pointers: NULL unless covered by an aux. */
	npf = expected_ptrs(s->node, m->cmd, mainb.p, mainb.len, pf, 4);
	for (int k = 0; k < npf; k++) {
		bool declared = false;

		for (uint32_t i = 0; i < m->naux; i++)
			if (m->aux[i].parent == pf[k].parent && m->aux[i].ptr_off == pf[k].off)
				declared = true;
		if (!declared)
			wr64(mainb.p + pf[k].off, 0);
	}

	/* ---- 3. Pointer patching: guest value saved, worker address set */
	for (uint32_t i = 0; i < m->naux; i++) {
		uint8_t *pblk = m->aux[i].parent == NVPV_AUX_PARENT_MAIN ?
				mainb.p : aux[m->aux[i].parent].p;

		saved_ptr[i] = rd64(pblk + m->aux[i].ptr_off);
		if ((int)i == osd_aux)   /* same offset in the page as in the guest */
			wr64(pblk + m->aux[i].ptr_off, (uintptr_t)osd_va + (saved_ptr[i] & 4095));
		else
			wr64(pblk + m->aux[i].ptr_off, (uintptr_t)aux[i].p);
	}

	/* ---- 4. Fds: session id -> fd of THIS worker */
	for (uint32_t i = 0; i < m->nfd; i++) {
		uint32_t off = m->fd_off[i], sid;
		struct wsess *t;

		if (off > mainb.len || mainb.len - off < 4) {
			ret = -EINVAL;
			goto out;
		}
		sid = rd32(mainb.p + off);
		saved_fd[i] = sid;
		if (sid == UINT32_MAX) {
			wr32(mainb.p + off, (uint32_t)-1);
			continue;
		}
		t = w_find(sid);
		if (!t || !sid) {
			/* fd from another guest process (SCM_RIGHTS): not supported in v1 */
			ret = -EBADF;
			goto out;
		}
		wr32(mainb.p + off, (uint32_t)t->fd);
	}

	/* ---- 5. The real ioctl, unless it would take the VM over its quota:
	 * then RM's own "out of memory" goes back, as from a full GPU. */
	vram_want = is_uvm ? 0 : vram_request(m, mainb.p, mainb.len, aux);
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_ALLOC_MEMORY &&
	    rd32(mainb.p + NVPV_OFF_NVOS02FD_hClass) == NVPV_NV01_MEMORY_LOCAL_USER &&
	    rd64(mainb.p + NVPV_OFF_NVOS02FD_limit) == UINT64_MAX) {
		ret = -EINVAL;
		goto out;
	}
	if (vram_want && g_vram->quota) {
		const uint64_t align = 2ULL << 20;
		uint64_t need = UINT64_MAX;
		uint64_t used = vm_vram();
		bool overflow = __builtin_add_overflow(vram_want, align - 1, &need);

		if (!overflow)
			need &= ~(align - 1);
		if (overflow || used > g_vram->quota || need > g_vram->quota - used) {
			logmsg(0, "VRAM quota: %llu MiB requested, %llu of %llu MiB used: refused",
			       (unsigned long long)(need >> 20), (unsigned long long)(used >> 20),
			       (unsigned long long)(g_vram->quota >> 20));
			wr32(mainb.p + (m->cmd == NVPV_NV_ESC_RM_ALLOC_MEMORY ? NVPV_OFF_NVOS02FD_status :
					mainb.len == NVPV_SZ_NVOS21_PARAMETERS ?
						NVPV_OFF_NVOS21_PARAMETERS_status :
						NVPV_OFF_NVOS64_PARAMETERS_status),
			     NVPV_NV_ERR_NO_MEMORY);
			over_quota = true;
		}
	}
	if (over_quota) {
		ret = 0;
	} else if (is_uvm) {
		ret = ioctl(s->fd, m->cmd, mainb.p) < 0 ? -errno : 0;
		if (!ret && m->cmd == NVPV_UVM_PAGEABLE_MEM_ACCESS)
			mainb.p[NVPV_OFF_UVM_PAGEABLE_MEM_ACCESS_PARAMS_pageableMemAccess] = 0;
	} else if (mainb.len < (1u << _IOC_SIZEBITS)) {
		unsigned long req = _IOC(_IOC_READ | _IOC_WRITE, NVPV_NV_IOCTL_MAGIC,
					 m->cmd, mainb.len);

		ret = ioctl(s->fd, req, mainb.p) < 0 ? -errno : 0;
		/* Host physical addresses are none of the guest's business. */
		if (!ret && m->cmd == NVPV_NV_ESC_NUMA_INFO) {
			wr64(mainb.p + NVPV_OFF_nv_ioctl_numa_info_t_numa_mem_addr, 0);
			memset(mainb.p + NVPV_OFF_nv_ioctl_numa_info_t_offline_addresses, 0,
			       NVPV_SZ_nv_offline_addresses_t);
		}
	} else {
		uint8_t x[NVPV_SZ_nv_ioctl_xfer_t] = { 0 };
		unsigned long req = _IOC(_IOC_READ | _IOC_WRITE, NVPV_NV_IOCTL_MAGIC,
					 NVPV_NV_ESC_IOCTL_XFER_CMD, sizeof(x));

		wr32(x + NVPV_OFF_nv_ioctl_xfer_t_cmd, m->cmd);
		wr32(x + NVPV_OFF_nv_ioctl_xfer_t_size, mainb.len);
		wr64(x + NVPV_OFF_nv_ioctl_xfer_t_ptr, (uintptr_t)mainb.p);
		ret = ioctl(s->fd, req, x) < 0 ? -errno : 0;
	}
	if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_CONTROL) {
		uint32_t st = rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_status);

		logmsg(st ? 1 : 2, "control 0x%08x (%u bytes) -> %d, RM status 0x%x",
		       rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_cmd),
		       m->naux ? aux[0].len : 0, ret, st);
		/* Diagnostics: NVPV_DUMP_CTRL=0x<cmd> dumps that control's result. */
		if (g_dump_ctrl && rd32(mainb.p + NVPV_OFF_NVOS54_PARAMETERS_cmd) == g_dump_ctrl &&
		    m->naux)
			hexdump("ctrl result", aux[0].p, aux[0].len);
	} else if (!is_uvm && m->cmd == NVPV_NV_ESC_RM_ALLOC) {
		bool v21 = mainb.len == NVPV_SZ_NVOS21_PARAMETERS;
		uint32_t st = rd32(mainb.p + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_status :
						    NVPV_OFF_NVOS64_PARAMETERS_status));

		logmsg(st ? 1 : 2, "alloc class 0x%04x -> %d, RM status 0x%x",
		       rd32(mainb.p + (v21 ? NVPV_OFF_NVOS21_PARAMETERS_hClass :
					     NVPV_OFF_NVOS64_PARAMETERS_hClass)), ret, st);
		if (st)
			hexdump("alloc main", mainb.p, mainb.len);
		for (uint32_t i = 0; st && i < m->naux; i++)
			hexdump("alloc aux", aux[i].p, aux[i].len);
	} else {
		logmsg(2, "ioctl %s 0x%x len %u -> %d", is_uvm ? "uvm" : "rm", m->cmd,
		       mainb.len, ret);
	}

	/* ---- 6. Restore the guest's values (no worker address leaks), copy back */
	for (uint32_t i = 0; i < m->naux; i++) {
		uint8_t *pblk = m->aux[i].parent == NVPV_AUX_PARENT_MAIN ?
				mainb.p : aux[m->aux[i].parent].p;

		wr64(pblk + m->aux[i].ptr_off, saved_ptr[i]);
	}
	for (uint32_t i = 0; i < m->nfd; i++)
		wr32(mainb.p + m->fd_off[i], saved_fd[i]);
	if (evt_aux >= 0)
		wr64(aux[evt_aux].p + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data, evt_sid);

	if (osd_va) {
		int k = -1;

		for (int i = 0; i < MAX_MAPS && k < 0; i++)
			if (!W_osd[i].len)
				k = i;
		if (!ret && !rd32(mainb.p + NVPV_OFF_NVOS02FD_status) && k >= 0) {
			W_osd[k] = (struct wosd){ m->session,
						  rd32(mainb.p + NVPV_OFF_NVOS02FD_hRoot),
						  rd32(mainb.p + NVPV_OFF_NVOS02FD_hObjectNew),
						  osd_va, osd_len };
			logmsg(2, "OS descriptor: %zu KiB of guest memory mapped", osd_len >> 10);
		} else {
			munmap(osd_va, osd_len);
		}
		osd_va = NULL;
	}
	if (!ret && !is_uvm && m->cmd == NVPV_NV_ESC_RM_FREE &&
	    !rd32(mainb.p + NVPV_OFF_NVOS00_PARAMETERS_status))
		osd_freed(rd32(mainb.p + NVPV_OFF_NVOS00_PARAMETERS_hRoot),
			  rd32(mainb.p + NVPV_OFF_NVOS00_PARAMETERS_hObjectOld));
	if (!ret && !is_uvm && !over_quota)
		vram_track(m, mainb.p, mainb.len, aux, vram_want);

	/* RM events: watch the fd RM will signal (the issuing session's). */
	if (!ret && !is_uvm && (m->cmd == NVPV_NV_ESC_ALLOC_OS_EVENT ||
				m->cmd == NVPV_NV_ESC_FREE_OS_EVENT) &&
	    !rd32(mainb.p + EVT_OFF_os_event_Status)) {   /* fixed size: 16 */
		if (m->cmd == NVPV_NV_ESC_ALLOC_OS_EVENT)
			evt_arm(s);
		else if (s->nevt && !--s->nevt)
			evt_disarm(s);
	}
	if (!ret && !is_uvm && m->cmd == NVPV_NV_ESC_RM_GET_EVENT_DATA)
		logmsg(2, "session %u: event data, RM status 0x%x, more %u", m->session,
		       rd32(mainb.p + EVT_OFF_NVOS41_PARAMETERS_status),
		       rd32(mainb.p + EVT_OFF_NVOS41_PARAMETERS_MoreEvents));

	if (!ret) {
		memcpy(S.heap + m->arg_off, mainb.p, mainb.len);
		for (uint32_t i = 0; i < m->naux; i++)
			if (m->aux[i].copy_out)
				memcpy(S.heap + m->aux[i].heap_off, aux[i].p, aux[i].len);
	}
out:
	if (osd_va)
		munmap(osd_va, osd_len);
	for (uint32_t i = 0; i < NVPV_MAX_AUX; i++)
		free(aux[i].p);
	free(mainb.p);
	return ret;
}

/*
 * Worker sandbox. A worker only needs the three NVIDIA device nodes, plus
 * the fds it inherits (socket, /dev/nvpv, guest RAM). If a driver bug ever
 * gave the guest code execution in a worker, Landlock keeps it away from
 * every other file of the --user account, from TCP, and from signalling
 * processes outside the sandbox. Best effort: older kernels get less.
 */
static void worker_sandbox(void)
{
	struct landlock_ruleset_attr ra = { 0 };
	uint64_t file_rights = LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE;
	char gpu[32];
	const char *paths[] = { "/dev/nvidiactl", gpu, "/dev/nvidia-uvm" };
	int abi, rfd;

	if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
		logmsg(0, "worker: no_new_privs failed: %s", strerror(errno));

	abi = (int)syscall(SYS_landlock_create_ruleset, NULL, 0,
			   LANDLOCK_CREATE_RULESET_VERSION);
	if (abi < 1) {
		logmsg(0, "worker: Landlock unavailable, worker not sandboxed");
		return;
	}
	ra.handled_access_fs = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE |
		LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
		LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE |
		LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_DIR |
		LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK |
		LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK |
		LANDLOCK_ACCESS_FS_MAKE_SYM;
	if (abi >= 2)
		ra.handled_access_fs |= LANDLOCK_ACCESS_FS_REFER;
	if (abi >= 3)
		ra.handled_access_fs |= LANDLOCK_ACCESS_FS_TRUNCATE;
	if (abi >= 4)
		ra.handled_access_net = LANDLOCK_ACCESS_NET_BIND_TCP |
					LANDLOCK_ACCESS_NET_CONNECT_TCP;
	if (abi >= 5) {
		ra.handled_access_fs |= LANDLOCK_ACCESS_FS_IOCTL_DEV;
		file_rights |= LANDLOCK_ACCESS_FS_IOCTL_DEV;
	}
#ifdef LANDLOCK_SCOPE_SIGNAL
	if (abi >= 6)
		ra.scoped = LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL;
#endif
	rfd = (int)syscall(SYS_landlock_create_ruleset, &ra, sizeof(ra), 0);
	if (rfd < 0) {
		logmsg(0, "worker: Landlock ruleset failed: %s", strerror(errno));
		return;
	}
	snprintf(gpu, sizeof(gpu), "/dev/nvidia%d", g_gpu_minor);
	for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
		struct landlock_path_beneath_attr pb = { .allowed_access = file_rights };

		pb.parent_fd = open(paths[i], O_PATH | O_CLOEXEC);
		if (pb.parent_fd < 0)
			continue;   /* opening it later fails the same way */
		if (syscall(SYS_landlock_add_rule, rfd, LANDLOCK_RULE_PATH_BENEATH, &pb, 0))
			logmsg(0, "worker: Landlock rule for %s failed: %s", paths[i],
			       strerror(errno));
		close(pb.parent_fd);
	}
	if (syscall(SYS_landlock_restrict_self, rfd, 0))
		logmsg(0, "worker: Landlock restrict failed: %s", strerror(errno));
	else
		logmsg(0, "worker: sandboxed (Landlock ABI %d)", abi);
	close(rfd);
}

static void worker_main(int sock, uint32_t tgid, int slot)
{
	struct nvpv_rmsg m;

	prctl(PR_SET_PDEATHSIG, SIGKILL);
	prctl(PR_SET_NAME, "nvpv-worker");
	W_slot = slot;
	worker_sandbox();
	logmsg(1, "worker for guest process %u", tgid);

	for (;;) {
		ssize_t n = recv(sock, &m, sizeof(m), 0);

		if (n != sizeof(m))
			break;   /* main closed the socket: no more sessions */
		switch (m.op) {
		case NVPV_ROP_OPEN:   m.ret = w_open(&m); break;
		case NVPV_ROP_CLOSE:  m.ret = w_close(&m); break;
		case NVPV_ROP_IOCTL:  m.ret = w_ioctl(&m); break;
		case NVPV_ROP_MMAP:   m.ret = w_mmap(&m); break;
		case NVPV_ROP_MUNMAP: m.ret = w_munmap(&m); break;
		default:              m.ret = -ENOSYS; break;
		}
		if (send(sock, &m, sizeof(m), 0) != sizeof(m))
			break;
	}
	/* Exiting: the kernel closes the fds, nvidia.ko/nvidia-uvm clean up. */
	for (int i = 0; i < MAX_MAPS; i++)
		if (W_map[i].len)
			w_unmap(&W_map[i]);
	_exit(0);
}

/* =================================================================== */
/*                           MAIN PROCESS                               */
/* =================================================================== */

struct worker { uint32_t tgid; pid_t pid; int sock; int nsess; };
struct msess  { uint32_t id; int worker; };

static struct worker M_w[MAX_WORKERS];
static struct msess  M_s[MAX_SESSIONS];
static struct nvpv_hello g_hello;

static void worker_stop(int i)
{
	if (!M_w[i].pid)
		return;
	close(M_w[i].sock);
	kill(M_w[i].pid, SIGKILL);
	waitpid(M_w[i].pid, NULL, 0);
	logmsg(1, "worker of guest process %u stopped", M_w[i].tgid);
	memset(&M_w[i], 0, sizeof(M_w[i]));
	__atomic_store_n(&g_vram->used[i], 0, __ATOMIC_RELAXED);   /* its memory is freed */
	for (int k = 0; k < MAX_SESSIONS; k++)
		if (M_s[k].id && M_s[k].worker == i)
			memset(&M_s[k], 0, sizeof(M_s[k]));
}

static int worker_get(uint32_t tgid)
{
	int sv[2], free_slot = -1;
	pid_t pid;

	for (int i = 0; i < MAX_WORKERS; i++) {
		if (M_w[i].pid && M_w[i].tgid == tgid)
			return i;
		if (!M_w[i].pid && free_slot < 0)
			free_slot = i;
	}
	if (free_slot < 0)
		return -EMFILE;
	if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv) < 0)
		return -errno;
	pid = fork();
	if (pid < 0) {
		close(sv[0]);
		close(sv[1]);
		return -errno;
	}
	if (pid == 0) {
		close(sv[0]);
		close(g_evt_pipe[0]);
		for (int i = 0; i < MAX_WORKERS; i++)
			if (M_w[i].pid)
				close(M_w[i].sock);
		worker_main(sv[1], tgid, free_slot);
	}
	close(sv[1]);
	M_w[free_slot] = (struct worker){ .tgid = tgid, .pid = pid, .sock = sv[0] };
	return free_slot;
}

static int forward(int wi, struct nvpv_rmsg *m)
{
	if (send(M_w[wi].sock, m, sizeof(*m), 0) != sizeof(*m) ||
	    recv(M_w[wi].sock, m, sizeof(*m), 0) != sizeof(*m)) {
		logmsg(0, "worker %d (guest process %u) lost", M_w[wi].pid, M_w[wi].tgid);
		worker_stop(wi);
		return -EIO;
	}
	return m->ret;
}

static struct msess *sess_find(uint32_t id)
{
	for (int i = 0; i < MAX_SESSIONS; i++)
		if (id && M_s[i].id == id)
			return &M_s[i];
	return NULL;
}

static int handle(struct nvpv_rmsg *m)
{
	struct msess *ms;
	int wi, ret;

	if (m->magic != NVPV_RELAY_MAGIC)
		return -EPROTO;

	switch (m->op) {
	case NVPV_ROP_HELLO:
		if (!heap_ok(0, sizeof(g_hello)))
			return -ENOSPC;
		memcpy(S.heap, &g_hello, sizeof(g_hello));
		return 0;

	case NVPV_ROP_OPEN:
		if (!m->session || sess_find(m->session))
			return -EINVAL;
		ms = sess_find(0);
		for (int i = 0; i < MAX_SESSIONS && !ms; i++)
			if (!M_s[i].id)
				ms = &M_s[i];
		if (!ms)
			return -EMFILE;
		wi = worker_get(m->tgid);
		if (wi < 0)
			return wi;
		ret = forward(wi, m);
		if (ret == 0) {
			*ms = (struct msess){ .id = m->session, .worker = wi };
			M_w[wi].nsess++;
		} else if (M_w[wi].pid && M_w[wi].nsess == 0) {
			worker_stop(wi);
		}
		return ret;

	case NVPV_ROP_CLOSE:
	case NVPV_ROP_IOCTL:
	case NVPV_ROP_MMAP:
	case NVPV_ROP_MUNMAP:
		ms = sess_find(m->session);
		if (!ms)
			return -EBADF;
		wi = ms->worker;
		ret = forward(wi, m);
		if (m->op == NVPV_ROP_CLOSE && M_w[wi].pid) {
			memset(ms, 0, sizeof(*ms));
			if (--M_w[wi].nsess == 0)
				worker_stop(wi);   /* guest process gone: host process too */
		}
		return ret;
	}
	return -ENOSYS;
}

static uint32_t g_cmd_tail, g_rsp_head;

static unsigned process_ring(void)
{
	struct nvpv_shm_hdr *h = S.hdr;
	const uint32_t mask = NVPV_RING_ENTRIES - 1;
	uint32_t head = load_acq(&h->cmd_head);
	unsigned done = 0;

	if (head - g_cmd_tail > NVPV_RING_ENTRIES) {
		logmsg(0, "inconsistent ring: ignored");
		g_cmd_tail = head;
		store_rel(&h->cmd_tail, g_cmd_tail);
		return 0;
	}
	while (g_cmd_tail != head) {
		struct nvpv_rmsg m;

		if (g_rsp_head - load_acq(&h->rsp_tail) >= NVPV_RING_ENTRIES)
			break;
		memcpy(&m, &S.cmd[g_cmd_tail & mask], sizeof(m));
		m.ret = handle(&m);
		m.magic = NVPV_RELAY_MAGIC;
		memcpy(&S.rsp[g_rsp_head & mask], &m, sizeof(m));
		g_rsp_head++;
		g_cmd_tail++;
		store_rel(&h->rsp_head, g_rsp_head);
		store_rel(&h->cmd_tail, g_cmd_tail);
		done++;
	}
	return done;
}

/* ------------------------------------------------------------ RM events */

static uint32_t g_evt_head, g_evt_drop_seen;

/* At start-up and on each guest reset (the device reset leaves page 0
 * beyond the header alone). The magic goes last: it says the ring works. */
static void evt_ring_init(void)
{
	store_rel(&g_evt->magic, 0);
	g_evt->mask = NVPV_EVT_RING_ENTRIES - 1;
	g_evt->drop = 0;
	memset(g_evt->sessions, 0, sizeof(g_evt->sessions));
	g_evt_head = 0;
	g_evt_drop_seen = 0;
	store_rel(&g_evt->tail, 0);
	store_rel(&g_evt->head, 0);
	store_rel(&g_evt->magic, NVPV_EVT_MAGIC);
}

/* Drains the session ids the workers posted into the ring. Returns true
 * when the guest must be told (events pushed or lost). Only head and the
 * entries are ours; tail is the guest's and is not trusted. */
static bool evt_drain(void)
{
	const uint32_t mask = NVPV_EVT_RING_ENTRIES - 1;
	uint32_t buf[256], drop = 0;
	bool pushed = false;
	ssize_t n;

	while ((n = read(g_evt_pipe[0], buf, sizeof(buf))) > 0) {
		for (ssize_t i = 0; i < n / (ssize_t)sizeof(buf[0]); i++) {
			uint32_t used = g_evt_head - load_acq(&g_evt->tail);

			if (used > NVPV_EVT_RING_ENTRIES) {
				/* tail ahead of head, or garbage: start over from it. */
				g_evt_head = load_acq(&g_evt->tail);
				used = 0;
			}
			if (used == NVPV_EVT_RING_ENTRIES) {
				drop++;
				continue;
			}
			g_evt->sessions[g_evt_head & mask] = buf[i];
			store_rel(&g_evt->head, ++g_evt_head);
			pushed = true;
		}
	}
	if (drop) {
		__atomic_fetch_add(&g_evt->drop, drop, __ATOMIC_RELAXED);
		logmsg(1, "RM events: ring full, %u lost", drop);
	}
	/* Also counts what workers lost when the pipe was full. */
	drop = __atomic_load_n(&g_evt->drop, __ATOMIC_RELAXED);
	if (drop != g_evt_drop_seen) {
		g_evt_drop_seen = drop;
		pushed = true;
	}
	return pushed;
}

static void read_text(const char *path, char *dst, size_t len)
{
	FILE *f = fopen(path, "r");
	size_t n = 0;

	if (f) {
		n = fread(dst, 1, len - 1, f);
		fclose(f);
	}
	dst[n] = '\0';
}

/* Extracts "620.73.04" from the /proc/driver/nvidia/version line. */
static void parse_version(const char *text, char *out, size_t len)
{
	const char *p = text;

	out[0] = '\0';
	while (*p) {
		unsigned a, b, c;
		int n = 0;

		/* sscanf skips leading spaces: require a digit right here. */
		if (*p >= '0' && *p <= '9' && (p == text || p[-1] == ' ') &&
		    sscanf(p, "%u.%u.%u%n", &a, &b, &c, &n) == 3 && n > 5) {
			snprintf(out, len, "%.*s", n, p);
			return;
		}
		p++;
	}
}

static int drop_privileges(const char *user)
{
	struct passwd *pw = getpwnam(user);

	if (!pw) {
		logmsg(0, "unknown user %s", user);
		return -1;
	}
	if (setgroups(0, NULL) || setgid(pw->pw_gid) || setuid(pw->pw_uid)) {
		perror("drop_privileges");
		return -1;
	}
	logmsg(0, "privileges dropped to %s", user);
	return 0;
}

static volatile sig_atomic_t g_stop;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void usage(const char *argv0)
{
	fprintf(stderr,
		"usage: %s --uuid UUID [--user NAME] [--gpu-minor N] [-v]\n"
		"  --uuid       UUID of the nv_paravirt_mdev instance\n"
		"  --user       drop to this unprivileged user after attaching\n"
		"  --gpu-minor  host /dev/nvidiaN exposed as the guest's /dev/nvidia0 (0)\n"
		"  --guest-ram  QEMU guest RAM file (memory-backend-file,share=on): needed\n"
		"               for CUDA, which lets the GPU access its process memory\n"
		"  --guest-ram-low  MiB of RAM below 4 GiB (default: all of it)\n"
		"  --vram-quota SIZE  most video memory the VM may hold, in MiB or with a\n"
		"               K/M/G suffix (default: no quota)\n",
		argv0);
}

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "uuid", required_argument, NULL, 'u' },
		{ "user", required_argument, NULL, 'U' },
		{ "gpu-minor", required_argument, NULL, 'g' },
		{ "guest-ram", required_argument, NULL, 'r' },
		{ "guest-ram-low", required_argument, NULL, 'l' },
		{ "vram-quota", required_argument, NULL, 'q' },
		{ "verbose", no_argument, NULL, 'v' },
		{ NULL, 0, NULL, 0 },
	};
	struct nvpv_attach att = { 0 };
	struct nvpv_info info;
	const char *user = NULL;
	uint32_t gen;
	int efd, opt;

	const char *ram_path = NULL;
	uint64_t ram_low = 0, quota = 0;

	while ((opt = getopt_long(argc, argv, "u:U:g:r:l:q:v", opts, NULL)) != -1) {
		switch (opt) {
		case 'u': snprintf(att.uuid, sizeof(att.uuid), "%s", optarg); break;
		case 'U': user = optarg; break;
		case 'g': g_gpu_minor = atoi(optarg); break;
		case 'r': ram_path = optarg; break;
		case 'l': ram_low = strtoull(optarg, NULL, 0) << 20; break;
		case 'q': {
			char *end;
			uint64_t v = strtoull(optarg, &end, 0);

			switch (*end) {
			case 'K': case 'k': quota = v << 10; break;
			case 'G': case 'g': quota = v << 30; break;
			case 'M': case 'm': case '\0': quota = v << 20; break;
			default: usage(argv[0]); return 2;
			}
			break;
		}
		case 'v': g_verbose++; break;
		default: usage(argv[0]); return 2;
		}
	}
	if (!att.uuid[0]) {
		usage(argv[0]);
		return 2;
	}

	if (getenv("NVPV_DUMP_CTRL"))
		g_dump_ctrl = (uint32_t)strtoul(getenv("NVPV_DUMP_CTRL"), NULL, 0);

	/* Version lock: this binary only speaks the ABI it was generated for. */
	g_hello.relay_version = NVPV_RELAY_VERSION;
	read_text("/proc/driver/nvidia/version", g_hello.proc_version,
		  sizeof(g_hello.proc_version));
	read_text("/proc/driver/nvidia/params", g_hello.proc_params,
		  sizeof(g_hello.proc_params));
	parse_version(g_hello.proc_version, g_hello.nv_version, sizeof(g_hello.nv_version));
	if (strcmp(g_hello.nv_version, NVPV_NV_VERSION)) {
		logmsg(0, "host driver '%s', relay generated for %s: regenerate the ABI",
		       g_hello.nv_version, NVPV_NV_VERSION);
		return 1;
	}

	g_ctl_fd = open("/dev/" NVPV_CTL_NAME, O_RDWR | O_CLOEXEC);
	if (g_ctl_fd < 0 || ioctl(g_ctl_fd, NVPV_IOC_ATTACH, &att) < 0 ||
	    ioctl(g_ctl_fd, NVPV_IOC_GET_INFO, &info) < 0) {
		perror("/dev/nvpv");
		return 1;
	}
	S.size = info.shm_size;
	S.base = mmap(NULL, S.size, PROT_READ | PROT_WRITE, MAP_SHARED, g_ctl_fd, 0);
	if (S.base == MAP_FAILED) {
		perror("mmap shm");
		return 1;
	}
	S.hdr = (struct nvpv_shm_hdr *)S.base;
	S.cmd = (struct nvpv_msg *)(S.base + NVPV_CMD_RING_OFF);
	S.rsp = (struct nvpv_msg *)(S.base + NVPV_RSP_RING_OFF);
	S.heap = S.base + NVPV_HEAP_OFF;
	S.heap_size = S.size - NVPV_HEAP_OFF;
	g_evt = (struct nvpv_evt_ring *)(S.base + NVPV_EVT_RING_OFF);
	evt_ring_init();
	/* Main keeps the write end open too: with no writer left the read end
	 * would poll as always ready (POLLHUP). */
	if (pipe2(g_evt_pipe, O_NONBLOCK | O_CLOEXEC) < 0) {
		perror("event pipe");
		return 1;
	}

	efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	if (efd < 0 || ioctl(g_ctl_fd, NVPV_IOC_SET_DOORBELL, &efd) < 0) {
		perror("doorbell");
		return 1;
	}
	if (ram_path) {
		struct stat st;

		g_ram_fd = open(ram_path, O_RDWR | O_CLOEXEC);
		if (g_ram_fd < 0 || fstat(g_ram_fd, &st) < 0) {
			perror(ram_path);
			return 1;
		}
		g_ram_size = (uint64_t)st.st_size;
		g_ram_low = ram_low && ram_low < g_ram_size ? ram_low : g_ram_size;
		logmsg(0, "guest RAM: %s, %llu MiB (%llu below 4 GiB)", ram_path,
		       (unsigned long long)(g_ram_size >> 20), (unsigned long long)(g_ram_low >> 20));
	}
	/* Shared with the workers, which are forked later. */
	g_vram = mmap(NULL, sizeof(*g_vram), PROT_READ | PROT_WRITE,
		      MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (g_vram == MAP_FAILED) {
		perror("mmap vram");
		return 1;
	}
	g_vram->quota = quota;
	if (quota)
		logmsg(0, "VRAM quota: %llu MiB", (unsigned long long)(quota >> 20));
	if (user && drop_privileges(user))
		return 1;

	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);
	signal(SIGPIPE, SIG_IGN);

	gen = load_acq(&S.hdr->generation);
	g_cmd_tail = load_acq(&S.hdr->cmd_tail);
	g_rsp_head = load_acq(&S.hdr->rsp_head);
	logmsg(0, "relay ready: host driver %s, guest /dev/nvidia0 -> /dev/nvidia%d",
	       g_hello.nv_version, g_gpu_minor);

	while (!g_stop) {
		struct pollfd p[2] = {
			{ .fd = efd, .events = POLLIN },
			{ .fd = g_evt_pipe[0], .events = POLLIN },
		};
		uint64_t cnt;
		uint32_t cur, bits = 0;

		if (poll(p, 2, 100) < 0 && errno != EINTR)
			break;
		if (p[0].revents & POLLIN)
			(void)!read(efd, &cnt, sizeof(cnt));

		cur = load_acq(&S.hdr->generation);
		if (cur != gen) {
			logmsg(0, "guest reset (generation %u -> %u): stopping all workers", gen, cur);
			for (int i = 0; i < MAX_WORKERS; i++)
				worker_stop(i);
			ioctl(g_ctl_fd, NVPV_IOC_UNEXPORT_ALL);
			gen = cur;
			g_cmd_tail = load_acq(&S.hdr->cmd_tail);
			g_rsp_head = load_acq(&S.hdr->rsp_head);
			/* Workers are gone: what they posted is for the old guest. */
			while (read(g_evt_pipe[0], &cnt, sizeof(cnt)) > 0)
				;
			evt_ring_init();
			continue;
		}
		if (process_ring())
			bits |= NVPV_IRQ_RSP;
		/* After process_ring: ids posted while main waited on a worker. */
		if (evt_drain())
			bits |= NVPV_IRQ_EVENT;
		if (bits)
			ioctl(g_ctl_fd, NVPV_IOC_RAISE_IRQ, &bits);
	}

	for (int i = 0; i < MAX_WORKERS; i++)
		worker_stop(i);
	ioctl(g_ctl_fd, NVPV_IOC_UNEXPORT_ALL);
	store_rel(&g_evt->magic, 0);   /* no one relays events any more */
	logmsg(0, "stopped");
	return 0;
}
