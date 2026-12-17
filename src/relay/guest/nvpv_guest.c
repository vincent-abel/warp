// SPDX-License-Identifier: GPL-2.0-only
/*
 * nvpv_guest.c - Guest driver: impersonates the NVIDIA kernel interface.
 *
 * Creates /dev/nvidiactl, /dev/nvidia0 and /dev/nvidia-uvm, plus
 * /proc/driver/nvidia/{version,params}, so that the UNMODIFIED NVIDIA
 * userspace (libcuda, libnvidia-ml, ...) at the host's exact version runs in
 * the VM without nvidia.ko. Every open/ioctl/mmap is relayed to the host
 * daemon nv_relay_daemon through the virtual PCI device 1b36:00f0:
 *
 *   ioctl : parameters (+ embedded buffers) -> BAR2 heap -> daemon replays
 *           on the real /dev/nvidia* nodes -> results copied back
 *   mmap  : daemon mmaps the real node, nv_paravirt_mdev.ko re-exports the
 *           pages in BAR4, and we map the matching slice of BAR4 here
 *           (io_remap_pfn_range): CPU accesses and GPU doorbells go
 *           straight to the host memory, with no VM exit.
 *
 * Fd fields inside parameters (REGISTER_FD, MAP_MEMORY, rmCtrlFd of UVM, ...)
 * are translated into session ids: the daemon turns them back into host fds.
 *
 * Exact ABI (sizes, offsets, allowed controls): include/nvpv_nv_abi.h,
 * generated from the NVIDIA headers of the pinned version.
 */
#define pr_fmt(fmt) KBUILD_MODNAME ": " fmt

#include <linux/module.h>
#include <linux/pci.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/fs.h>
#include <linux/file.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/idr.h>
#include <linux/mm.h>
#include <linux/mman.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/uaccess.h>
#include <linux/wait.h>
#include <linux/delay.h>
#include <linux/sched.h>
#include <linux/proc_fs.h>
#include <linux/seq_file.h>
#include <linux/overflow.h>
#include <linux/poll.h>

#include "../include/nvpv_relay.h"
#include "../include/nvpv_nv_abi.h"

#define NV_MAJOR          195
#define NV_CTL_MINOR      255
#define NV_GPU0_MINOR     0
#define NVPV_BAR_REGS     0
#define NVPV_BAR_SHM      2
#define NVPV_BAR_WINDOW   4
#define NVPV_TIMEOUT      (60 * HZ)

/* --------------------------------------------------------------- device */

static struct nvpv_g {
	struct pci_dev *pdev;
	void __iomem *regs;
	u8 *shm;
	u64 shm_size;
	struct nvpv_shm_hdr *hdr;
	struct nvpv_msg *cmd_ring, *rsp_ring;   /* 256-byte slots */
	u8 *heap;
	u64 heap_size;
	phys_addr_t win_phys;
	u64 win_size;

	struct mutex lock;      /* one request in flight (heap ownership) */
	wait_queue_head_t wq;
	u32 seq;
	bool use_irq;
	bool broken;            /* protocol desynchronised: everything -EIO */

	struct nvpv_hello *hello;
	struct ida sessions;

	dev_t uvm_devt;
	struct cdev uvm_cdev;
	bool nv_major_ok;
	bool class_ok;
	struct device *dev_ctl, *dev_gpu0, *dev_uvm;
	struct proc_dir_entry *proc_dir;
} g;

struct nvpv_sess {
	u32 id;
	u32 node;
	wait_queue_head_t wq;       /* poll(): RM events (not relayed yet) */
};

/*
 * Guest memory registered with RM as an OS descriptor (NV01_MEMORY_SYSTEM_
 * OS_DESCRIPTOR): CUDA hands RM ranges of its own process memory for the GPU
 * to read and write directly. Their pages stay pinned here (FOLL_LONGTERM:
 * the GPU DMAs into them) until RM frees the object or the file is closed.
 * The host daemon maps the same guest-physical pages from QEMU's RAM file.
 */
struct nvpv_osdesc {
	struct list_head node;
	u32 session;                /* file that created it, for cleanup */
	u32 hroot, hobj;            /* RM client and memory handles */
	struct page **pages;
	unsigned long npages;
};

static LIST_HEAD(nvpv_osdescs);
static DEFINE_MUTEX(nvpv_osdesc_lock);

static void nvpv_osdesc_put(struct nvpv_osdesc *od)
{
	unpin_user_pages(od->pages, od->npages);
	kvfree(od->pages);
	kfree(od);
}

/* RM freed hObj of client hRoot (or the whole client: hObj == hRoot). */
static void nvpv_osdesc_freed(u32 hroot, u32 hobj)
{
	struct nvpv_osdesc *od, *t;

	mutex_lock(&nvpv_osdesc_lock);
	list_for_each_entry_safe(od, t, &nvpv_osdescs, node) {
		if (od->hroot == hroot && (hobj == hroot || od->hobj == hobj)) {
			list_del(&od->node);
			nvpv_osdesc_put(od);
		}
	}
	mutex_unlock(&nvpv_osdesc_lock);
}

static void nvpv_osdesc_release_session(u32 session)
{
	struct nvpv_osdesc *od, *t;

	mutex_lock(&nvpv_osdesc_lock);
	list_for_each_entry_safe(od, t, &nvpv_osdescs, node) {
		if (od->session == session) {
			list_del(&od->node);
			nvpv_osdesc_put(od);
		}
	}
	mutex_unlock(&nvpv_osdesc_lock);
}

struct nvpv_map {
	u32 session;
	u64 window_off;
	u64 len;
};

static const struct file_operations nvpv_fops;

/* -------------------------------------------------------------- transport */

static irqreturn_t nvpv_irq(int irq, void *data)
{
	u32 st = readl(g.regs + NVPV_REG_IRQ_STATUS);

	if (!st)
		return IRQ_NONE;
	writel(st, g.regs + NVPV_REG_IRQ_ACK);
	wake_up(&g.wq);
	return IRQ_HANDLED;
}

static bool nvpv_rsp_ready(u32 tail)
{
	return smp_load_acquire(&g.hdr->rsp_head) != tail;
}

/*
 * Sends m (already filled, heap prepared) and waits for ITS reply, copied
 * back into m. Caller holds g.lock. Waits are not interruptible: abandoning
 * a request midway would desynchronise the rings.
 */
static int nvpv_call(struct nvpv_rmsg *m)
{
	const u32 mask = NVPV_RING_ENTRIES - 1;
	struct nvpv_shm_hdr *h = g.hdr;
	u32 head, tail, seq;
	unsigned long deadline;

	lockdep_assert_held(&g.lock);
	if (g.broken)
		return -EIO;

	seq = ++g.seq;
	m->magic = NVPV_RELAY_MAGIC;
	m->seq = seq;

	head = READ_ONCE(h->cmd_head);
	if (head - smp_load_acquire(&h->cmd_tail) >= NVPV_RING_ENTRIES)
		return -EBUSY;   /* impossible with one request in flight */
	memcpy(&g.cmd_ring[head & mask], m, sizeof(*m));
	smp_store_release(&h->cmd_head, head + 1);
	writel(1, g.regs + NVPV_REG_DOORBELL);

	tail = READ_ONCE(h->rsp_tail);
	if (g.use_irq) {
		if (!wait_event_timeout(g.wq, nvpv_rsp_ready(tail), NVPV_TIMEOUT))
			goto timeout;
	} else {
		deadline = jiffies + NVPV_TIMEOUT;
		while (!nvpv_rsp_ready(tail)) {
			if (time_after(jiffies, deadline))
				goto timeout;
			usleep_range(20, 60);
		}
	}

	memcpy(m, &g.rsp_ring[tail & mask], sizeof(*m));
	smp_store_release(&h->rsp_tail, tail + 1);
	if (m->magic != NVPV_RELAY_MAGIC || m->seq != seq) {
		pr_err("reply out of sequence (seq %u, expected %u): relay stopped\n",
		       m->seq, seq);
		g.broken = true;
		return -EIO;
	}
	return m->ret;

timeout:
	pr_err("no reply from the host daemon in %d s: relay stopped\n",
	       NVPV_TIMEOUT / HZ);
	g.broken = true;
	return -EIO;
}

static int nvpv_simple(u32 op, u32 session, u32 node)
{
	struct nvpv_rmsg m = { .op = op, .session = session, .node = node,
			       .tgid = task_tgid_nr(current) };
	int ret;

	mutex_lock(&g.lock);
	ret = nvpv_call(&m);
	mutex_unlock(&g.lock);
	return ret;
}

/* ------------------------------------------------------- fd translation */

/* Turns a guest fd into the session id of one of our files, or -EBADF. */
static int nvpv_fd_to_session(int fd, u32 *session)
{
	CLASS(fd, f)(fd);
	struct nvpv_sess *s;

	if (fd_empty(f) || fd_file(f)->f_op != &nvpv_fops)
		return -EBADF;
	s = fd_file(f)->private_data;
	*session = s->id;
	return 0;
}

/* --------------------------------------------------------- ioctl relay */

struct nvpv_req {
	u32 node, nr, len;          /* nr: RM escape number or UVM command */
	void __user *uptr;          /* where the main block lives in userspace */
	u8 *main;
	u32 naux;
	struct {
		u8 *buf;
		u64 user_ptr;           /* original pointer (restored before copy-out) */
		u32 len, ptr_off;
		u8 parent, copy_in, copy_out;
	} aux[NVPV_MAX_AUX];
	u32 nfd;
	struct { u32 off; s32 orig; } fds[NVPV_MAX_FDS];
	u32 evt_aux;                /* 1 + aux holding an OS event fd, 0 = none */
	u64 evt_orig;
	struct nvpv_osdesc *od;     /* OS descriptor pinned for this request */
};

static u64 rd64(const u8 *p) { u64 v; memcpy(&v, p, 8); return v; }
static u32 rd32(const u8 *p) { u32 v; memcpy(&v, p, 4); return v; }
static void wr64(u8 *p, u64 v) { memcpy(p, &v, 8); }
static void wr32(u8 *p, u32 v) { memcpy(p, &v, 4); }

static void nvpv_req_free(struct nvpv_req *r)
{
	if (r->od)
		nvpv_osdesc_put(r->od);
	for (u32 i = 0; i < r->naux; i++)
		kvfree(r->aux[i].buf);
	kvfree(r->main);
}

static int nvpv_add_fd(struct nvpv_req *r, u32 off)
{
	u32 session;
	s32 fd;
	int ret;

	if (off + 4 > r->len || r->nfd >= NVPV_MAX_FDS)
		return -EINVAL;
	fd = (s32)rd32(r->main + off);
	r->fds[r->nfd].off = off;
	r->fds[r->nfd].orig = fd;
	r->nfd++;
	if (fd < 0) {
		wr32(r->main + off, U32_MAX);   /* "no fd": passed through as is */
		return 0;
	}
	ret = nvpv_fd_to_session(fd, &session);
	if (ret)
		return ret;
	wr32(r->main + off, session);
	return 0;
}

/* Adds an embedded buffer whose pointer is at ptr_off in parent. */
static int nvpv_add_aux(struct nvpv_req *r, u8 parent, u32 ptr_off, u64 len,
			bool in, bool out)
{
	const u8 *pblk = parent == NVPV_AUX_PARENT_MAIN ? r->main : r->aux[parent].buf;
	u32 plen = parent == NVPV_AUX_PARENT_MAIN ? r->len : r->aux[parent].len;
	u64 uptr;
	u32 i = r->naux;

	if (ptr_off + 8 > plen)
		return -EINVAL;
	uptr = rd64(pblk + ptr_off);
	if (!uptr || !len)
		return 0;                       /* NULL pointer: nothing to copy */
	if (len > NVPV_MAX_AUX_LEN || i >= NVPV_MAX_AUX)
		return -E2BIG;

	r->aux[i].buf = kvzalloc(len, GFP_KERNEL);
	if (!r->aux[i].buf)
		return -ENOMEM;
	r->aux[i].user_ptr = uptr;
	r->aux[i].len = len;
	r->aux[i].ptr_off = ptr_off;
	r->aux[i].parent = parent;
	r->aux[i].copy_in = in;
	r->aux[i].copy_out = out;
	r->naux++;
	if (in && copy_from_user(r->aux[i].buf, u64_to_user_ptr(uptr), len))
		return -EFAULT;
	return 0;
}

/*
 * Test only: forward the calls this driver would refuse, so that the host
 * daemon's own policy is what refuses them (tests/vm probe). The guest is
 * untrusted anyway: this changes nothing for the host's safety.
 */
static bool host_policy_test;
module_param(host_policy_test, bool, 0644);
MODULE_PARM_DESC(host_policy_test, "Test: let refused calls through to the host policy");

static int nvpv_prep_control(struct nvpv_req *r)
{
	u32 cmd, flags, psize;
	int ret;

	if (r->len != NVPV_SZ_NVOS54_PARAMETERS)
		return -EINVAL;
	cmd = rd32(r->main + NVPV_OFF_NVOS54_PARAMETERS_cmd);
	flags = rd32(r->main + NVPV_OFF_NVOS54_PARAMETERS_flags);
	psize = rd32(r->main + NVPV_OFF_NVOS54_PARAMETERS_paramsSize);

	/* OS_UNIX controls handle fds (export/import of objects): v1 refuses them. */
	if ((cmd >> 8) == NVPV_CTRL_OS_UNIX_INTERFACE && !host_policy_test &&
	    cmd != NVPV_CTRL_OS_UNIX_MEMACCT_GET_IMPL) {   /* fd-free query */
		pr_info_ratelimited("control 0x%08x (OS_UNIX) refused\n", cmd);
		return -EPERM;
	}

	ret = nvpv_add_aux(r, NVPV_AUX_PARENT_MAIN, NVPV_OFF_NVOS54_PARAMETERS_params,
			   psize, true, true);
	if (ret || r->naux == 0)
		return ret;

	for (size_t i = 0; i < ARRAY_SIZE(nvpv_emb_table); i++) {
		const struct nvpv_emb_desc *d = &nvpv_emb_table[i];
		u64 count, bytes;

		if (d->cmd != cmd)
			continue;
		if (d->flags & NVPV_EMB_DENY) {
			if (host_policy_test)
				continue;
			pr_info_ratelimited("control 0x%08x refused (hardware/debug access)\n", cmd);
			return -EPERM;
		}
		/* Already serialised by the library: no nested pointer. */
		if (flags & NVPV_NVOS54_FLAGS_FINN_SERIALIZED)
			continue;
		if (psize != d->params_size)
			return -EINVAL;
		count = d->count_size == 8 ? rd64(r->aux[0].buf + d->count_off)
					   : rd32(r->aux[0].buf + d->count_off);
		if (check_mul_overflow(count, (u64)d->elem_size, &bytes))
			return -EINVAL;
		ret = nvpv_add_aux(r, 0, d->ptr_off, bytes,
				   !(d->flags & NVPV_EMB_NOIN), !(d->flags & NVPV_EMB_NOOUT));
		if (ret)
			return ret;
	}
	return 0;
}

/*
 * Size of the allocation parameters of a class. RM ignores the paramsSize
 * given by userspace (NVML passes 0) and uses its own class table, which the
 * generator extracts from resource_list.h. Unknown class: 0, RM will reply
 * NV_ERR_INVALID_CLASS itself.
 */
static u32 nvpv_alloc_param_size(u32 cls)
{
	for (size_t i = 0; i < ARRAY_SIZE(nvpv_alloc_table); i++)
		if (nvpv_alloc_table[i].cls == cls)
			return nvpv_alloc_table[i].size;
	return 0;
}

/*
 * NV01_EVENT_OS_EVENT: the "data" field of the parameters is not a pointer
 * but the fd registered earlier with NV_ESC_ALLOC_OS_EVENT. It becomes a
 * session id here, the host fd in the daemon, and is restored on return.
 */
static int nvpv_prep_os_event(struct nvpv_req *r, u32 class_off)
{
	u8 *p;
	u32 session;
	int ret;

	if (rd32(r->main + class_off) != NVPV_NV01_EVENT_OS_EVENT || !r->naux)
		return 0;
	p = r->aux[r->naux - 1].buf;
	r->evt_aux = r->naux;
	r->evt_orig = rd64(p + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data);
	ret = nvpv_fd_to_session((int)r->evt_orig, &session);
	if (ret)
		return ret;
	wr64(p + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data, session);
	return 0;
}

static int nvpv_prep_alloc(struct nvpv_req *r)
{
	u32 psize;
	int ret;

	if (r->len == NVPV_SZ_NVOS21_PARAMETERS) {
		psize = nvpv_alloc_param_size(rd32(r->main + NVPV_OFF_NVOS21_PARAMETERS_hClass));
		ret = nvpv_add_aux(r, NVPV_AUX_PARENT_MAIN,
				   NVPV_OFF_NVOS21_PARAMETERS_pAllocParms, psize, true, true);
		return ret ? ret : nvpv_prep_os_event(r, NVPV_OFF_NVOS21_PARAMETERS_hClass);
	}
	if (r->len != NVPV_SZ_NVOS64_PARAMETERS)
		return -EINVAL;
	psize = nvpv_alloc_param_size(rd32(r->main + NVPV_OFF_NVOS64_PARAMETERS_hClass));
	ret = nvpv_add_aux(r, NVPV_AUX_PARENT_MAIN,
			   NVPV_OFF_NVOS64_PARAMETERS_pAllocParms, psize, true, true);
	if (ret)
		return ret;
	ret = nvpv_prep_os_event(r, NVPV_OFF_NVOS64_PARAMETERS_hClass);
	if (ret)
		return ret;
	return nvpv_add_aux(r, NVPV_AUX_PARENT_MAIN,
			    NVPV_OFF_NVOS64_PARAMETERS_pRightsRequested,
			    NVPV_SZ_RS_ACCESS_MASK, true, false);
}

/*
 * ALLOC_MEMORY of an OS descriptor: pMemory/limit describe a range of the
 * calling process. Pin it, and send the daemon the guest-physical address of
 * each page instead of the data (an aux block "pointed to" by pMemory; the
 * daemon recognises it and maps those pages from the guest RAM file).
 */
static int nvpv_prep_osdesc(struct nvpv_req *r)
{
	u64 va = rd64(r->main + NVPV_OFF_NVOS02FD_pMemory);
	u64 limit = rd64(r->main + NVPV_OFF_NVOS02FD_limit);
	unsigned long npages, i;
	struct nvpv_osdesc *od;
	u64 *gpa;
	long pinned;
	u32 k;

	if (!va || limit >= SZ_1G * 4ULL)
		return -EINVAL;
	npages = PFN_UP(offset_in_page(va) + limit + 1);
	if (npages * sizeof(u64) > NVPV_MAX_AUX_LEN || r->naux >= NVPV_MAX_AUX)
		return -E2BIG;

	od = kzalloc(sizeof(*od), GFP_KERNEL);
	gpa = kvmalloc_array(npages, sizeof(u64), GFP_KERNEL);
	if (od)
		od->pages = kvmalloc_array(npages, sizeof(*od->pages), GFP_KERNEL);
	if (!od || !gpa || !od->pages) {
		if (od)
			kvfree(od->pages);
		kfree(od);
		kvfree(gpa);
		return -ENOMEM;
	}
	pinned = pin_user_pages_fast(va & PAGE_MASK, npages, FOLL_WRITE | FOLL_LONGTERM,
				     od->pages);
	if (pinned != (long)npages) {
		if (pinned > 0)
			unpin_user_pages(od->pages, pinned);
		kvfree(od->pages);
		kfree(od);
		kvfree(gpa);
		return pinned < 0 ? pinned : -EFAULT;
	}
	od->npages = npages;
	od->hroot = rd32(r->main + NVPV_OFF_NVOS02FD_hRoot);
	od->hobj = rd32(r->main + NVPV_OFF_NVOS02FD_hObjectNew);
	for (i = 0; i < npages; i++)
		gpa[i] = page_to_phys(od->pages[i]);
	r->od = od;

	k = r->naux++;
	r->aux[k].buf = (u8 *)gpa;
	r->aux[k].user_ptr = va;               /* restored into pMemory on return */
	r->aux[k].len = npages * sizeof(u64);
	r->aux[k].ptr_off = NVPV_OFF_NVOS02FD_pMemory;
	r->aux[k].parent = NVPV_AUX_PARENT_MAIN;
	r->aux[k].copy_in = true;
	r->aux[k].copy_out = false;
	return 0;
}

/* Classifies an RM escape: fixed, with fd, with buffers, or refused. */
static int nvpv_prep_rm(struct nvpv_req *r)
{
	switch (r->nr) {
	/* Pointer-free, fd-free structures. */
	case NVPV_NV_ESC_RM_FREE:
	case NVPV_NV_ESC_RM_ALLOC_OBJECT:
	case NVPV_NV_ESC_RM_UNMAP_MEMORY:
	case NVPV_NV_ESC_RM_ALLOC_CONTEXT_DMA2:
	case NVPV_NV_ESC_RM_MAP_MEMORY_DMA:
	case NVPV_NV_ESC_RM_UNMAP_MEMORY_DMA:
	case NVPV_NV_ESC_RM_BIND_CONTEXT_DMA:
	case NVPV_NV_ESC_RM_DUP_OBJECT:
	case NVPV_NV_ESC_RM_SHARE:
	case NVPV_NV_ESC_STATUS_CODE:
	case NVPV_NV_ESC_CHECK_VERSION_STR:
	case NVPV_NV_ESC_SYS_PARAMS:
	case NVPV_NV_ESC_NUMA_INFO:
	case NVPV_NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO:   /* bookkeeping label only */
	case NVPV_NV_ESC_QUERY_DEVICE_INTR:
	case NVPV_NV_ESC_WAIT_OPEN_COMPLETE:
	case NVPV_NV_ESC_CARD_INFO:
	case NVPV_NV_ESC_ATTACH_GPUS_TO_FD:
		return 0;

	case NVPV_NV_ESC_RM_CONTROL:
		return nvpv_prep_control(r);
	case NVPV_NV_ESC_RM_ALLOC:
		return nvpv_prep_alloc(r);

	case NVPV_NV_ESC_RM_ALLOC_MEMORY:
		if (r->len != NVPV_SZ_nv_ioctl_nvos02_parameters_with_fd)
			return -EINVAL;
		if (rd32(r->main + NVPV_OFF_NVOS02FD_hClass) ==
		    NVPV_NV01_MEMORY_SYSTEM_OS_DESCRIPTOR) {
			int ret = nvpv_prep_osdesc(r);

			if (ret)
				return ret;
		}
		return nvpv_add_fd(r, NVPV_OFF_NVOS02FD_fd);

	case NVPV_NV_ESC_RM_MAP_MEMORY:
		if (r->len != NVPV_SZ_nv_ioctl_nvos33_parameters_with_fd)
			return -EINVAL;
		return nvpv_add_fd(r, NVPV_OFF_NVOS33FD_fd);

	case NVPV_NV_ESC_RM_VID_HEAP_CONTROL:
		if (r->len != NVPV_SZ_NVOS32_PARAMETERS)
			return -EINVAL;
		if (rd32(r->main + NVPV_OFF_NVOS32_PARAMETERS_function) ==
		    NVPV_NVOS32_FUNCTION_ALLOC_OS_DESCRIPTOR && !host_policy_test)
			return -EPERM;
		return 0;

	case NVPV_NV_ESC_REGISTER_FD:
		if (r->len != NVPV_SZ_nv_ioctl_register_fd_t)
			return -EINVAL;
		return nvpv_add_fd(r, NVPV_OFF_nv_ioctl_register_fd_t_ctl_fd);

	case NVPV_NV_ESC_ALLOC_OS_EVENT:
		if (r->len != NVPV_SZ_nv_ioctl_alloc_os_event_t)
			return -EINVAL;
		return nvpv_add_fd(r, NVPV_OFF_nv_ioctl_alloc_os_event_t_fd);

	case NVPV_NV_ESC_FREE_OS_EVENT:
		if (r->len != NVPV_SZ_nv_ioctl_free_os_event_t)
			return -EINVAL;
		return nvpv_add_fd(r, NVPV_OFF_nv_ioctl_free_os_event_t_fd);

	default:
		/* EXPORT_TO_DMABUF_FD, I2C, IDLE_CHANNELS, ACCESS_REGISTRY,
		 * GET_EVENT_DATA, UPDATE_DEVICE_MAPPING_INFO, ... */
		pr_info_ratelimited("RM escape 0x%x refused (not relayed in v1)\n", r->nr);
		return -ENOTTY;
	}
}

static int nvpv_prep_uvm(struct nvpv_req *r, unsigned int cmd)
{
	const struct nvpv_uvm_desc *d = NULL;

	for (size_t i = 0; i < ARRAY_SIZE(nvpv_uvm_table); i++)
		if (nvpv_uvm_table[i].cmd == cmd)
			d = &nvpv_uvm_table[i];
	if (!d) {
		pr_info_ratelimited("unknown UVM command 0x%x\n", cmd);
		return -ENOTTY;
	}
	if (d->deny && !host_policy_test) {
		pr_info_ratelimited("UVM command 0x%x refused (tools/dma-buf)\n", cmd);
		return -EPERM;
	}
	r->len = d->size;
	return 0;
}

static int nvpv_prep_uvm_fds(struct nvpv_req *r)
{
	const struct nvpv_uvm_desc *d = NULL;
	int ret;

	for (size_t i = 0; i < ARRAY_SIZE(nvpv_uvm_table); i++)
		if (nvpv_uvm_table[i].cmd == r->nr)
			d = &nvpv_uvm_table[i];
	for (int k = 0; d && k < 2; k++) {
		if (d->fd_off[k] == NVPV_UVM_FD_NONE)
			continue;
		ret = nvpv_add_fd(r, d->fd_off[k]);
		if (ret)
			return ret;
	}
	return 0;
}

/* Places the request in the heap. Returns -E2BIG if it does not fit. */
static int nvpv_pack(struct nvpv_req *r, struct nvpv_rmsg *m)
{
	u64 off = 0;

	m->arg_off = 0;
	m->arg_len = r->len;
	memcpy(g.heap, r->main, r->len);
	off = ALIGN((u64)r->len, 64);

	m->naux = r->naux;
	for (u32 i = 0; i < r->naux; i++) {
		if (off + r->aux[i].len > g.heap_size)
			return -E2BIG;
		m->aux[i].heap_off = off;
		m->aux[i].len = r->aux[i].len;
		m->aux[i].ptr_off = r->aux[i].ptr_off;
		m->aux[i].parent = r->aux[i].parent;
		m->aux[i].copy_in = r->aux[i].copy_in;
		m->aux[i].copy_out = r->aux[i].copy_out;
		if (r->aux[i].copy_in)
			memcpy(g.heap + off, r->aux[i].buf, r->aux[i].len);
		else
			memset(g.heap + off, 0, r->aux[i].len);
		off = ALIGN(off + r->aux[i].len, 64);
	}
	m->nfd = r->nfd;
	for (u32 i = 0; i < r->nfd; i++)
		m->fd_off[i] = r->fds[i].off;
	return 0;
}

/* Retrieves the results, restores user pointers and fds. */
static void nvpv_unpack(struct nvpv_req *r, const struct nvpv_rmsg *m)
{
	memcpy(r->main, g.heap + m->arg_off, r->len);
	for (u32 i = 0; i < r->naux; i++)
		if (r->aux[i].copy_out)
			memcpy(r->aux[i].buf, g.heap + m->aux[i].heap_off, r->aux[i].len);

	/* The daemon wrote ITS addresses and fds: put back the guest's. */
	for (u32 i = 0; i < r->naux; i++) {
		u8 *pblk = r->aux[i].parent == NVPV_AUX_PARENT_MAIN ?
			   r->main : r->aux[r->aux[i].parent].buf;

		wr64(pblk + r->aux[i].ptr_off, r->aux[i].user_ptr);
	}
	for (u32 i = 0; i < r->nfd; i++)
		wr32(r->main + r->fds[i].off, (u32)r->fds[i].orig);
	if (r->evt_aux)
		wr64(r->aux[r->evt_aux - 1].buf + NVPV_OFF_NV0005_ALLOC_PARAMETERS_data,
		     r->evt_orig);
}

/* CARD_INFO: the PCI address seen by the guest is our virtual device's. */
static void nvpv_fix_card_info(struct nvpv_req *r)
{
	struct pci_dev *p = g.pdev;

	for (u32 o = 0; o + NVPV_SZ_nv_ioctl_card_info_t <= r->len;
	     o += NVPV_SZ_nv_ioctl_card_info_t) {
		u8 *e = r->main + o;

		if (!e[NVPV_OFF_CARD_INFO_valid])
			continue;
		wr32(e + NVPV_OFF_CARD_INFO_domain, pci_domain_nr(p->bus));
		e[NVPV_OFF_CARD_INFO_bus] = p->bus->number;
		e[NVPV_OFF_CARD_INFO_slot] = PCI_SLOT(p->devfn);
		e[NVPV_OFF_CARD_INFO_function] = PCI_FUNC(p->devfn);
	}
}

static long nvpv_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct nvpv_sess *s = f->private_data;
	struct nvpv_rmsg m = { .op = NVPV_ROP_IOCTL, .session = s->id };
	struct nvpv_req r = { .node = s->node, .uptr = (void __user *)arg };
	int ret;

	if (s->node == NVPV_NODE_UVM) {
		/* nvidia-uvm does nothing for it either (uvm.c: return 0). */
		if (cmd == NVPV_UVM_DEINITIALIZE)
			return 0;
		r.nr = cmd;
		ret = nvpv_prep_uvm(&r, cmd);
		if (ret)
			return ret;
	} else {
		if (_IOC_TYPE(cmd) != NVPV_NV_IOCTL_MAGIC)
			return -ENOTTY;
		r.nr = _IOC_NR(cmd);
		r.len = _IOC_SIZE(cmd);
		if (r.nr == NVPV_NV_ESC_IOCTL_XFER_CMD) {
			u8 x[NVPV_SZ_nv_ioctl_xfer_t];

			if (r.len != sizeof(x) || copy_from_user(x, r.uptr, sizeof(x)))
				return -EINVAL;
			r.nr = rd32(x + NVPV_OFF_nv_ioctl_xfer_t_cmd);
			r.len = rd32(x + NVPV_OFF_nv_ioctl_xfer_t_size);
			r.uptr = u64_to_user_ptr(rd64(x + NVPV_OFF_nv_ioctl_xfer_t_ptr));
		}
	}
	if (!r.len || r.len > NVPV_MAX_ARG_LEN)
		return -EINVAL;

	r.main = kvzalloc(r.len, GFP_KERNEL);
	if (!r.main)
		return -ENOMEM;
	if (copy_from_user(r.main, r.uptr, r.len)) {
		ret = -EFAULT;
		goto out;
	}

	ret = s->node == NVPV_NODE_UVM ? nvpv_prep_uvm_fds(&r) : nvpv_prep_rm(&r);
	if (ret)
		goto out;

	m.cmd = r.nr;
	mutex_lock(&g.lock);
	ret = nvpv_pack(&r, &m);
	if (!ret)
		ret = nvpv_call(&m);
	if (!ret)
		nvpv_unpack(&r, &m);
	mutex_unlock(&g.lock);
	if (ret)
		goto out;

	if (s->node != NVPV_NODE_UVM && r.nr == NVPV_NV_ESC_CARD_INFO)
		nvpv_fix_card_info(&r);
	/* OS descriptor accepted by RM: keep its pages pinned until freed. */
	if (r.od && !rd32(r.main + NVPV_OFF_NVOS02FD_status)) {
		r.od->session = s->id;
		mutex_lock(&nvpv_osdesc_lock);
		list_add(&r.od->node, &nvpv_osdescs);
		mutex_unlock(&nvpv_osdesc_lock);
		r.od = NULL;
	}
	if (s->node != NVPV_NODE_UVM && r.nr == NVPV_NV_ESC_RM_FREE &&
	    !rd32(r.main + NVPV_OFF_NVOS00_PARAMETERS_status))
		nvpv_osdesc_freed(rd32(r.main + NVPV_OFF_NVOS00_PARAMETERS_hRoot),
				  rd32(r.main + NVPV_OFF_NVOS00_PARAMETERS_hObjectOld));
	/* No HMM through the relay: GPU must not try to reach the host
	 * daemon's process memory instead of the guest's. */
	if (s->node == NVPV_NODE_UVM && r.nr == NVPV_UVM_PAGEABLE_MEM_ACCESS)
		r.main[NVPV_OFF_UVM_PAGEABLE_MEM_ACCESS_PARAMS_pageableMemAccess] = 0;

	for (u32 i = 0; i < r.naux; i++) {
		if (!r.aux[i].copy_out)
			continue;
		if (copy_to_user(u64_to_user_ptr(r.aux[i].user_ptr), r.aux[i].buf,
				 r.aux[i].len)) {
			ret = -EFAULT;
			goto out;
		}
	}
	if (copy_to_user(r.uptr, r.main, r.len))
		ret = -EFAULT;
out:
	nvpv_req_free(&r);
	return ret;
}

/* ---------------------------------------------------------------- mmap */

static void nvpv_vm_close(struct vm_area_struct *vma)
{
	struct nvpv_map *mp = vma->vm_private_data;
	struct nvpv_rmsg m = {
		.op = NVPV_ROP_MUNMAP, .session = mp->session,
		.window_off = mp->window_off, .len = mp->len,
	};

	mutex_lock(&g.lock);
	nvpv_call(&m);
	mutex_unlock(&g.lock);
	kfree(mp);
}

static int nvpv_vm_may_split(struct vm_area_struct *vma, unsigned long addr)
{
	return -EINVAL;   /* a host mapping is exported as one block */
}

static int nvpv_vm_mremap(struct vm_area_struct *vma)
{
	return -EINVAL;
}

static const struct vm_operations_struct nvpv_vm_ops = {
	.close     = nvpv_vm_close,
	.may_split = nvpv_vm_may_split,
	.mremap    = nvpv_vm_mremap,
};

static bool verify_maps;
module_param(verify_maps, bool, 0644);
MODULE_PARM_DESC(verify_maps, "Diagnostics: check each mmap's first page against the host");

static int nvpv_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct nvpv_sess *s = f->private_data;
	u64 len = vma->vm_end - vma->vm_start;
	struct nvpv_rmsg m = {
		.op = NVPV_ROP_MMAP, .session = s->id, .len = len,
		.offset = (u64)vma->vm_pgoff << PAGE_SHIFT, .guest_va = vma->vm_start,
		.prot = ((vma->vm_flags & VM_READ) ? PROT_READ : 0) |
			((vma->vm_flags & VM_WRITE) ? PROT_WRITE : 0),
	};
	struct nvpv_map *mp;
	pgprot_t prot;
	int ret;

	if (!(vma->vm_flags & VM_SHARED))
		return -EINVAL;
	mp = kzalloc(sizeof(*mp), GFP_KERNEL);
	if (!mp)
		return -ENOMEM;

	mutex_lock(&g.lock);
	ret = nvpv_call(&m);
	mutex_unlock(&g.lock);
	if (ret)
		goto err_free;
	if (m.window_off + len > g.win_size || !PAGE_ALIGNED(m.window_off)) {
		ret = -EIO;
		goto err_unmap;
	}

	/* Diagnostics: does BAR4 show the guest what the worker sees? */
	if (verify_maps && m.cache != NVPV_CACHE_UC && (vma->vm_flags & VM_READ)) {
		void __iomem *p = ioremap_wc(g.win_phys + m.window_off, PAGE_SIZE);
		u64 sum = 0;

		if (p) {
			for (int i = 0; i < 512; i++)
				sum += readq(p + i * 8) * (u64)(i + 1);
			iounmap(p);
			pr_info("verify: session %u BAR4+0x%llx len 0x%llx cache %u: %s (0x%llx/0x%llx)\n",
				s->id, m.window_off, len, m.cache,
				sum == m.guest_va ? "OK" : "MISMATCH", sum, m.guest_va);
		}
	}

	switch (m.cache) {
	case NVPV_CACHE_WC: prot = pgprot_writecombine(vma->vm_page_prot); break;
	case NVPV_CACHE_UC: prot = pgprot_noncached(vma->vm_page_prot); break;
	default:            prot = vma->vm_page_prot; break;
	}

	mp->session = s->id;
	mp->window_off = m.window_off;
	mp->len = len;

	vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY);
	ret = io_remap_pfn_range(vma, vma->vm_start,
				 (g.win_phys + m.window_off) >> PAGE_SHIFT, len, prot);
	if (ret)
		goto err_unmap;
	vma->vm_private_data = mp;
	vma->vm_ops = &nvpv_vm_ops;
	return 0;

err_unmap:
	m.op = NVPV_ROP_MUNMAP;
	mutex_lock(&g.lock);
	nvpv_call(&m);
	mutex_unlock(&g.lock);
err_free:
	kfree(mp);
	return ret;
}

/* ------------------------------------------------------- open / release */

static int nvpv_open(struct inode *inode, struct file *f)
{
	struct nvpv_sess *s;
	int ret;

	if (!g.hello)
		return -ENODEV;
	s = kzalloc(sizeof(*s), GFP_KERNEL);
	if (!s)
		return -ENOMEM;

	init_waitqueue_head(&s->wq);
	if (imajor(inode) == NV_MAJOR)
		s->node = iminor(inode) == NV_CTL_MINOR ? NVPV_NODE_CTL : NVPV_NODE_GPU0;
	else
		s->node = NVPV_NODE_UVM;

	ret = ida_alloc_range(&g.sessions, 1, INT_MAX, GFP_KERNEL);
	if (ret < 0)
		goto err;
	s->id = ret;

	ret = nvpv_simple(NVPV_ROP_OPEN, s->id, s->node);
	if (ret) {
		ida_free(&g.sessions, s->id);
		goto err;
	}
	f->private_data = s;
	return 0;
err:
	kfree(s);
	return ret;
}

static int nvpv_release(struct inode *inode, struct file *f)
{
	struct nvpv_sess *s = f->private_data;

	nvpv_simple(NVPV_ROP_CLOSE, s->id, s->node);
	/* The host worker closed the fd: RM dropped its references. */
	nvpv_osdesc_release_session(s->id);
	ida_free(&g.sessions, s->id);
	kfree(s);
	return 0;
}

/*
 * Without a .poll handler the VFS reports every fd as always readable, and
 * CUDA's event thread then takes that as a pending RM event (error notifier)
 * and resets its channel. RM events are not relayed in this version: report
 * "nothing pending", which is what nvidia.ko answers when its queue is empty.
 */
static __poll_t nvpv_poll(struct file *f, poll_table *pt)
{
	struct nvpv_sess *s = f->private_data;

	poll_wait(f, &s->wq, pt);
	return 0;
}

static const struct file_operations nvpv_fops = {
	.owner          = THIS_MODULE,
	.open           = nvpv_open,
	.release        = nvpv_release,
	.unlocked_ioctl = nvpv_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
	.mmap           = nvpv_mmap,
	.poll           = nvpv_poll,
};

/* ----------------------------------------------------- /proc/driver/nvidia */

static int nvpv_proc_version_show(struct seq_file *sf, void *v)
{
	seq_puts(sf, g.hello->proc_version);
	return 0;
}

static int nvpv_proc_params_show(struct seq_file *sf, void *v)
{
	seq_puts(sf, g.hello->proc_params);
	return 0;
}

/* ------------------------------------------------------- device nodes */

static char *nvpv_devnode(const struct device *dev, umode_t *mode)
{
	if (mode)
		*mode = 0666;   /* same as nvidia-modprobe's defaults */
	return NULL;
}

static const struct class nvpv_class = {
	.name    = "nvpv_guest",
	.devnode = nvpv_devnode,
};

static int nvpv_nodes_create(void)
{
	int ret;

	/* Major 195 as nvidia.ko: userspace looks for /dev/nvidia* there. */
	ret = __register_chrdev(NV_MAJOR, 0, 256, "nvidia", &nvpv_fops);
	if (ret < 0) {
		pr_err("major %d busy (is nvidia.ko loaded in the guest?)\n", NV_MAJOR);
		return ret;
	}
	g.nv_major_ok = true;

	ret = alloc_chrdev_region(&g.uvm_devt, 0, 1, "nvidia-uvm");
	if (ret)
		return ret;
	cdev_init(&g.uvm_cdev, &nvpv_fops);
	g.uvm_cdev.owner = THIS_MODULE;
	ret = cdev_add(&g.uvm_cdev, g.uvm_devt, 1);
	if (ret)
		return ret;

	ret = class_register(&nvpv_class);
	if (ret)
		return ret;
	g.class_ok = true;
	g.dev_ctl = device_create(&nvpv_class, NULL, MKDEV(NV_MAJOR, NV_CTL_MINOR),
				  NULL, "nvidiactl");
	g.dev_gpu0 = device_create(&nvpv_class, NULL, MKDEV(NV_MAJOR, NV_GPU0_MINOR),
				   NULL, "nvidia0");
	g.dev_uvm = device_create(&nvpv_class, NULL, g.uvm_devt, NULL, "nvidia-uvm");
	if (IS_ERR(g.dev_ctl) || IS_ERR(g.dev_gpu0) || IS_ERR(g.dev_uvm))
		return -ENODEV;

	g.proc_dir = proc_mkdir("driver/nvidia", NULL);
	if (g.proc_dir) {
		proc_create_single("version", 0444, g.proc_dir, nvpv_proc_version_show);
		proc_create_single("params", 0444, g.proc_dir, nvpv_proc_params_show);
	}
	return 0;
}

static void nvpv_nodes_destroy(void)
{
	if (g.proc_dir)
		proc_remove(g.proc_dir);
	if (g.class_ok) {
		if (!IS_ERR_OR_NULL(g.dev_uvm))
			device_destroy(&nvpv_class, g.uvm_devt);
		if (!IS_ERR_OR_NULL(g.dev_gpu0))
			device_destroy(&nvpv_class, MKDEV(NV_MAJOR, NV_GPU0_MINOR));
		if (!IS_ERR_OR_NULL(g.dev_ctl))
			device_destroy(&nvpv_class, MKDEV(NV_MAJOR, NV_CTL_MINOR));
		class_unregister(&nvpv_class);
	}
	if (g.uvm_cdev.ops)
		cdev_del(&g.uvm_cdev);
	if (g.uvm_devt)
		unregister_chrdev_region(g.uvm_devt, 1);
	if (g.nv_major_ok)
		__unregister_chrdev(NV_MAJOR, 0, 256, "nvidia");
}

/* --------------------------------------------------------------- PCI */

static int nvpv_hello_fetch(void)
{
	struct nvpv_rmsg m = { .op = NVPV_ROP_HELLO };
	int ret;

	g.hello = kzalloc(sizeof(*g.hello), GFP_KERNEL);
	if (!g.hello)
		return -ENOMEM;

	mutex_lock(&g.lock);
	ret = nvpv_call(&m);
	if (!ret)
		memcpy(g.hello, g.heap, sizeof(*g.hello));
	mutex_unlock(&g.lock);
	if (ret)
		goto err;

	g.hello->nv_version[sizeof(g.hello->nv_version) - 1] = '\0';
	g.hello->proc_version[sizeof(g.hello->proc_version) - 1] = '\0';
	g.hello->proc_params[sizeof(g.hello->proc_params) - 1] = '\0';

	/* Version lock: userspace, ABI table and host driver must match. */
	if (g.hello->relay_version != NVPV_RELAY_VERSION ||
	    strcmp(g.hello->nv_version, NVPV_NV_VERSION)) {
		pr_err("host driver %s, relay built for %s: refused\n",
		       g.hello->nv_version, NVPV_NV_VERSION);
		ret = -EPROTO;
		goto err;
	}
	pr_info("host NVIDIA driver %s, relay active\n", g.hello->nv_version);
	return 0;
err:
	kfree(g.hello);
	g.hello = NULL;
	return ret;
}

static int nvpv_probe(struct pci_dev *pdev, const struct pci_device_id *id)
{
	int ret;

	if (g.pdev)
		return -EBUSY;   /* v1: a single device */
	g.pdev = pdev;
	mutex_init(&g.lock);
	init_waitqueue_head(&g.wq);
	ida_init(&g.sessions);

	ret = pcim_enable_device(pdev);
	if (ret)
		goto err;
	ret = pcim_request_all_regions(pdev, KBUILD_MODNAME);
	if (ret)
		goto err;

	g.regs = pcim_iomap(pdev, NVPV_BAR_REGS, 0);
	if (!g.regs || readl(g.regs + NVPV_REG_MAGIC) != NVPV_MAGIC) {
		ret = -ENODEV;
		goto err;
	}
	g.shm_size = pci_resource_len(pdev, NVPV_BAR_SHM);
	g.shm = devm_memremap(&pdev->dev, pci_resource_start(pdev, NVPV_BAR_SHM),
			      g.shm_size, MEMREMAP_WB);
	if (IS_ERR(g.shm)) {
		ret = PTR_ERR(g.shm);
		goto err;
	}
	g.hdr = (struct nvpv_shm_hdr *)g.shm;
	if (g.hdr->magic != NVPV_MAGIC || g.shm_size <= NVPV_HEAP_OFF) {
		ret = -ENODEV;
		goto err;
	}
	g.cmd_ring = (struct nvpv_msg *)(g.shm + NVPV_CMD_RING_OFF);
	g.rsp_ring = (struct nvpv_msg *)(g.shm + NVPV_RSP_RING_OFF);
	g.heap = g.shm + NVPV_HEAP_OFF;
	g.heap_size = g.shm_size - NVPV_HEAP_OFF;

	g.win_phys = pci_resource_start(pdev, NVPV_BAR_WINDOW);
	g.win_size = pci_resource_len(pdev, NVPV_BAR_WINDOW);
	if (!g.win_size) {
		dev_err(&pdev->dev, "no BAR4 window: host module too old?\n");
		ret = -ENODEV;
		goto err;
	}

	if (!(readl(g.regs + NVPV_REG_HOST_STATUS) & NVPV_HOST_DAEMON_READY)) {
		dev_err(&pdev->dev, "nv_relay_daemon is not attached on the host\n");
		ret = -EAGAIN;
		goto err;
	}

	if (pci_alloc_irq_vectors(pdev, 1, 1, PCI_IRQ_MSI) == 1 &&
	    !devm_request_irq(&pdev->dev, pci_irq_vector(pdev, 0), nvpv_irq, 0,
			      KBUILD_MODNAME, &g))
		g.use_irq = true;
	else
		dev_warn(&pdev->dev, "no MSI: polling mode\n");

	ret = nvpv_hello_fetch();
	if (ret)
		goto err;
	ret = nvpv_nodes_create();
	if (ret)
		goto err_nodes;

	dev_info(&pdev->dev, "BAR2 %llu MiB, BAR4 window %llu MiB, %s\n",
		 g.shm_size >> 20, g.win_size >> 20, g.use_irq ? "MSI" : "polling");
	return 0;

err_nodes:
	nvpv_nodes_destroy();
	kfree(g.hello);
	g.hello = NULL;
err:
	g.pdev = NULL;
	return ret;
}

static void nvpv_remove(struct pci_dev *pdev)
{
	nvpv_nodes_destroy();
	kfree(g.hello);
	g.hello = NULL;
	pci_free_irq_vectors(pdev);
	ida_destroy(&g.sessions);
	g.pdev = NULL;
}

static const struct pci_device_id nvpv_ids[] = {
	{ PCI_DEVICE(NVPV_PCI_VENDOR_ID, NVPV_PCI_DEVICE_ID) },
	{ }
};
MODULE_DEVICE_TABLE(pci, nvpv_ids);

static struct pci_driver nvpv_pci_driver = {
	.name     = KBUILD_MODNAME,
	.id_table = nvpv_ids,
	.probe    = nvpv_probe,
	.remove   = nvpv_remove,
};
module_pci_driver(nvpv_pci_driver);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("NVIDIA kernel-interface relay for paravirtualised GPU (guest)");
