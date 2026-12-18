// SPDX-License-Identifier: GPL-2.0-only
/*
 * nv_paravirt_mdev.c - Périphérique PCI virtuel de paravirtualisation GPU.
 *
 * Ce module NE touche PAS au GPU. Il expose à QEMU, via vfio-mdev
 * (vfio_register_emulated_iommu_dev), un périphérique PCI entièrement
 * émulé dont la BAR2 est de la mémoire hôte partagée. Le démon hôte
 * nv_virt_daemon s'attache à la même mémoire via /dev/nvpv et exécute
 * les commandes sur le GPU avec le pilote NVIDIA normal, comme
 * n'importe quel processus CUDA/Vulkan : le bureau hôte n'est pas
 * perturbé et le firmware GSP n'est jamais concerné.
 *
 *  QEMU (vfio-pci sysfsdev=...)        nv_virt_daemon
 *     |  config / BAR0 (piégés)            |  /dev/nvpv : ioctl + mmap
 *     |  BAR2 (mmap -> memslot KVM)        |
 *     v                                    v
 *  +---------------- nvpv_state (par instance mdev) ----------------+
 *  |  regs BAR0  | shm (vmalloc_user) | msi_trigger | doorbell_ctx  |
 *  +----------------------------------------------------------------+
 *
 * Signalisation :
 *   invité écrit BAR0.DOORBELL -> vfio write -> eventfd_signal(doorbell)
 *   démon  ioctl RAISE_IRQ     -> eventfd_signal(msi_trigger) -> irqfd KVM
 *
 * Modèle inspiré de samples/vfio-mdev/{mtty,mbochs}.c du noyau.
 */
#define pr_fmt(fmt) KBUILD_MODNAME ": " fmt

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/device.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/mm.h>
#include <linux/uaccess.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <linux/list.h>
#include <linux/uuid.h>
#include <linux/eventfd.h>
#include <linux/file.h>
#include <linux/miscdevice.h>
#include <linux/pci.h>
#include <linux/pci_regs.h>
#include <linux/vfio.h>
#include <linux/mdev.h>
#include <linux/xarray.h>
#include <linux/bitmap.h>
#include <linux/mmap_lock.h>
#include <asm/memtype.h>

#include "../include/nvpv_proto.h"
#include "../include/nvpv_uapi.h"

#define NVPV_DRV_NAME   "nv_paravirt_mdev"
#define NVPV_CLASS_NAME "nv_paravirt"

/* Décodage des offsets de région VFIO, comme vfio-pci et les samples. */
#define NVPV_OFFSET_SHIFT        40
#define NVPV_OFFSET_TO_INDEX(off) ((off) >> NVPV_OFFSET_SHIFT)
#define NVPV_INDEX_TO_OFFSET(idx) ((u64)(idx) << NVPV_OFFSET_SHIFT)
#define NVPV_OFFSET_MASK          ((1ULL << NVPV_OFFSET_SHIFT) - 1)

#define NVPV_CONFIG_SIZE  PCI_CFG_SPACE_SIZE  /* 256 octets */
#define NVPV_MSI_CAP_OFF  0x40

static unsigned int shm_mb = 64;
module_param(shm_mb, uint, 0444);
MODULE_PARM_DESC(shm_mb, "Taille de BAR2 (mémoire partagée) en MiB, puissance de 2, 4..1024 (défaut 64)");

static unsigned int window_mb = 8192;
module_param(window_mb, uint, 0444);
MODULE_PARM_DESC(window_mb, "Size of BAR4 (v2 relay mmap window) in MiB, power of 2, 0 = none (default 8192)");

static unsigned int max_instances = 4;
module_param(max_instances, uint, 0444);
MODULE_PARM_DESC(max_instances, "Nombre maximal d'instances mdev (défaut 4)");

/* ------------------------------------------------------------------ état */

struct nvpv_state {
	struct vfio_device vdev;        /* doit rester en tête pour vfio_alloc_device */
	struct mdev_device *mdev;
	struct list_head node;          /* nvpv_list */

	struct mutex ops_lock;          /* config, regs, irq setup */
	u8 config[NVPV_CONFIG_SIZE];
	u32 bar_mask[PCI_STD_NUM_BARS]; /* masques de dimensionnement BAR */

	void *shm;                      /* vmalloc_user, zéroé */
	u64 shm_size;

	u32 irq_status;
	bool vfio_open;

	/* BAR4 window (v2 relay): exported host pages, index = page in BAR4. */
	struct mutex win_lock;
	u64 win_size;
	unsigned long *win_bitmap;      /* pages in use */
	struct xarray win;              /* page index -> struct nvpv_wpage */
	struct page *scratch;           /* mapped where nothing is exported */

	spinlock_t sig_lock;            /* protège les deux eventfd ci-dessous */
	struct eventfd_ctx *msi_trigger;   /* fourni par QEMU (VFIO_DEVICE_SET_IRQS) */
	struct eventfd_ctx *doorbell_ctx;  /* fourni par le démon */
	bool daemon_attached;
};

static LIST_HEAD(nvpv_list);
static DEFINE_MUTEX(nvpv_list_lock);

static const struct vfio_device_ops nvpv_vfio_ops;

static struct nvpv_state *vdev_to_state(struct vfio_device *vdev)
{
	return container_of(vdev, struct nvpv_state, vdev);
}

/* --------------------------------------------------------- mémoire partagée */

static void nvpv_shm_init_header(struct nvpv_state *st, bool bump_generation)
{
	struct nvpv_shm_hdr *h = st->shm;
	u32 gen = READ_ONCE(h->generation);

	h->magic = NVPV_MAGIC;
	h->version = NVPV_VERSION;
	h->ring_entries = NVPV_RING_ENTRIES;
	h->msg_size = NVPV_MSG_SIZE;
	h->cmd_ring_off = NVPV_CMD_RING_OFF;
	h->rsp_ring_off = NVPV_RSP_RING_OFF;
	h->heap_off = NVPV_HEAP_OFF;
	h->heap_size = st->shm_size - NVPV_HEAP_OFF;
	WRITE_ONCE(h->cmd_head, 0);
	WRITE_ONCE(h->cmd_tail, 0);
	WRITE_ONCE(h->rsp_head, 0);
	WRITE_ONCE(h->rsp_tail, 0);
	/* La génération est publiée en dernier : le démon la lit en premier. */
	smp_wmb();
	WRITE_ONCE(h->generation, bump_generation ? gen + 1 : gen);
}

/*
 * Gestionnaire de faute partagé par les deux mmap (QEMU via vfio, démon
 * via /dev/nvpv). On insère les pages vmalloc réelles : ce sont des pages
 * normales avec struct page, donc KVM (GUP) peut les placer dans un
 * memslot et cuMemHostRegister() peut les épingler côté démon.
 *
 * vm_private_data pointe sur l'état ; vm_pgoff - pgoff de base de la
 * région donne la page dans shm. La base est rangée dans les bits hauts
 * via nvpv_vma_base_pgoff().
 */
static unsigned long nvpv_vma_base_pgoff(struct vm_area_struct *vma)
{
	/* Pour vfio, les bits hauts encodent l'index de région ; pour /dev/nvpv
	 * l'offset est directement dans shm. On ne garde que la partie basse. */
	return vma->vm_pgoff & (NVPV_OFFSET_MASK >> PAGE_SHIFT);
}

static vm_fault_t nvpv_vm_fault(struct vm_fault *vmf)
{
	struct vm_area_struct *vma = vmf->vma;
	struct nvpv_state *st = vma->vm_private_data;
	unsigned long idx = nvpv_vma_base_pgoff(vma) +
			    ((vmf->address - vma->vm_start) >> PAGE_SHIFT);
	struct page *page;

	if (idx >= (st->shm_size >> PAGE_SHIFT))
		return VM_FAULT_SIGBUS;

	page = vmalloc_to_page(st->shm + (idx << PAGE_SHIFT));
	if (!page)
		return VM_FAULT_SIGBUS;

	get_page(page);
	vmf->page = page;
	return 0;
}

static const struct vm_operations_struct nvpv_vm_ops = {
	.fault = nvpv_vm_fault,
};

static int nvpv_mmap_shm(struct nvpv_state *st, struct vm_area_struct *vma)
{
	unsigned long base = nvpv_vma_base_pgoff(vma);
	unsigned long npages = vma_pages(vma);

	if (!(vma->vm_flags & VM_SHARED))
		return -EINVAL;
	if (base + npages > (st->shm_size >> PAGE_SHIFT))
		return -EINVAL;

	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
	vma->vm_ops = &nvpv_vm_ops;
	vma->vm_private_data = st;
	return 0;
}

/* --------------------------------------------- fenêtre BAR4 (relais v2) */

struct nvpv_wpage {
	unsigned long pfn;
	unsigned long cache_bits;   /* _PAGE_CACHE_MASK bits of the daemon mapping */
	struct page *pinned;        /* RAM page pinned by us, or NULL (MMIO pfn) */
};

static unsigned long nvpv_cache_bits(pgprot_t prot)
{
	return pgprot_val(prot) & _PAGE_CACHE_MASK;
}

static u32 nvpv_cache_class(unsigned long bits)
{
	if (bits == cachemode2protval(_PAGE_CACHE_MODE_WB))
		return 0;   /* NVPV_CACHE_WB */
	if (bits == cachemode2protval(_PAGE_CACHE_MODE_WC))
		return 1;   /* NVPV_CACHE_WC */
	return 2;           /* NVPV_CACHE_UC */
}

/* Removes the window pages [first, first+n) from QEMU's mappings (and so
 * from the KVM page tables, via the mmu notifiers), then releases them. */
static void nvpv_win_release(struct nvpv_state *st, unsigned long first, unsigned long n)
{
	lockdep_assert_held(&st->win_lock);

	if (st->vdev.inode)
		unmap_mapping_range(st->vdev.inode->i_mapping,
				    NVPV_INDEX_TO_OFFSET(VFIO_PCI_BAR4_REGION_INDEX) +
				    ((u64)first << PAGE_SHIFT),
				    (u64)n << PAGE_SHIFT, 1);
	for (unsigned long i = first; i < first + n; i++) {
		struct nvpv_wpage *w = xa_erase(&st->win, i);

		if (!w)
			continue;
		if (w->pinned)
			unpin_user_page(w->pinned);
		kfree(w);
	}
	bitmap_clear(st->win_bitmap, first, n);
}

static void nvpv_win_release_all(struct nvpv_state *st)
{
	unsigned long npages = st->win_size >> PAGE_SHIFT;

	if (!st->win_size)
		return;
	mutex_lock(&st->win_lock);
	nvpv_win_release(st, 0, npages);
	mutex_unlock(&st->win_lock);
}

/* Resolves one page of the caller's address space. mmap lock held. */
static int nvpv_resolve_page(unsigned long addr, struct nvpv_wpage *w)
{
	struct vm_area_struct *vma = vma_lookup(current->mm, addr);

	if (!vma)
		return -EFAULT;

	if (vma->vm_flags & (VM_IO | VM_PFNMAP)) {
		/* BAR1, registers, USERD: raw pfn of the real GPU. */
		struct follow_pfnmap_args args = { .vma = vma, .address = addr };
		int ret = follow_pfnmap_start(&args);

		if (ret)
			return ret;
		w->pfn = args.pfn;
		w->cache_bits = nvpv_cache_bits(args.pgprot);
		follow_pfnmap_end(&args);
		w->pinned = NULL;
		return 0;
	}

	/* RM sysmem (vm_insert_page) or UVM: real RAM page, pinned. */
	if (pin_user_pages(addr, 1,
			   FOLL_LONGTERM | ((vma->vm_flags & VM_WRITE) ? FOLL_WRITE : 0),
			   &w->pinned) != 1)
		return -EFAULT;
	w->pfn = page_to_pfn(w->pinned);
	w->cache_bits = nvpv_cache_bits(vma->vm_page_prot);
	return 0;
}

static int nvpv_win_export(struct nvpv_state *st, struct nvpv_export *e)
{
	unsigned long npages = e->len >> PAGE_SHIFT, first, i;
	unsigned long cache_bits = 0;
	int ret = 0;

	if (!st->win_size)
		return -ENODEV;
	if (!e->len || e->va > ULONG_MAX - e->len || !PAGE_ALIGNED(e->va) ||
	    !PAGE_ALIGNED(e->len) || e->len > st->win_size)
		return -EINVAL;

	mutex_lock(&st->win_lock);
	first = bitmap_find_next_zero_area(st->win_bitmap, st->win_size >> PAGE_SHIFT,
					   0, npages, 0);
	if (first >= (st->win_size >> PAGE_SHIFT)) {
		mutex_unlock(&st->win_lock);
		return -ENOSPC;
	}
	bitmap_set(st->win_bitmap, first, npages);

	mmap_read_lock(current->mm);
	for (i = 0; i < npages; i++) {
		struct nvpv_wpage *w = kzalloc(sizeof(*w), GFP_KERNEL);

		if (!w) {
			ret = -ENOMEM;
			break;
		}
		ret = nvpv_resolve_page(e->va + (i << PAGE_SHIFT), w);
		if (!ret && i && w->cache_bits != cache_bits)
			ret = -EINVAL;   /* one cache type per export */
		if (ret) {
			if (w->pinned)
				unpin_user_page(w->pinned);
			kfree(w);
			break;
		}
		cache_bits = w->cache_bits;
		ret = xa_err(xa_store(&st->win, first + i, w, GFP_KERNEL));
		if (ret) {
			if (w->pinned)
				unpin_user_page(w->pinned);
			kfree(w);
			break;
		}
	}
	mmap_read_unlock(current->mm);

	if (ret) {
		nvpv_win_release(st, first, npages);
	} else {
		e->window_off = (u64)first << PAGE_SHIFT;
		e->cache = nvpv_cache_class(cache_bits);
	}
	mutex_unlock(&st->win_lock);
	return ret;
}

static int nvpv_win_unexport(struct nvpv_state *st, const struct nvpv_unexport *u)
{
	if (!st->win_size || !PAGE_ALIGNED(u->window_off) || !PAGE_ALIGNED(u->len) ||
	    u->window_off > st->win_size || u->len > st->win_size - u->window_off)
		return -EINVAL;
	mutex_lock(&st->win_lock);
	nvpv_win_release(st, u->window_off >> PAGE_SHIFT, u->len >> PAGE_SHIFT);
	mutex_unlock(&st->win_lock);
	return 0;
}

/* QEMU (then KVM) touches BAR4: we insert the exported pfn with the same
 * cache type as the daemon's mapping, or a private scratch page. */
static vm_fault_t nvpv_win_fault(struct vm_fault *vmf)
{
	struct vm_area_struct *vma = vmf->vma;
	struct nvpv_state *st = vma->vm_private_data;
	unsigned long idx = nvpv_vma_base_pgoff(vma) +
			    ((vmf->address - vma->vm_start) >> PAGE_SHIFT);
	struct nvpv_wpage *w;
	unsigned long pfn, bits;
	pgprot_t prot;
	vm_fault_t ret;

	if (idx >= (st->win_size >> PAGE_SHIFT))
		return VM_FAULT_SIGBUS;

	mutex_lock(&st->win_lock);
	w = xa_load(&st->win, idx);
	if (w) {
		pfn = w->pfn;
		bits = w->cache_bits;
	} else {
		pfn = page_to_pfn(st->scratch);
		bits = cachemode2protval(_PAGE_CACHE_MODE_WB);
	}
	prot = __pgprot((pgprot_val(vma->vm_page_prot) & ~_PAGE_CACHE_MASK) | bits);
	/* Inserted under the lock: an UNEXPORT running concurrently either
	 * zaps after us, or we see the entry already removed. */
	ret = vmf_insert_pfn_prot(vma, vmf->address, pfn, prot);
	mutex_unlock(&st->win_lock);
	return ret;
}

static const struct vm_operations_struct nvpv_win_vm_ops = {
	.fault = nvpv_win_fault,
};

/* ------------------------------------------------------ espace de config */

static void put_le16(u8 *p, u16 v) { p[0] = v & 0xff; p[1] = v >> 8; }
static void put_le32(u8 *p, u32 v) { put_le16(p, v & 0xffff); put_le16(p + 2, v >> 16); }
static u32  get_le32(const u8 *p)  { return p[0] | p[1] << 8 | p[2] << 16 | (u32)p[3] << 24; }

static void nvpv_config_init(struct nvpv_state *st)
{
	u8 *c = st->config;

	memset(c, 0, sizeof(st->config));
	memset(st->bar_mask, 0, sizeof(st->bar_mask));

	put_le16(c + PCI_VENDOR_ID, NVPV_PCI_VENDOR_ID);
	put_le16(c + PCI_DEVICE_ID, NVPV_PCI_DEVICE_ID);
	put_le16(c + PCI_COMMAND, 0);
	put_le16(c + PCI_STATUS, PCI_STATUS_CAP_LIST);
	c[PCI_REVISION_ID] = NVPV_VERSION;
	c[PCI_CLASS_PROG] = NVPV_PCI_CLASS & 0xff;
	put_le16(c + PCI_CLASS_DEVICE, NVPV_PCI_CLASS >> 8);
	c[PCI_HEADER_TYPE] = PCI_HEADER_TYPE_NORMAL;
	put_le16(c + PCI_SUBSYSTEM_VENDOR_ID, NVPV_PCI_VENDOR_ID);
	put_le16(c + PCI_SUBSYSTEM_ID, NVPV_PCI_DEVICE_ID);

	/* BAR0 : 32 bits, MMIO non préfetchable, 4 KiB. */
	put_le32(c + PCI_BASE_ADDRESS_0, PCI_BASE_ADDRESS_SPACE_MEMORY |
					 PCI_BASE_ADDRESS_MEM_TYPE_32);
	st->bar_mask[0] = ~(NVPV_BAR0_SIZE - 1);

	/* BAR2/3 : 64 bits, préfetchable, shm_size. */
	put_le32(c + PCI_BASE_ADDRESS_2, PCI_BASE_ADDRESS_SPACE_MEMORY |
					 PCI_BASE_ADDRESS_MEM_TYPE_64 |
					 PCI_BASE_ADDRESS_MEM_PREFETCH);
	put_le32(c + PCI_BASE_ADDRESS_3, 0);
	st->bar_mask[2] = ~((u32)st->shm_size - 1);
	st->bar_mask[3] = ~(u32)((st->shm_size - 1) >> 32);

	/* BAR4/5 : 64 bits, préfetchable, fenêtre mmap du relais v2. */
	if (st->win_size) {
		put_le32(c + PCI_BASE_ADDRESS_4, PCI_BASE_ADDRESS_SPACE_MEMORY |
						 PCI_BASE_ADDRESS_MEM_TYPE_64 |
						 PCI_BASE_ADDRESS_MEM_PREFETCH);
		put_le32(c + PCI_BASE_ADDRESS_5, 0);
		st->bar_mask[4] = ~((u32)st->win_size - 1);
		st->bar_mask[5] = ~(u32)((st->win_size - 1) >> 32);
	}

	/* Pas d'INTx : seul MSI (1 vecteur) est proposé. */
	c[PCI_INTERRUPT_PIN] = 0;

	/* Capacité MSI 64 bits, un vecteur, sans masquage. */
	c[PCI_CAPABILITY_LIST] = NVPV_MSI_CAP_OFF;
	c[NVPV_MSI_CAP_OFF + PCI_CAP_LIST_ID] = PCI_CAP_ID_MSI;
	c[NVPV_MSI_CAP_OFF + PCI_CAP_LIST_NEXT] = 0;
	put_le16(c + NVPV_MSI_CAP_OFF + PCI_MSI_FLAGS, PCI_MSI_FLAGS_64BIT);
}

/* Écriture dans l'espace de config ; QEMU virtualise lui-même BAR et MSI,
 * mais on reste correct pour tout client vfio. */
static void nvpv_config_write(struct nvpv_state *st, u32 off, const u8 *buf, size_t n)
{
	u8 *c = st->config;

	if (off >= PCI_BASE_ADDRESS_0 && off + n <= PCI_BASE_ADDRESS_5 + 4 && n == 4 &&
	    !(off & 3)) {
		unsigned int bar = (off - PCI_BASE_ADDRESS_0) / 4;
		u32 val = get_le32(buf);
		u32 flags = get_le32(c + off) & ((bar == 3 || bar == 5) ? 0 : 0xf);

		if (!st->bar_mask[bar]) {
			put_le32(c + off, 0);   /* BAR non implémentée */
			return;
		}
		/* Une écriture de 0xffffffff renvoie le masque (sizing). */
		put_le32(c + off, (val & st->bar_mask[bar]) | flags);
		return;
	}

	if (off >= PCI_COMMAND && off + n <= PCI_COMMAND + 2) {
		u16 cmd;

		memcpy(c + off, buf, n);
		cmd = c[PCI_COMMAND] | c[PCI_COMMAND + 1] << 8;
		cmd &= PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER | PCI_COMMAND_INTX_DISABLE;
		put_le16(c + PCI_COMMAND, cmd);
		return;
	}

	/* Registres MSI (après l'en-tête de capacité de 2 octets). */
	if (off >= NVPV_MSI_CAP_OFF + PCI_MSI_FLAGS &&
	    off + n <= NVPV_MSI_CAP_OFF + PCI_MSI_DATA_64 + 2) {
		u16 flags;

		memcpy(c + off, buf, n);
		flags = c[NVPV_MSI_CAP_OFF + PCI_MSI_FLAGS] |
			c[NVPV_MSI_CAP_OFF + PCI_MSI_FLAGS + 1] << 8;
		/* Seuls Enable et Multiple Message Enable=0 sont modifiables. */
		flags = (flags & PCI_MSI_FLAGS_ENABLE) | PCI_MSI_FLAGS_64BIT;
		put_le16(c + NVPV_MSI_CAP_OFF + PCI_MSI_FLAGS, flags);
		return;
	}
	/* Tout le reste est en lecture seule : ignoré. */
}

/* ------------------------------------------------------------------ BAR0 */

static void nvpv_signal_guest(struct nvpv_state *st, u32 bits)
{
	unsigned long flags;

	spin_lock_irqsave(&st->sig_lock, flags);
	st->irq_status |= bits;
	if (st->msi_trigger)
		eventfd_signal(st->msi_trigger);
	spin_unlock_irqrestore(&st->sig_lock, flags);
}

static u32 nvpv_bar0_read32(struct nvpv_state *st, u32 off)
{
	switch (off) {
	case NVPV_REG_MAGIC:       return NVPV_MAGIC;
	case NVPV_REG_VERSION:     return NVPV_VERSION;
	case NVPV_REG_SHM_SIZE_LO: return lower_32_bits(st->shm_size);
	case NVPV_REG_SHM_SIZE_HI: return upper_32_bits(st->shm_size);
	case NVPV_REG_IRQ_STATUS:  return READ_ONCE(st->irq_status);
	case NVPV_REG_HOST_STATUS:
		return READ_ONCE(st->daemon_attached) ? NVPV_HOST_DAEMON_READY : 0;
	default:                   return 0;
	}
}

static void nvpv_bar0_write32(struct nvpv_state *st, u32 off, u32 val)
{
	unsigned long flags;

	switch (off) {
	case NVPV_REG_DOORBELL:
		spin_lock_irqsave(&st->sig_lock, flags);
		if (st->doorbell_ctx)
			eventfd_signal(st->doorbell_ctx);
		spin_unlock_irqrestore(&st->sig_lock, flags);
		break;
	case NVPV_REG_IRQ_ACK:
		spin_lock_irqsave(&st->sig_lock, flags);
		st->irq_status &= ~val;
		spin_unlock_irqrestore(&st->sig_lock, flags);
		break;
	default:
		break;
	}
}

/* --------------------------------------------------- vfio read / write */

static ssize_t nvpv_rw(struct nvpv_state *st, char __user *ubuf, size_t count,
		       loff_t *ppos, bool is_write)
{
	unsigned int index = NVPV_OFFSET_TO_INDEX(*ppos);
	u64 off = *ppos & NVPV_OFFSET_MASK;
	u8 kbuf[8];
	size_t n;

	switch (index) {
	case VFIO_PCI_CONFIG_REGION_INDEX:
		if (off >= NVPV_CONFIG_SIZE)
			return -EINVAL;
		n = min_t(size_t, count, sizeof(kbuf));
		n = min_t(size_t, n, NVPV_CONFIG_SIZE - off);
		mutex_lock(&st->ops_lock);
		if (is_write) {
			if (copy_from_user(kbuf, ubuf, n)) {
				mutex_unlock(&st->ops_lock);
				return -EFAULT;
			}
			nvpv_config_write(st, off, kbuf, n);
		} else {
			memcpy(kbuf, st->config + off, n);
			if (copy_to_user(ubuf, kbuf, n)) {
				mutex_unlock(&st->ops_lock);
				return -EFAULT;
			}
		}
		mutex_unlock(&st->ops_lock);
		break;

	case VFIO_PCI_BAR0_REGION_INDEX:
		if (off >= NVPV_BAR0_SIZE)
			return -EINVAL;
		/* Registres 32 bits alignés ; un accès 64 bits est découpé. */
		n = min_t(size_t, count, 4 - (off & 3));
		n = min_t(size_t, n, NVPV_BAR0_SIZE - off);
		if (is_write) {
			u32 val = 0;

			if (copy_from_user(kbuf, ubuf, n))
				return -EFAULT;
			memcpy((u8 *)&val + (off & 3), kbuf, n);
			nvpv_bar0_write32(st, off & ~3ULL, le32_to_cpu(val));
		} else {
			__le32 val = cpu_to_le32(nvpv_bar0_read32(st, off & ~3ULL));

			if (copy_to_user(ubuf, (u8 *)&val + (off & 3), n))
				return -EFAULT;
		}
		break;

	case VFIO_PCI_BAR2_REGION_INDEX:
		/* Chemin lent (mmap désactivé ou accès hors memslot). */
		if (off >= st->shm_size)
			return -EINVAL;
		n = min_t(u64, count, st->shm_size - off);
		if (is_write) {
			if (copy_from_user(st->shm + off, ubuf, n))
				return -EFAULT;
		} else {
			if (copy_to_user(ubuf, st->shm + off, n))
				return -EFAULT;
		}
		break;

	case VFIO_PCI_BAR4_REGION_INDEX:
		/* Window accessible through mmap only; slow path reads zeroes. */
		if (off >= st->win_size)
			return -EINVAL;
		n = min_t(u64, count, st->win_size - off);
		if (!is_write && clear_user(ubuf, n))
			return -EFAULT;
		break;

	default:
		return -EINVAL;
	}

	*ppos += n;
	return n;
}

static ssize_t nvpv_read(struct vfio_device *vdev, char __user *buf,
			 size_t count, loff_t *ppos)
{
	struct nvpv_state *st = vdev_to_state(vdev);
	ssize_t done = 0;

	while (count) {
		loff_t pos = *ppos + done;
		ssize_t r = nvpv_rw(st, buf + done, count, &pos, false);

		if (r <= 0)
			return done ? done : r;
		done += r;
		count -= r;
	}
	return done;
}

static ssize_t nvpv_write(struct vfio_device *vdev, const char __user *buf,
			  size_t count, loff_t *ppos)
{
	struct nvpv_state *st = vdev_to_state(vdev);
	ssize_t done = 0;

	while (count) {
		loff_t pos = *ppos + done;
		ssize_t r = nvpv_rw(st, (char __user *)buf + done, count, &pos, true);

		if (r <= 0)
			return done ? done : r;
		done += r;
		count -= r;
	}
	return done;
}

static int nvpv_vfio_mmap(struct vfio_device *vdev, struct vm_area_struct *vma)
{
	struct nvpv_state *st = vdev_to_state(vdev);
	u64 index = (u64)vma->vm_pgoff >> (NVPV_OFFSET_SHIFT - PAGE_SHIFT);

	if (index == VFIO_PCI_BAR4_REGION_INDEX && st->win_size) {
		u64 base = (u64)nvpv_vma_base_pgoff(vma) << PAGE_SHIFT;

		if (!(vma->vm_flags & VM_SHARED) ||
		    base + (vma->vm_end - vma->vm_start) > st->win_size)
			return -EINVAL;
		vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
		vma->vm_ops = &nvpv_win_vm_ops;
		vma->vm_private_data = st;
		return 0;
	}
	if (index != VFIO_PCI_BAR2_REGION_INDEX)
		return -EINVAL;
	return nvpv_mmap_shm(st, vma);
}

/* ------------------------------------------------------- infos régions */

static int nvpv_fill_region_info(struct nvpv_state *st, struct vfio_region_info *info)
{
	info->offset = NVPV_INDEX_TO_OFFSET(info->index);
	switch (info->index) {
	case VFIO_PCI_CONFIG_REGION_INDEX:
		info->size = NVPV_CONFIG_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		break;
	case VFIO_PCI_BAR0_REGION_INDEX:
		info->size = NVPV_BAR0_SIZE;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
		break;
	case VFIO_PCI_BAR2_REGION_INDEX:
		info->size = st->shm_size;
		info->flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE |
			      VFIO_REGION_INFO_FLAG_MMAP;
		break;
	case VFIO_PCI_BAR4_REGION_INDEX:
		info->size = st->win_size;
		info->flags = st->win_size ? (VFIO_REGION_INFO_FLAG_READ |
					      VFIO_REGION_INFO_FLAG_WRITE |
					      VFIO_REGION_INFO_FLAG_MMAP) : 0;
		break;
	default:
		if (info->index >= VFIO_PCI_NUM_REGIONS)
			return -EINVAL;
		info->size = 0;
		info->flags = 0;
		break;
	}
	return 0;
}

#ifdef NVPV_HAVE_REGION_INFO_CAPS
static int nvpv_get_region_info_caps(struct vfio_device *vdev,
				     struct vfio_region_info *info,
				     struct vfio_info_cap *caps)
{
	return nvpv_fill_region_info(vdev_to_state(vdev), info);
}
#endif

/* ------------------------------------------------------------ IRQ (MSI) */

static int nvpv_set_msi_trigger(struct nvpv_state *st, int fd)
{
	struct eventfd_ctx *newctx = NULL, *old;
	unsigned long flags;

	if (fd >= 0) {
		newctx = eventfd_ctx_fdget(fd);
		if (IS_ERR(newctx))
			return PTR_ERR(newctx);
	}
	spin_lock_irqsave(&st->sig_lock, flags);
	old = st->msi_trigger;
	st->msi_trigger = newctx;
	spin_unlock_irqrestore(&st->sig_lock, flags);
	if (old)
		eventfd_ctx_put(old);
	return 0;
}

static int nvpv_set_irqs(struct nvpv_state *st, unsigned long arg)
{
	unsigned long minsz = offsetofend(struct vfio_irq_set, count);
	struct vfio_irq_set hdr;
	size_t data_size = 0;
	int nirqs, ret;

	if (copy_from_user(&hdr, (void __user *)arg, minsz))
		return -EFAULT;

	nirqs = hdr.index == VFIO_PCI_MSI_IRQ_INDEX ? 1 : 0;
	ret = vfio_set_irqs_validate_and_prepare(&hdr, nirqs, VFIO_PCI_NUM_IRQS,
						 &data_size);
	if (ret)
		return ret;
	if (hdr.index != VFIO_PCI_MSI_IRQ_INDEX ||
	    !(hdr.flags & VFIO_IRQ_SET_ACTION_TRIGGER))
		return -EINVAL;

	mutex_lock(&st->ops_lock);
	switch (hdr.flags & VFIO_IRQ_SET_DATA_TYPE_MASK) {
	case VFIO_IRQ_SET_DATA_NONE:
		if (hdr.count == 0)
			ret = nvpv_set_msi_trigger(st, -1);   /* désactivation */
		else
			nvpv_signal_guest(st, 0);             /* déclenchement de test */
		break;
	case VFIO_IRQ_SET_DATA_EVENTFD: {
		s32 fd;

		if (copy_from_user(&fd, (void __user *)(arg + minsz), sizeof(fd)))
			ret = -EFAULT;
		else
			ret = nvpv_set_msi_trigger(st, fd);
		break;
	}
	default:
		ret = -EINVAL;
		break;
	}
	mutex_unlock(&st->ops_lock);
	return ret;
}

/* ------------------------------------------------------------------ ioctl */

static void nvpv_reset(struct nvpv_state *st)
{
	unsigned long flags;

	mutex_lock(&st->ops_lock);
	nvpv_config_init(st);
	spin_lock_irqsave(&st->sig_lock, flags);
	st->irq_status = 0;
	spin_unlock_irqrestore(&st->sig_lock, flags);
	nvpv_shm_init_header(st, true);
	mutex_unlock(&st->ops_lock);
}

static long nvpv_ioctl(struct vfio_device *vdev, unsigned int cmd, unsigned long arg)
{
	struct nvpv_state *st = vdev_to_state(vdev);
	unsigned long minsz;

	switch (cmd) {
	case VFIO_DEVICE_GET_INFO: {
		struct vfio_device_info info;

		minsz = offsetofend(struct vfio_device_info, num_irqs);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz)
			return -EINVAL;
		info.flags = VFIO_DEVICE_FLAGS_PCI | VFIO_DEVICE_FLAGS_RESET;
		info.num_regions = VFIO_PCI_NUM_REGIONS;
		info.num_irqs = VFIO_PCI_NUM_IRQS;
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}

	case VFIO_DEVICE_GET_REGION_INFO: {
		/* Chemin des noyaux sans .get_region_info_caps (avant 6.19). */
		struct vfio_region_info info;
		int ret;

		minsz = offsetofend(struct vfio_region_info, offset);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz)
			return -EINVAL;
		ret = nvpv_fill_region_info(st, &info);
		if (ret)
			return ret;
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}

	case VFIO_DEVICE_GET_IRQ_INFO: {
		struct vfio_irq_info info;

		minsz = offsetofend(struct vfio_irq_info, count);
		if (copy_from_user(&info, (void __user *)arg, minsz))
			return -EFAULT;
		if (info.argsz < minsz || info.index >= VFIO_PCI_NUM_IRQS)
			return -EINVAL;
		if (info.index == VFIO_PCI_MSI_IRQ_INDEX) {
			info.flags = VFIO_IRQ_INFO_EVENTFD | VFIO_IRQ_INFO_NORESIZE;
			info.count = 1;
		} else {
			info.flags = 0;
			info.count = 0;
		}
		return copy_to_user((void __user *)arg, &info, minsz) ? -EFAULT : 0;
	}

	case VFIO_DEVICE_SET_IRQS:
		return nvpv_set_irqs(st, arg);

	case VFIO_DEVICE_RESET:
		nvpv_reset(st);
		return 0;
	}
	return -ENOTTY;
}

/* -------------------------------------------- cycle de vie vfio_device */

static int nvpv_init_dev(struct vfio_device *vdev)
{
	struct nvpv_state *st = vdev_to_state(vdev);

	st->mdev = to_mdev_device(vdev->dev);
	mutex_init(&st->ops_lock);
	spin_lock_init(&st->sig_lock);
	INIT_LIST_HEAD(&st->node);

	st->shm_size = (u64)shm_mb << 20;
	st->shm = vmalloc_user(st->shm_size);   /* zéroé, aligné page */
	if (!st->shm)
		return -ENOMEM;

	mutex_init(&st->win_lock);
	xa_init(&st->win);
	st->win_size = (u64)window_mb << 20;
	if (st->win_size) {
		st->win_bitmap = bitmap_zalloc(st->win_size >> PAGE_SHIFT, GFP_KERNEL);
		st->scratch = alloc_page(GFP_KERNEL | __GFP_ZERO);
		if (!st->win_bitmap || !st->scratch) {
			bitmap_free(st->win_bitmap);
			if (st->scratch)
				__free_page(st->scratch);
			vfree(st->shm);
			return -ENOMEM;
		}
	}

	nvpv_config_init(st);
	nvpv_shm_init_header(st, false);
	return 0;
}

static void nvpv_release_dev(struct vfio_device *vdev)
{
	struct nvpv_state *st = vdev_to_state(vdev);

	/* Appelé au dernier vfio_put_device : plus aucun mmap ni fd. */
	if (st->doorbell_ctx)
		eventfd_ctx_put(st->doorbell_ctx);
	if (st->msi_trigger)
		eventfd_ctx_put(st->msi_trigger);
	nvpv_win_release_all(st);
	xa_destroy(&st->win);
	bitmap_free(st->win_bitmap);
	if (st->scratch)
		__free_page(st->scratch);
	vfree(st->shm);
}

static int nvpv_open_device(struct vfio_device *vdev)
{
	struct nvpv_state *st = vdev_to_state(vdev);

	nvpv_reset(st);
	WRITE_ONCE(st->vfio_open, true);
	return 0;
}

static void nvpv_close_device(struct vfio_device *vdev)
{
	struct nvpv_state *st = vdev_to_state(vdev);

	nvpv_set_msi_trigger(st, -1);
	WRITE_ONCE(st->vfio_open, false);
}

static const struct vfio_device_ops nvpv_vfio_ops = {
	.name           = "nvpv-mdev",
	.init           = nvpv_init_dev,
	.release        = nvpv_release_dev,
	.open_device    = nvpv_open_device,
	.close_device   = nvpv_close_device,
	.read           = nvpv_read,
	.write          = nvpv_write,
	.ioctl          = nvpv_ioctl,
#ifdef NVPV_HAVE_REGION_INFO_CAPS
	.get_region_info_caps = nvpv_get_region_info_caps,
#endif
	.mmap           = nvpv_vfio_mmap,
	/* Aucun DMA vers la RAM invitée : l'iommu émulée suffit. */
	.bind_iommufd   = vfio_iommufd_emulated_bind,
	.unbind_iommufd = vfio_iommufd_emulated_unbind,
	.attach_ioas    = vfio_iommufd_emulated_attach_ioas,
	.detach_ioas    = vfio_iommufd_emulated_detach_ioas,
};

/* --------------------------------------------------------- pilote mdev */

static int nvpv_probe(struct mdev_device *mdev)
{
	struct nvpv_state *st;
	int ret;

	st = vfio_alloc_device(nvpv_state, vdev, &mdev->dev, &nvpv_vfio_ops);
	if (IS_ERR(st))
		return PTR_ERR(st);

	ret = vfio_register_emulated_iommu_dev(&st->vdev);
	if (ret) {
		vfio_put_device(&st->vdev);
		return ret;
	}
	dev_set_drvdata(&mdev->dev, st);

	mutex_lock(&nvpv_list_lock);
	list_add_tail(&st->node, &nvpv_list);
	mutex_unlock(&nvpv_list_lock);

	dev_info(&mdev->dev, "instance créée, BAR2 = %llu MiB\n", st->shm_size >> 20);
	return 0;
}

static void nvpv_remove(struct mdev_device *mdev)
{
	struct nvpv_state *st = dev_get_drvdata(&mdev->dev);

	mutex_lock(&nvpv_list_lock);
	list_del_init(&st->node);
	mutex_unlock(&nvpv_list_lock);

	vfio_unregister_group_dev(&st->vdev);
	/* Si le démon est encore attaché, il garde une référence : la mémoire
	 * ne sera libérée qu'à la fermeture de son fd. */
	vfio_put_device(&st->vdev);
}

static ssize_t nvpv_show_description(struct mdev_type *mtype, char *buf)
{
	return sysfs_emit(buf, "GPU paravirtualisé NVPV, BAR2 partagée %u MiB\n", shm_mb);
}

static struct mdev_type nvpv_type = {
	.sysfs_name  = "1",          /* type complet : <parent>-1 */
	.pretty_name = "nvpv-shm",
};
static struct mdev_type *nvpv_types[] = { &nvpv_type };

static struct mdev_driver nvpv_mdev_driver = {
	.device_api       = VFIO_DEVICE_API_PCI_STRING,
	.driver = {
		.name     = NVPV_DRV_NAME,
		.owner    = THIS_MODULE,
		.mod_name = KBUILD_MODNAME,
	},
	.probe            = nvpv_probe,
	.remove           = nvpv_remove,
	.show_description = nvpv_show_description,
};

/* ------------------------------------- /dev/nvpv : interface du démon */

struct nvpv_ctl {
	struct mutex lock;
	struct nvpv_state *st;   /* référence tenue via get_device() */
};

static int nvpv_ctl_open(struct inode *inode, struct file *f)
{
	struct nvpv_ctl *ctl = kzalloc(sizeof(*ctl), GFP_KERNEL);

	if (!ctl)
		return -ENOMEM;
	mutex_init(&ctl->lock);
	f->private_data = ctl;
	return 0;
}

static void nvpv_ctl_detach(struct nvpv_state *st)
{
	struct eventfd_ctx *old;
	unsigned long flags;

	spin_lock_irqsave(&st->sig_lock, flags);
	old = st->doorbell_ctx;
	st->doorbell_ctx = NULL;
	WRITE_ONCE(st->daemon_attached, false);
	spin_unlock_irqrestore(&st->sig_lock, flags);
	if (old)
		eventfd_ctx_put(old);
}

static int nvpv_ctl_release(struct inode *inode, struct file *f)
{
	struct nvpv_ctl *ctl = f->private_data;

	if (ctl->st) {
		nvpv_ctl_detach(ctl->st);
		nvpv_win_release_all(ctl->st);
		vfio_put_device(&ctl->st->vdev);
	}
	kfree(ctl);
	return 0;
}

static int nvpv_ctl_attach(struct nvpv_ctl *ctl, void __user *uarg)
{
	struct nvpv_attach req;
	struct nvpv_state *st, *found = NULL;
	guid_t guid;

	if (copy_from_user(&req, uarg, sizeof(req)))
		return -EFAULT;
	req.uuid[sizeof(req.uuid) - 1] = '\0';
	if (guid_parse(req.uuid, &guid))
		return -EINVAL;
	if (ctl->st)
		return -EBUSY;

	mutex_lock(&nvpv_list_lock);
	list_for_each_entry(st, &nvpv_list, node) {
		if (guid_equal(&st->mdev->uuid, &guid)) {
			found = st;
			break;
		}
	}
	if (found) {
		if (READ_ONCE(found->daemon_attached)) {
			found = ERR_PTR(-EBUSY);       /* un seul démon par instance */
		} else {
			get_device(&found->vdev.device);
			WRITE_ONCE(found->daemon_attached, true);
		}
	}
	mutex_unlock(&nvpv_list_lock);

	if (!found)
		return -ENODEV;
	if (IS_ERR(found))
		return PTR_ERR(found);
	ctl->st = found;
	return 0;
}

static long nvpv_ctl_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct nvpv_ctl *ctl = f->private_data;
	void __user *uarg = (void __user *)arg;
	struct nvpv_state *st;
	long ret = 0;

	mutex_lock(&ctl->lock);
	if (cmd == NVPV_IOC_ATTACH) {
		ret = nvpv_ctl_attach(ctl, uarg);
		goto out;
	}
	st = ctl->st;
	if (!st) {
		ret = -ENODEV;
		goto out;
	}

	switch (cmd) {
	case NVPV_IOC_GET_INFO: {
		struct nvpv_info info = {
			.shm_size  = st->shm_size,
			.version   = NVPV_VERSION,
			.vfio_open = READ_ONCE(st->vfio_open),
		};
		if (copy_to_user(uarg, &info, sizeof(info)))
			ret = -EFAULT;
		break;
	}
	case NVPV_IOC_SET_DOORBELL: {
		struct eventfd_ctx *newctx = NULL, *old;
		unsigned long flags;
		s32 fd;

		if (copy_from_user(&fd, uarg, sizeof(fd))) {
			ret = -EFAULT;
			break;
		}
		if (fd >= 0) {
			newctx = eventfd_ctx_fdget(fd);
			if (IS_ERR(newctx)) {
				ret = PTR_ERR(newctx);
				break;
			}
		}
		spin_lock_irqsave(&st->sig_lock, flags);
		old = st->doorbell_ctx;
		st->doorbell_ctx = newctx;
		spin_unlock_irqrestore(&st->sig_lock, flags);
		if (old)
			eventfd_ctx_put(old);
		break;
	}
	case NVPV_IOC_RAISE_IRQ: {
		u32 bits;

		if (copy_from_user(&bits, uarg, sizeof(bits)))
			ret = -EFAULT;
		else
			nvpv_signal_guest(st, bits);
		break;
	}
	case NVPV_IOC_EXPORT: {
		struct nvpv_export e;

		if (copy_from_user(&e, uarg, sizeof(e))) {
			ret = -EFAULT;
			break;
		}
		ret = nvpv_win_export(st, &e);
		if (!ret && copy_to_user(uarg, &e, sizeof(e))) {
			struct nvpv_unexport u = {
				.window_off = e.window_off,
				.len = e.len,
			};
			nvpv_win_unexport(st, &u);
			ret = -EFAULT;
		}
		break;
	}
	case NVPV_IOC_UNEXPORT: {
		struct nvpv_unexport u;

		if (copy_from_user(&u, uarg, sizeof(u)))
			ret = -EFAULT;
		else
			ret = nvpv_win_unexport(st, &u);
		break;
	}
	case NVPV_IOC_UNEXPORT_ALL:
		nvpv_win_release_all(st);
		break;
	default:
		ret = -ENOTTY;
	}
out:
	mutex_unlock(&ctl->lock);
	return ret;
}

static int nvpv_ctl_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct nvpv_ctl *ctl = f->private_data;
	struct nvpv_state *st;
	int ret;

	mutex_lock(&ctl->lock);
	st = ctl->st;
	ret = st ? nvpv_mmap_shm(st, vma) : -ENODEV;
	mutex_unlock(&ctl->lock);
	return ret;
}

static const struct file_operations nvpv_ctl_fops = {
	.owner          = THIS_MODULE,
	.open           = nvpv_ctl_open,
	.release        = nvpv_ctl_release,
	.unlocked_ioctl = nvpv_ctl_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
	.mmap           = nvpv_ctl_mmap,
};

static struct miscdevice nvpv_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = NVPV_CTL_NAME,
	.fops  = &nvpv_ctl_fops,
	.mode  = 0600,
};

/* ------------------------------------------- périphérique parent mdev */

static const struct class nvpv_class = {
	.name = NVPV_CLASS_NAME,
};

static struct device nvpv_parent_dev;
static struct mdev_parent nvpv_parent;

static void nvpv_parent_release(struct device *dev)
{
	/* Statique : rien à libérer. */
}

static int __init nvpv_init(void)
{
	int ret;

	if (window_mb && (window_mb < 64 || !is_power_of_2(window_mb))) {
		pr_err("window_mb=%u invalid (0, or power of 2 >= 64)\n", window_mb);
		return -EINVAL;
	}
	if (shm_mb < 4 || shm_mb > 1024 || !is_power_of_2(shm_mb)) {
		pr_err("shm_mb=%u invalide (puissance de 2 entre 4 et 1024)\n", shm_mb);
		return -EINVAL;
	}
	nvpv_mdev_driver.max_instances = max_instances;

	ret = mdev_register_driver(&nvpv_mdev_driver);
	if (ret)
		return ret;

	ret = class_register(&nvpv_class);
	if (ret)
		goto err_driver;

	device_initialize(&nvpv_parent_dev);
	nvpv_parent_dev.class = &nvpv_class;
	nvpv_parent_dev.release = nvpv_parent_release;
	ret = dev_set_name(&nvpv_parent_dev, "%s", NVPV_DRV_NAME);
	if (ret)
		goto err_put_dev;
	ret = device_add(&nvpv_parent_dev);
	if (ret)
		goto err_put_dev;

	ret = mdev_register_parent(&nvpv_parent, &nvpv_parent_dev, &nvpv_mdev_driver,
				   nvpv_types, ARRAY_SIZE(nvpv_types));
	if (ret)
		goto err_del_dev;

	ret = misc_register(&nvpv_misc);
	if (ret)
		goto err_parent;

	/* Le nom du type est "<nom du parent>-1", choisi par le cœur mdev. */
	pr_info("chargé : types dans /sys/class/%s/%s/mdev_supported_types/, contrôle /dev/%s\n",
		NVPV_CLASS_NAME, NVPV_DRV_NAME, NVPV_CTL_NAME);
	return 0;

err_parent:
	mdev_unregister_parent(&nvpv_parent);
err_del_dev:
	device_del(&nvpv_parent_dev);
err_put_dev:
	put_device(&nvpv_parent_dev);
	class_unregister(&nvpv_class);
err_driver:
	mdev_unregister_driver(&nvpv_mdev_driver);
	return ret;
}

static void __exit nvpv_exit(void)
{
	misc_deregister(&nvpv_misc);
	mdev_unregister_parent(&nvpv_parent);
	device_unregister(&nvpv_parent_dev);
	class_unregister(&nvpv_class);
	mdev_unregister_driver(&nvpv_mdev_driver);
}

module_init(nvpv_init);
module_exit(nvpv_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Périphérique PCI virtuel vfio-mdev pour paravirtualisation GPU (API remoting)");
MODULE_AUTHOR("nvpv");
