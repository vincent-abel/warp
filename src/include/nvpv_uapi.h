/* SPDX-License-Identifier: (GPL-2.0 WITH Linux-syscall-note) OR MIT */
/*
 * nvpv_uapi.h - ioctl du périphérique de contrôle hôte /dev/nvpv,
 * utilisé uniquement par nv_virt_daemon (jamais par QEMU ni l'invité).
 *
 * Séquence du démon :
 *   fd = open("/dev/nvpv")
 *   ioctl(fd, NVPV_IOC_ATTACH, {uuid de l'instance mdev})
 *   ioctl(fd, NVPV_IOC_GET_INFO, &info)
 *   shm = mmap(NULL, info.shm_size, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0)
 *   ioctl(fd, NVPV_IOC_SET_DOORBELL, &efd)   // eventfd signalé à chaque doorbell
 *   boucle : poll(efd) -> traite l'anneau -> ioctl(fd, NVPV_IOC_RAISE_IRQ, &bits)
 */
#ifndef NVPV_UAPI_H
#define NVPV_UAPI_H

#ifdef __KERNEL__
#include <linux/ioctl.h>
#include <linux/types.h>
#else
#include <sys/ioctl.h>
#include <linux/types.h>
#endif

#define NVPV_CTL_NAME "nvpv"

struct nvpv_attach {
	char uuid[40];  /* "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx", terminé par NUL */
};

struct nvpv_info {
	__u64 shm_size;
	__u32 version;
	__u32 vfio_open;  /* 1 si QEMU a ouvert le périphérique vfio */
};

#define NVPV_IOC_MAGIC        'N'
#define NVPV_IOC_ATTACH       _IOW(NVPV_IOC_MAGIC, 1, struct nvpv_attach)
#define NVPV_IOC_GET_INFO     _IOR(NVPV_IOC_MAGIC, 2, struct nvpv_info)
#define NVPV_IOC_SET_DOORBELL _IOW(NVPV_IOC_MAGIC, 3, __s32)
#define NVPV_IOC_RAISE_IRQ    _IOW(NVPV_IOC_MAGIC, 4, __u32)

/*
 * v2 relay: re-export into the BAR4 window of the pages that the CALLING
 * process (a daemon worker) has mapped at [va, va+len). The caller's mapping
 * must stay in place until NVPV_IOC_UNEXPORT.
 */
struct nvpv_export {
	__u64 va;          /* IN : page-aligned address in the calling process */
	__u64 len;         /* IN : page-aligned length                         */
	__u64 window_off;  /* OUT: offset in BAR4                              */
	__u32 cache;       /* OUT: 0 WB, 1 WC, 2 UC (enum nvpv_cache)          */
	__u32 _pad;
};

struct nvpv_unexport {
	__u64 window_off;
	__u64 len;
};

#define NVPV_IOC_EXPORT       _IOWR(NVPV_IOC_MAGIC, 5, struct nvpv_export)
#define NVPV_IOC_UNEXPORT     _IOW(NVPV_IOC_MAGIC, 6, struct nvpv_unexport)
#define NVPV_IOC_UNEXPORT_ALL _IO(NVPV_IOC_MAGIC, 7)

#endif /* NVPV_UAPI_H */
