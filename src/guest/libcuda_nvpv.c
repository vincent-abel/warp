// SPDX-License-Identifier: GPL-3.0-only
/*
 * libcuda_nvpv.c - libcuda.so.1 de remplacement pour l'invité.
 *
 * Chaque appel de la Driver API devient un message nvpv_msg écrit dans
 * l'anneau de commandes de la BAR2 du périphérique PCI virtuel, suivi
 * d'une écriture dans BAR0.DOORBELL. La réponse est attendue dans
 * l'anneau de réponses (attente active courte puis sommeil).
 *
 * Transport :
 *   - par défaut : périphérique PCI 1b36:00f0 trouvé dans /sys/bus/pci
 *     (ou NVPV_PCI=0000:00:05.0) ; resource0 et resource2 sont projetés.
 *     Nécessite root (ou un chmod des fichiers resource*).
 *   - test de bouclage sur l'hôte : NVPV_SHM_FILE=/dev/shm/nvpv-test
 *     (fichier créé par nv_virt_daemon --shm-file), pas de sonnette.
 *
 * Les appels sont sérialisés par un mutex ; le tas partagé sert de zone de
 * transit pour chaque appel (cuMemcpy* découpés à la taille du tas).
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "nvpv_cuda.h"
#include "../include/nvpv_proto.h"

#define EXPORT __attribute__((visibility("default")))
#define RPC_TIMEOUT_NS (60ull * 1000000000ull)

struct nvpv_ctx_s  { uint64_t id; };
struct nvpv_mod_s  { uint64_t id; };
struct nvpv_func_s { uint64_t id; uint32_t nparams; uint32_t psize[NVPV_MAX_KPARAMS]; };

static struct {
	pthread_mutex_t lock;
	bool ready;
	volatile uint32_t *bar0;       /* NULL en mode bouclage */
	uint8_t *shm;
	uint64_t shm_size;
	struct nvpv_shm_hdr *hdr;
	struct nvpv_msg *cmd, *rsp;
	uint8_t *heap;
	uint64_t heap_size;
	uint32_t seq;
} g = { .lock = PTHREAD_MUTEX_INITIALIZER };

static __thread CUcontext t_ctx;   /* contexte courant, par thread (sémantique CUDA) */

static void dbg(const char *fmt, const char *arg)
{
	if (getenv("NVPV_DEBUG"))
		fprintf(stderr, "libcuda_nvpv: %s %s\n", fmt, arg ? arg : "");
}

/* ------------------------------------------------------------ transport */

static int read_hex_file(const char *path, unsigned *out)
{
	FILE *f = fopen(path, "r");
	int ok;

	if (!f)
		return -1;
	ok = fscanf(f, "%x", out) == 1;
	fclose(f);
	return ok ? 0 : -1;
}

static int find_pci(char *bdf, size_t len)
{
	const char *env = getenv("NVPV_PCI");
	DIR *d;
	struct dirent *e;

	if (env) {
		snprintf(bdf, len, "%s", env);
		return 0;
	}
	d = opendir("/sys/bus/pci/devices");
	if (!d)
		return -1;
	while ((e = readdir(d))) {
		char p[512];
		unsigned ven, dev;

		if (e->d_name[0] == '.')
			continue;
		snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/vendor", e->d_name);
		if (read_hex_file(p, &ven))
			continue;
		snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/device", e->d_name);
		if (read_hex_file(p, &dev))
			continue;
		if (ven == NVPV_PCI_VENDOR_ID && dev == NVPV_PCI_DEVICE_ID) {
			snprintf(bdf, len, "%s", e->d_name);
			closedir(d);
			return 0;
		}
	}
	closedir(d);
	return -1;
}

static void *map_file(const char *path, size_t size)
{
	int fd = open(path, O_RDWR | O_SYNC | O_CLOEXEC);
	void *p;

	if (fd < 0)
		return NULL;
	p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	return p == MAP_FAILED ? NULL : p;
}

static CUresult transport_open(void)
{
	const char *shm_file = getenv("NVPV_SHM_FILE");

	if (shm_file) {
		struct stat st;

		if (stat(shm_file, &st) < 0)
			return CUDA_ERROR_NO_DEVICE;
		g.shm_size = (uint64_t)st.st_size;
		g.shm = map_file(shm_file, g.shm_size);
		dbg("mode bouclage :", shm_file);
	} else {
		char bdf[256], path[512];
		int fd;

		if (find_pci(bdf, sizeof(bdf)))
			return CUDA_ERROR_NO_DEVICE;
		dbg("périphérique PCI :", bdf);

		/* Active le décodage mémoire si aucun pilote ne l'a fait. */
		snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/enable", bdf);
		fd = open(path, O_WRONLY | O_CLOEXEC);
		if (fd >= 0) {
			(void)!write(fd, "1", 1);
			close(fd);
		}

		snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource0", bdf);
		g.bar0 = map_file(path, NVPV_BAR0_SIZE);
		if (!g.bar0 || g.bar0[NVPV_REG_MAGIC / 4] != NVPV_MAGIC)
			return CUDA_ERROR_NO_DEVICE;
		if (!(g.bar0[NVPV_REG_HOST_STATUS / 4] & NVPV_HOST_DAEMON_READY)) {
			fprintf(stderr, "libcuda_nvpv: aucun nv_virt_daemon attaché côté hôte\n");
			return CUDA_ERROR_NO_DEVICE;
		}
		g.shm_size = g.bar0[NVPV_REG_SHM_SIZE_LO / 4] |
			     (uint64_t)g.bar0[NVPV_REG_SHM_SIZE_HI / 4] << 32;

		snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/resource2", bdf);
		g.shm = map_file(path, g.shm_size);
	}

	if (!g.shm)
		return CUDA_ERROR_NO_DEVICE;
	g.hdr = (struct nvpv_shm_hdr *)g.shm;
	if (g.hdr->magic != NVPV_MAGIC || g.hdr->version != NVPV_VERSION ||
	    g.shm_size <= NVPV_HEAP_OFF)
		return CUDA_ERROR_NO_DEVICE;
	g.cmd = (struct nvpv_msg *)(g.shm + NVPV_CMD_RING_OFF);
	g.rsp = (struct nvpv_msg *)(g.shm + NVPV_RSP_RING_OFF);
	g.heap = g.shm + NVPV_HEAP_OFF;
	g.heap_size = g.shm_size - NVPV_HEAP_OFF;
	return CUDA_SUCCESS;
}

static uint64_t now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Envoie une commande et attend SA réponse. Appelant : g.lock tenu. */
static CUresult rpc_locked(struct nvpv_msg *m)
{
	const uint32_t mask = NVPV_RING_ENTRIES - 1;
	struct nvpv_shm_hdr *h = g.hdr;
	uint32_t head, rtail;
	uint64_t t0;
	unsigned spins = 0;

	if (!g.ready)
		return CUDA_ERROR_NOT_INITIALIZED;

	m->seq = ++g.seq;
	m->ctx = t_ctx ? t_ctx->id : 0;

	/* Place dans l'anneau de commandes ? (toujours vrai en mode synchrone) */
	head = h->cmd_head;
	while (head - __atomic_load_n(&h->cmd_tail, __ATOMIC_ACQUIRE) >= NVPV_RING_ENTRIES)
		sched_yield();

	memcpy(&g.cmd[head & mask], m, sizeof(*m));
	__atomic_store_n(&h->cmd_head, head + 1, __ATOMIC_RELEASE);

	/* Sonnette : écriture MMIO piégée -> vfio -> eventfd du démon. */
	if (g.bar0)
		g.bar0[NVPV_REG_DOORBELL / 4] = 1;

	/* Attente : ~20 µs d'attente active, puis sommeils de 50 µs. */
	t0 = now_ns();
	rtail = h->rsp_tail;
	while (__atomic_load_n(&h->rsp_head, __ATOMIC_ACQUIRE) == rtail) {
		if (++spins < 2000) {
			__builtin_ia32_pause();
			continue;
		}
		if (now_ns() - t0 > RPC_TIMEOUT_NS)
			return CUDA_ERROR_UNKNOWN;
		nanosleep(&(struct timespec){ .tv_nsec = 50000 }, NULL);
	}

	memcpy(m, &g.rsp[rtail & mask], sizeof(*m));
	__atomic_store_n(&h->rsp_tail, rtail + 1, __ATOMIC_RELEASE);
	if (g.bar0)
		g.bar0[NVPV_REG_IRQ_ACK / 4] = NVPV_IRQ_RSP;

	if (m->seq != g.seq)
		return CUDA_ERROR_UNKNOWN;     /* désynchronisation du protocole */
	return (CUresult)m->status;
}

static CUresult rpc(struct nvpv_msg *m)
{
	CUresult r;

	pthread_mutex_lock(&g.lock);
	r = rpc_locked(m);
	pthread_mutex_unlock(&g.lock);
	return r;
}

static struct nvpv_msg msg(uint32_t op)
{
	struct nvpv_msg m;

	memset(&m, 0, sizeof(m));
	m.opcode = op;
	return m;
}

/* ---------------------------------------------------------- Driver API */

EXPORT CUresult cuInit(unsigned int flags)
{
	struct nvpv_msg m = msg(NVPV_OP_INIT);
	CUresult r = CUDA_SUCCESS;

	if (flags)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&g.lock);
	if (!g.ready) {
		r = transport_open();
		g.ready = (r == CUDA_SUCCESS);
	}
	pthread_mutex_unlock(&g.lock);
	if (r != CUDA_SUCCESS)
		return r;
	return rpc(&m);
}

EXPORT CUresult cuDriverGetVersion(int *version)
{
	struct nvpv_msg m = msg(NVPV_OP_DRIVER_VERSION);
	CUresult r;

	if (!version)
		return CUDA_ERROR_INVALID_VALUE;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*version = (int)m.a[0];
	return r;
}

EXPORT CUresult cuGetErrorName(CUresult e, const char **pstr)
{
	static const struct { CUresult e; const char *s; } names[] = {
		{ CUDA_SUCCESS, "CUDA_SUCCESS" },
		{ CUDA_ERROR_INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE" },
		{ CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY" },
		{ CUDA_ERROR_NOT_INITIALIZED, "CUDA_ERROR_NOT_INITIALIZED" },
		{ CUDA_ERROR_NO_DEVICE, "CUDA_ERROR_NO_DEVICE" },
		{ CUDA_ERROR_INVALID_DEVICE, "CUDA_ERROR_INVALID_DEVICE" },
		{ CUDA_ERROR_INVALID_CONTEXT, "CUDA_ERROR_INVALID_CONTEXT" },
		{ CUDA_ERROR_INVALID_HANDLE, "CUDA_ERROR_INVALID_HANDLE" },
		{ CUDA_ERROR_NOT_SUPPORTED, "CUDA_ERROR_NOT_SUPPORTED" },
		{ CUDA_ERROR_UNKNOWN, "CUDA_ERROR_UNKNOWN" },
	};

	if (!pstr)
		return CUDA_ERROR_INVALID_VALUE;
	for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
		if (names[i].e == e) {
			*pstr = names[i].s;
			return CUDA_SUCCESS;
		}
	}
	*pstr = "CUDA_ERROR_(hôte)";   /* code transmis tel quel par l'hôte */
	return CUDA_SUCCESS;
}

EXPORT CUresult cuDeviceGetCount(int *count)
{
	struct nvpv_msg m = msg(NVPV_OP_DEVICE_COUNT);
	CUresult r;

	if (!count)
		return CUDA_ERROR_INVALID_VALUE;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*count = (int)m.a[0];
	return r;
}

EXPORT CUresult cuDeviceGet(CUdevice *dev, int ordinal)
{
	struct nvpv_msg m = msg(NVPV_OP_DEVICE_GET);
	CUresult r;

	if (!dev || ordinal < 0)
		return CUDA_ERROR_INVALID_VALUE;
	m.a[0] = (uint64_t)ordinal;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*dev = (CUdevice)m.a[0];
	return r;
}

EXPORT CUresult cuDeviceGetName(char *name, int len, CUdevice dev)
{
	struct nvpv_msg m = msg(NVPV_OP_DEVICE_NAME);
	CUresult r;

	if (!name || len <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	if (len > 256)
		len = 256;
	pthread_mutex_lock(&g.lock);
	m.a[0] = (uint64_t)dev;
	m.a[1] = 0;              /* début du tas */
	m.a[2] = (uint64_t)len;
	r = rpc_locked(&m);
	if (r == CUDA_SUCCESS) {
		memcpy(name, g.heap, (size_t)len);
		name[len - 1] = '\0';
	}
	pthread_mutex_unlock(&g.lock);
	return r;
}

EXPORT CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev)
{
	struct nvpv_msg m = msg(NVPV_OP_DEVICE_TOTAL_MEM);
	CUresult r;

	if (!bytes)
		return CUDA_ERROR_INVALID_VALUE;
	m.a[0] = (uint64_t)dev;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*bytes = (size_t)m.a[0];
	return r;
}

EXPORT CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
{
	struct nvpv_msg m = msg(NVPV_OP_DEVICE_ATTRIBUTE);
	CUresult r;

	if (!pi)
		return CUDA_ERROR_INVALID_VALUE;
	m.a[0] = (uint64_t)attrib;
	m.a[1] = (uint64_t)dev;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*pi = (int)(int64_t)m.a[0];
	return r;
}

EXPORT CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev)
{
	struct nvpv_msg m = msg(NVPV_OP_CTX_CREATE);
	CUcontext c;
	CUresult r;

	if (!pctx)
		return CUDA_ERROR_INVALID_VALUE;
	c = calloc(1, sizeof(*c));
	if (!c)
		return CUDA_ERROR_OUT_OF_MEMORY;
	m.a[0] = flags;
	m.a[1] = (uint64_t)dev;
	r = rpc(&m);
	if (r != CUDA_SUCCESS) {
		free(c);
		return r;
	}
	c->id = m.a[0];
	t_ctx = c;                 /* comme CUDA : le nouveau contexte devient courant */
	*pctx = c;
	return CUDA_SUCCESS;
}

EXPORT CUresult cuCtxDestroy(CUcontext ctx)
{
	struct nvpv_msg m = msg(NVPV_OP_CTX_DESTROY);
	CUresult r;

	if (!ctx)
		return CUDA_ERROR_INVALID_CONTEXT;
	m.a[0] = ctx->id;
	r = rpc(&m);
	if (t_ctx == ctx)
		t_ctx = NULL;
	free(ctx);
	return r;
}

EXPORT CUresult cuCtxSetCurrent(CUcontext ctx)
{
	t_ctx = ctx;
	return CUDA_SUCCESS;
}

EXPORT CUresult cuCtxGetCurrent(CUcontext *pctx)
{
	if (!pctx)
		return CUDA_ERROR_INVALID_VALUE;
	*pctx = t_ctx;
	return CUDA_SUCCESS;
}

EXPORT CUresult cuCtxSynchronize(void)
{
	struct nvpv_msg m = msg(NVPV_OP_CTX_SYNCHRONIZE);

	return rpc(&m);
}

EXPORT CUresult cuMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
	struct nvpv_msg m = msg(NVPV_OP_MEM_GET_INFO);
	CUresult r;

	if (!free_bytes || !total_bytes)
		return CUDA_ERROR_INVALID_VALUE;
	r = rpc(&m);
	if (r == CUDA_SUCCESS) {
		*free_bytes = (size_t)m.a[0];
		*total_bytes = (size_t)m.a[1];
	}
	return r;
}

/*
 * cuModuleLoadData : PTX (texte terminé par NUL) uniquement en v1.
 * Un cubin/fatbin binaire n'a pas de longueur explicite dans l'API ; il
 * faudrait analyser son en-tête ELF/fatbin pour la connaître.
 */
EXPORT CUresult cuModuleLoadData(CUmodule *module, const void *image)
{
	struct nvpv_msg m = msg(NVPV_OP_MODULE_LOAD_DATA);
	size_t len;
	CUmodule mod;
	CUresult r;

	if (!module || !image)
		return CUDA_ERROR_INVALID_VALUE;
	if (((const unsigned char *)image)[0] == 0x7f)   /* ELF = cubin */
		return CUDA_ERROR_NOT_SUPPORTED;
	len = strlen(image) + 1;
	mod = calloc(1, sizeof(*mod));
	if (!mod)
		return CUDA_ERROR_OUT_OF_MEMORY;

	pthread_mutex_lock(&g.lock);
	if (len > g.heap_size) {
		pthread_mutex_unlock(&g.lock);
		free(mod);
		return CUDA_ERROR_INVALID_VALUE;
	}
	memcpy(g.heap, image, len);
	m.a[0] = 0;
	m.a[1] = len;
	r = rpc_locked(&m);
	pthread_mutex_unlock(&g.lock);

	if (r != CUDA_SUCCESS) {
		free(mod);
		return r;
	}
	mod->id = m.a[0];
	*module = mod;
	return CUDA_SUCCESS;
}

EXPORT CUresult cuModuleUnload(CUmodule module)
{
	struct nvpv_msg m = msg(NVPV_OP_MODULE_UNLOAD);
	CUresult r;

	if (!module)
		return CUDA_ERROR_INVALID_HANDLE;
	m.a[0] = module->id;
	r = rpc(&m);
	free(module);
	return r;
}

EXPORT CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
	struct nvpv_msg m = msg(NVPV_OP_MODULE_GET_FUNCTION);
	size_t len;
	CUfunction f;
	CUresult r;

	if (!hfunc || !hmod || !name)
		return CUDA_ERROR_INVALID_VALUE;
	len = strlen(name);
	if (!len || len >= 256)
		return CUDA_ERROR_INVALID_VALUE;
	f = calloc(1, sizeof(*f));
	if (!f)
		return CUDA_ERROR_OUT_OF_MEMORY;

	pthread_mutex_lock(&g.lock);
	memcpy(g.heap, name, len);
	m.a[0] = hmod->id;
	m.a[1] = 0;
	m.a[2] = len;
	r = rpc_locked(&m);
	pthread_mutex_unlock(&g.lock);

	if (r != CUDA_SUCCESS || m.a[1] > NVPV_MAX_KPARAMS) {
		free(f);
		return r != CUDA_SUCCESS ? r : CUDA_ERROR_UNKNOWN;
	}
	f->id = m.a[0];
	f->nparams = (uint32_t)m.a[1];
	for (uint32_t i = 0; i < f->nparams; i++)
		f->psize[i] = (uint32_t)m.a[2 + i];
	*hfunc = f;
	return CUDA_SUCCESS;
}

EXPORT CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize)
{
	struct nvpv_msg m = msg(NVPV_OP_MEM_ALLOC);
	CUresult r;

	if (!dptr || !bytesize)
		return CUDA_ERROR_INVALID_VALUE;
	m.a[0] = bytesize;
	r = rpc(&m);
	if (r == CUDA_SUCCESS)
		*dptr = (CUdeviceptr)m.a[0];
	return r;
}

EXPORT CUresult cuMemFree(CUdeviceptr dptr)
{
	struct nvpv_msg m = msg(NVPV_OP_MEM_FREE);

	m.a[0] = dptr;
	return rpc(&m);
}

/* Les copies passent par le tas partagé, par morceaux de sa taille.
 * Côté hôte, le tas est épinglé : le GPU y lit/écrit en DMA direct. */
EXPORT CUresult cuMemcpyHtoD(CUdeviceptr dst, const void *src, size_t bytes)
{
	CUresult r = CUDA_SUCCESS;
	size_t done = 0;

	if (!src && bytes)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&g.lock);
	while (r == CUDA_SUCCESS && done < bytes) {
		struct nvpv_msg m = msg(NVPV_OP_MEMCPY_HTOD);
		size_t n = bytes - done < g.heap_size ? bytes - done : g.heap_size;

		memcpy(g.heap, (const uint8_t *)src + done, n);
		m.a[0] = dst + done;
		m.a[1] = 0;
		m.a[2] = n;
		r = rpc_locked(&m);
		done += n;
	}
	pthread_mutex_unlock(&g.lock);
	return r;
}

EXPORT CUresult cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t bytes)
{
	CUresult r = CUDA_SUCCESS;
	size_t done = 0;

	if (!dst && bytes)
		return CUDA_ERROR_INVALID_VALUE;
	pthread_mutex_lock(&g.lock);
	while (r == CUDA_SUCCESS && done < bytes) {
		struct nvpv_msg m = msg(NVPV_OP_MEMCPY_DTOH);
		size_t n = bytes - done < g.heap_size ? bytes - done : g.heap_size;

		m.a[0] = 0;
		m.a[1] = src + done;
		m.a[2] = n;
		r = rpc_locked(&m);
		if (r == CUDA_SUCCESS)
			memcpy((uint8_t *)dst + done, g.heap, n);
		done += n;
	}
	pthread_mutex_unlock(&g.lock);
	return r;
}

EXPORT CUresult cuLaunchKernel(CUfunction f,
			       unsigned int gx, unsigned int gy, unsigned int gz,
			       unsigned int bx, unsigned int by, unsigned int bz,
			       unsigned int shmem, CUstream stream,
			       void **params, void **extra)
{
	struct nvpv_msg m = msg(NVPV_OP_LAUNCH_KERNEL);
	size_t off = 0;
	CUresult r;

	if (!f)
		return CUDA_ERROR_INVALID_HANDLE;
	if (stream || extra)
		return CUDA_ERROR_NOT_SUPPORTED;     /* v1 : flux NULL, pas de "extra" */
	if (f->nparams && !params)
		return CUDA_ERROR_INVALID_VALUE;

	pthread_mutex_lock(&g.lock);
	/* Paramètres empaquetés bout à bout selon les tailles fournies par l'hôte. */
	for (uint32_t i = 0; i < f->nparams; i++) {
		if (off + f->psize[i] > g.heap_size) {
			pthread_mutex_unlock(&g.lock);
			return CUDA_ERROR_INVALID_VALUE;
		}
		memcpy(g.heap + off, params[i], f->psize[i]);
		off += f->psize[i];
	}
	m.a[0] = f->id;
	m.a[1] = gx; m.a[2] = gy; m.a[3] = gz;
	m.a[4] = bx; m.a[5] = by; m.a[6] = bz;
	m.a[7] = shmem;
	m.a[8] = 0;
	m.a[9] = off;
	m.a[10] = f->nparams;
	r = rpc_locked(&m);
	pthread_mutex_unlock(&g.lock);
	return r;
}

/* Alias versionnés : symboles qu'émettent les en-têtes CUDA réels. */
EXPORT CUresult cuDeviceTotalMem_v2(size_t *, CUdevice) __attribute__((alias("cuDeviceTotalMem")));
EXPORT CUresult cuCtxCreate_v2(CUcontext *, unsigned int, CUdevice) __attribute__((alias("cuCtxCreate")));
EXPORT CUresult cuCtxDestroy_v2(CUcontext) __attribute__((alias("cuCtxDestroy")));
EXPORT CUresult cuMemGetInfo_v2(size_t *, size_t *) __attribute__((alias("cuMemGetInfo")));
EXPORT CUresult cuMemAlloc_v2(CUdeviceptr *, size_t) __attribute__((alias("cuMemAlloc")));
EXPORT CUresult cuMemFree_v2(CUdeviceptr) __attribute__((alias("cuMemFree")));
EXPORT CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t) __attribute__((alias("cuMemcpyHtoD")));
EXPORT CUresult cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t) __attribute__((alias("cuMemcpyDtoH")));
