// SPDX-License-Identifier: GPL-3.0-only
/*
 * nv_virt_daemon.c - Démon hôte : exécute sur le GPU hôte les commandes
 * CUDA sérialisées par l'invité dans la mémoire partagée de nvpv.
 *
 * Un démon par VM (par instance mdev). Il tourne comme un processus CUDA
 * ordinaire : le pilote NVIDIA hôte l'isole du compositeur Wayland/X11
 * (espace d'adressage GPU propre, ordonnancement par time-slicing).
 *
 * Règle de sécurité : tout ce qui vient de la mémoire partagée est hostile.
 *  - chaque message est copié localement AVANT validation (pas de double
 *    lecture : l'invité peut réécrire l'anneau pendant le traitement) ;
 *  - aucun pointeur hôte n'est jamais exposé : contextes, modules et
 *    fonctions sont des indices dans une table locale typée ;
 *  - les adresses device des memcpy sont vérifiées contre la table des
 *    allocations de CE contexte ;
 *  - un quota mémoire protège la VRAM du bureau hôte.
 *
 * Compilation : voir Makefile (gcc -I/usr/local/cuda/include ... -lcuda).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cuda.h>

#include "../include/nvpv_proto.h"
#include "../include/nvpv_uapi.h"

#define MAX_HANDLES     4096
#define MAX_ALLOCS      65536
#define MAX_PARAM_BYTES 4096
#define MAX_MODULE_SIZE (256u << 20)

/* ------------------------------------------------------------ journal */

static int g_verbose;

static void logmsg(int lvl, const char *fmt, ...)
{
	va_list ap;

	if (lvl > g_verbose)
		return;
	va_start(ap, fmt);
	fprintf(stderr, "nv_virt_daemon: ");
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static const char *cuerr(CUresult r)
{
	const char *s = NULL;

	cuGetErrorName(r, &s);
	return s ? s : "CUDA_ERROR_?";
}

/* ---------------------------------------------------- tables d'objets */

enum htype { H_FREE = 0, H_CTX, H_MODULE, H_FUNC };

struct handle {
	enum htype type;
	uint32_t owner;            /* indice du contexte propriétaire (0 si ctx) */
	uint32_t parent;           /* H_FUNC : indice du module d'origine */
	union {
		CUcontext ctx;
		CUmodule mod;
		CUfunction fn;
	} u;
	uint32_t nparams;          /* pour H_FUNC */
	uint32_t psize[NVPV_MAX_KPARAMS];
};

struct alloc {
	CUdeviceptr ptr;           /* 0 = libre */
	size_t size;
	uint32_t owner;            /* indice du contexte */
};

static struct handle g_h[MAX_HANDLES];   /* indice 0 réservé : poignée nulle */
static struct alloc *g_allocs;
static size_t g_used_bytes, g_quota_bytes;

static CUdevice g_dev;
static int g_dev_ordinal;

static uint64_t h_new(enum htype t, uint32_t owner)
{
	for (uint32_t i = 1; i < MAX_HANDLES; i++) {
		if (g_h[i].type == H_FREE) {
			memset(&g_h[i], 0, sizeof(g_h[i]));
			g_h[i].type = t;
			g_h[i].owner = owner;
			return i;
		}
	}
	return 0;
}

static struct handle *h_get(uint64_t id, enum htype t)
{
	if (id == 0 || id >= MAX_HANDLES || g_h[id].type != t)
		return NULL;
	return &g_h[id];
}

/* Libère toutes les entrées locales appartenant à un contexte détruit. */
static void forget_ctx(uint32_t ctx_id)
{
	for (uint32_t i = 1; i < MAX_HANDLES; i++)
		if (g_h[i].type != H_FREE && g_h[i].type != H_CTX && g_h[i].owner == ctx_id)
			g_h[i].type = H_FREE;
	for (size_t i = 0; i < MAX_ALLOCS; i++)
		if (g_allocs[i].ptr && g_allocs[i].owner == ctx_id) {
			g_used_bytes -= g_allocs[i].size;
			g_allocs[i].ptr = 0;
		}
	g_h[ctx_id].type = H_FREE;
}

static void destroy_all(void)
{
	for (uint32_t i = 1; i < MAX_HANDLES; i++) {
		if (g_h[i].type == H_CTX) {
			cuCtxDestroy(g_h[i].u.ctx);
			forget_ctx(i);
		}
	}
	memset(g_h, 0, sizeof(g_h));
	g_used_bytes = 0;
}

/* [dptr, dptr+size) doit tenir dans UNE allocation du contexte owner. */
static bool dptr_ok(uint32_t owner, uint64_t dptr, uint64_t size)
{
	for (size_t i = 0; i < MAX_ALLOCS; i++) {
		const struct alloc *a = &g_allocs[i];

		if (!a->ptr || a->owner != owner)
			continue;
		if (dptr >= a->ptr && dptr - a->ptr <= a->size &&
		    size <= a->size - (dptr - a->ptr))
			return true;
	}
	return false;
}

/* ------------------------------------------------- mémoire partagée */

struct shm {
	uint8_t *base;
	uint64_t size;
	struct nvpv_shm_hdr *hdr;
	struct nvpv_msg *cmd, *rsp;
	uint8_t *heap;
	uint64_t heap_size;
};

static bool heap_ok(const struct shm *s, uint64_t off, uint64_t len)
{
	return off <= s->heap_size && len <= s->heap_size - off;
}

static uint32_t load_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void store_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

/* -------------------------------------------------- exécution CUDA */

static CUresult bind_ctx(uint64_t ctx_id, uint32_t *owner)
{
	struct handle *h = h_get(ctx_id, H_CTX);

	if (!h)
		return CUDA_ERROR_INVALID_CONTEXT;
	*owner = (uint32_t)ctx_id;
	return cuCtxSetCurrent(h->u.ctx);
}

static CUresult op_module_get_function(const struct shm *s, uint32_t owner,
				       const struct nvpv_msg *c, struct nvpv_msg *r)
{
	struct handle *m = h_get(c->a[0], H_MODULE), *f;
	char name[256];
	CUfunction fn;
	CUresult res;
	uint64_t id;

	if (!m || m->owner != owner)
		return CUDA_ERROR_INVALID_HANDLE;
	if (!c->a[2] || c->a[2] >= sizeof(name) || !heap_ok(s, c->a[1], c->a[2]))
		return CUDA_ERROR_INVALID_VALUE;
	memcpy(name, s->heap + c->a[1], c->a[2]);
	name[c->a[2]] = '\0';

	res = cuModuleGetFunction(&fn, m->u.mod, name);
	if (res != CUDA_SUCCESS)
		return res;

	id = h_new(H_FUNC, owner);
	if (!id)
		return CUDA_ERROR_OUT_OF_MEMORY;
	f = &g_h[id];
	f->u.fn = fn;
	f->parent = (uint32_t)c->a[0];

	/* Signature réelle du noyau : l'invité ne connaît pas les tailles des
	 * paramètres pointés par kernelParams[], on les lui renvoie. */
	for (f->nparams = 0; f->nparams < NVPV_MAX_KPARAMS; f->nparams++) {
		size_t poff, psz;

		if (cuFuncGetParamInfo(fn, f->nparams, &poff, &psz) != CUDA_SUCCESS)
			break;
		f->psize[f->nparams] = (uint32_t)psz;
		r->a[2 + f->nparams] = psz;
	}
	r->a[0] = id;
	r->a[1] = f->nparams;
	logmsg(1, "fonction '%s' : %u paramètres", name, f->nparams);
	return CUDA_SUCCESS;
}

static CUresult op_launch(const struct shm *s, uint32_t owner, const struct nvpv_msg *c)
{
	struct handle *f = h_get(c->a[0], H_FUNC);
	uint8_t pbuf[MAX_PARAM_BYTES];
	void *pptr[NVPV_MAX_KPARAMS];
	uint64_t plen = c->a[9], off = 0;

	if (!f || f->owner != owner)
		return CUDA_ERROR_INVALID_HANDLE;
	if (c->a[10] != f->nparams || plen > sizeof(pbuf) || !heap_ok(s, c->a[8], plen))
		return CUDA_ERROR_INVALID_VALUE;
	for (int i = 1; i <= 6; i++)
		if (c->a[i] == 0 || c->a[i] > 0x7fffffffu)
			return CUDA_ERROR_INVALID_VALUE;

	/* Copie locale puis découpage selon NOS tailles, pas celles de l'invité. */
	memcpy(pbuf, s->heap + c->a[8], plen);
	for (uint32_t i = 0; i < f->nparams; i++) {
		if (f->psize[i] > plen - off)
			return CUDA_ERROR_INVALID_VALUE;
		pptr[i] = pbuf + off;
		off += f->psize[i];
	}

	/* Les pointeurs device contenus dans les paramètres ne peuvent pas être
	 * validés ici : le noyau GPU s'exécute dans l'espace d'adressage GPU de
	 * CE processus (contextes de cette seule VM), la MMU GPU fait le reste. */
	return cuLaunchKernel(f->u.fn,
			      (unsigned)c->a[1], (unsigned)c->a[2], (unsigned)c->a[3],
			      (unsigned)c->a[4], (unsigned)c->a[5], (unsigned)c->a[6],
			      (unsigned)c->a[7], NULL, f->nparams ? pptr : NULL, NULL);
}

static CUresult execute(const struct shm *s, const struct nvpv_msg *c, struct nvpv_msg *r)
{
	uint32_t owner = 0;
	CUresult res;

	switch (c->opcode) {
	case NVPV_OP_NOP:
		return CUDA_SUCCESS;

	case NVPV_OP_INIT:
		return CUDA_SUCCESS;          /* cuInit déjà fait côté hôte */

	case NVPV_OP_DRIVER_VERSION: {
		int v = 0;

		res = cuDriverGetVersion(&v);
		r->a[0] = (uint64_t)v;
		return res;
	}
	case NVPV_OP_DEVICE_COUNT:
		r->a[0] = 1;                  /* l'invité ne voit QUE le GPU délégué */
		return CUDA_SUCCESS;

	case NVPV_OP_DEVICE_GET:
		if (c->a[0] != 0)
			return CUDA_ERROR_INVALID_DEVICE;
		r->a[0] = 0;
		return CUDA_SUCCESS;

	case NVPV_OP_DEVICE_NAME: {
		char name[256];

		if (c->a[0] != 0)
			return CUDA_ERROR_INVALID_DEVICE;
		if (!c->a[2] || c->a[2] > sizeof(name) || !heap_ok(s, c->a[1], c->a[2]))
			return CUDA_ERROR_INVALID_VALUE;
		res = cuDeviceGetName(name, (int)c->a[2], g_dev);
		if (res == CUDA_SUCCESS)
			memcpy(s->heap + c->a[1], name, strnlen(name, c->a[2] - 1) + 1);
		return res;
	}
	case NVPV_OP_DEVICE_TOTAL_MEM: {
		size_t total = 0;

		if (c->a[0] != 0)
			return CUDA_ERROR_INVALID_DEVICE;
		res = cuDeviceTotalMem(&total, g_dev);
		r->a[0] = total < g_quota_bytes ? total : g_quota_bytes;
		return res;
	}
	case NVPV_OP_DEVICE_ATTRIBUTE: {
		int v = 0;

		if (c->a[1] != 0)
			return CUDA_ERROR_INVALID_DEVICE;
		if (c->a[0] == 0 || c->a[0] >= CU_DEVICE_ATTRIBUTE_MAX)
			return CUDA_ERROR_INVALID_VALUE;
		res = cuDeviceGetAttribute(&v, (CUdevice_attribute)c->a[0], g_dev);
		r->a[0] = (uint64_t)(int64_t)v;
		return res;
	}

	case NVPV_OP_CTX_CREATE: {
		CUcontext ctx;
		uint64_t id;

		if (c->a[1] != 0)
			return CUDA_ERROR_INVALID_DEVICE;
		id = h_new(H_CTX, 0);
		if (!id)
			return CUDA_ERROR_OUT_OF_MEMORY;
		/* Seuls les drapeaux d'ordonnancement CPU sont acceptés. */
		res = cuCtxCreate(&ctx, NULL, (unsigned)(c->a[0] & CU_CTX_SCHED_MASK), g_dev);
		if (res != CUDA_SUCCESS) {
			g_h[id].type = H_FREE;
			return res;
		}
		g_h[id].u.ctx = ctx;
		r->a[0] = id;
		logmsg(1, "contexte %llu créé", (unsigned long long)id);
		return CUDA_SUCCESS;
	}
	case NVPV_OP_CTX_DESTROY: {
		struct handle *h = h_get(c->a[0], H_CTX);

		if (!h)
			return CUDA_ERROR_INVALID_CONTEXT;
		res = cuCtxDestroy(h->u.ctx);
		forget_ctx((uint32_t)c->a[0]);
		return res;
	}
	}

	/* Toutes les opérations suivantes s'exécutent dans le contexte courant
	 * de l'invité, transmis dans chaque message. */
	res = bind_ctx(c->ctx, &owner);
	if (res != CUDA_SUCCESS)
		return res;

	switch (c->opcode) {
	case NVPV_OP_CTX_SYNCHRONIZE:
		return cuCtxSynchronize();

	case NVPV_OP_MODULE_LOAD_DATA: {
		uint64_t off = c->a[0], len = c->a[1], id;
		uint8_t *img;
		CUmodule mod;

		if (!len || len > MAX_MODULE_SIZE || !heap_ok(s, off, len))
			return CUDA_ERROR_INVALID_VALUE;
		/* Copie locale + NUL final : le PTX doit être une chaîne terminée. */
		img = malloc(len + 1);
		if (!img)
			return CUDA_ERROR_OUT_OF_MEMORY;
		memcpy(img, s->heap + off, len);
		img[len] = '\0';
		res = cuModuleLoadData(&mod, img);
		free(img);
		if (res != CUDA_SUCCESS)
			return res;
		id = h_new(H_MODULE, owner);
		if (!id) {
			cuModuleUnload(mod);
			return CUDA_ERROR_OUT_OF_MEMORY;
		}
		g_h[id].u.mod = mod;
		r->a[0] = id;
		return CUDA_SUCCESS;
	}
	case NVPV_OP_MODULE_UNLOAD: {
		struct handle *m = h_get(c->a[0], H_MODULE);

		if (!m || m->owner != owner)
			return CUDA_ERROR_INVALID_HANDLE;
		res = cuModuleUnload(m->u.mod);
		/* Les fonctions issues de ce module deviennent invalides. */
		for (uint32_t i = 1; i < MAX_HANDLES; i++)
			if (g_h[i].type == H_FUNC && g_h[i].parent == c->a[0])
				g_h[i].type = H_FREE;
		m->type = H_FREE;
		return res;
	}
	case NVPV_OP_MODULE_GET_FUNCTION:
		return op_module_get_function(s, owner, c, r);

	case NVPV_OP_MEM_ALLOC: {
		uint64_t size = c->a[0];
		CUdeviceptr p;
		size_t i;

		if (!size)
			return CUDA_ERROR_INVALID_VALUE;
		if (size > g_quota_bytes - g_used_bytes)
			return CUDA_ERROR_OUT_OF_MEMORY;   /* quota VM */
		for (i = 0; i < MAX_ALLOCS && g_allocs[i].ptr; i++)
			;
		if (i == MAX_ALLOCS)
			return CUDA_ERROR_OUT_OF_MEMORY;
		res = cuMemAlloc(&p, size);
		if (res != CUDA_SUCCESS)
			return res;
		g_allocs[i] = (struct alloc){ .ptr = p, .size = size, .owner = owner };
		g_used_bytes += size;
		r->a[0] = p;
		return CUDA_SUCCESS;
	}
	case NVPV_OP_MEM_FREE:
		for (size_t i = 0; i < MAX_ALLOCS; i++) {
			if (g_allocs[i].ptr == c->a[0] && g_allocs[i].owner == owner) {
				res = cuMemFree(g_allocs[i].ptr);
				g_used_bytes -= g_allocs[i].size;
				g_allocs[i].ptr = 0;
				return res;
			}
		}
		return CUDA_ERROR_INVALID_VALUE;

	case NVPV_OP_MEMCPY_HTOD:
		if (!heap_ok(s, c->a[1], c->a[2]) || !dptr_ok(owner, c->a[0], c->a[2]))
			return CUDA_ERROR_INVALID_VALUE;
		/* Tas enregistré via cuMemHostRegister : DMA direct, zéro copie CPU. */
		return cuMemcpyHtoD(c->a[0], s->heap + c->a[1], c->a[2]);

	case NVPV_OP_MEMCPY_DTOH:
		if (!heap_ok(s, c->a[0], c->a[2]) || !dptr_ok(owner, c->a[1], c->a[2]))
			return CUDA_ERROR_INVALID_VALUE;
		return cuMemcpyDtoH(s->heap + c->a[0], c->a[1], c->a[2]);

	case NVPV_OP_LAUNCH_KERNEL:
		return op_launch(s, owner, c);

	case NVPV_OP_MEM_GET_INFO: {
		size_t fr = 0, tot = 0;

		res = cuMemGetInfo(&fr, &tot);
		tot = tot < g_quota_bytes ? tot : g_quota_bytes;
		fr = g_quota_bytes - g_used_bytes < fr ? g_quota_bytes - g_used_bytes : fr;
		r->a[0] = fr;
		r->a[1] = tot;
		return res;
	}
	}
	return CUDA_ERROR_NOT_SUPPORTED;
}

/* ----------------------------------------------------- boucle d'anneau */

/* Traite toutes les commandes en attente. Retourne le nombre de réponses
 * publiées (pour savoir s'il faut lever une interruption). */
static unsigned process_ring(struct shm *s)
{
	struct nvpv_shm_hdr *h = s->hdr;
	const uint32_t mask = NVPV_RING_ENTRIES - 1;
	uint32_t head = load_acq(&h->cmd_head);
	uint32_t tail = h->cmd_tail;
	uint32_t rhead = h->rsp_head;
	unsigned done = 0;

	if (head - tail > NVPV_RING_ENTRIES) {
		logmsg(0, "anneau incohérent (head=%u tail=%u) : commandes ignorées", head, tail);
		store_rel(&h->cmd_tail, head);
		return 0;
	}

	while (tail != head) {
		struct nvpv_msg c, r;

		/* Anneau de réponses plein : on attend que l'invité consomme. */
		if (rhead - load_acq(&h->rsp_tail) >= NVPV_RING_ENTRIES)
			break;

		memcpy(&c, &s->cmd[tail & mask], sizeof(c));   /* copie AVANT usage */
		memset(&r, 0, sizeof(r));
		r.opcode = c.opcode;
		r.seq = c.seq;
		r.status = (int32_t)execute(s, &c, &r);
		if (r.status != CUDA_SUCCESS)
			logmsg(1, "op %u seq %u -> %s", c.opcode, c.seq, cuerr((CUresult)r.status));

		memcpy(&s->rsp[rhead & mask], &r, sizeof(r));
		rhead++;
		tail++;
		store_rel(&h->rsp_head, rhead);
		store_rel(&h->cmd_tail, tail);
		done++;
	}
	return done;
}

/* ---------------------------------------------------------------- main */

static volatile sig_atomic_t g_stop;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void usage(const char *argv0)
{
	fprintf(stderr,
		"usage: %s --uuid UUID [--device N] [--mem-quota-mb MB] [-v]\n"
		"  --uuid          UUID de l'instance mdev nv_paravirt_mdev\n"
		"  --device        ordinal CUDA du GPU hôte délégué (défaut 0)\n"
		"  --mem-quota-mb  VRAM maximale pour la VM (défaut 4096)\n"
		"  --shm-file F    test de bouclage sur l'hôte, sans module ni VM :\n"
		"                  F (ex. /dev/shm/nvpv-test) remplace /dev/nvpv,\n"
		"                  le client utilise NVPV_SHM_FILE=F\n"
		"  --shm-mb N      taille de F en MiB (défaut 64)\n", argv0);
}

#define CK(call) do { CUresult _r = (call); if (_r != CUDA_SUCCESS) { \
	logmsg(0, "%s : %s", #call, cuerr(_r)); return 1; } } while (0)

int main(int argc, char **argv)
{
	static const struct option opts[] = {
		{ "uuid", required_argument, NULL, 'u' },
		{ "device", required_argument, NULL, 'd' },
		{ "mem-quota-mb", required_argument, NULL, 'q' },
		{ "verbose", no_argument, NULL, 'v' },
		{ "shm-file", required_argument, NULL, 'f' },
		{ "shm-mb", required_argument, NULL, 'm' },
		{ NULL, 0, NULL, 0 },
	};
	struct nvpv_attach att = { 0 };
	struct nvpv_info info;
	struct shm s = { 0 };
	unsigned long quota_mb = 4096, shm_mb = 64;
	const char *shm_file = NULL;
	CUcontext primary;
	uint32_t gen;
	bool registered = false;
	int fd = -1, efd, opt;

	while ((opt = getopt_long(argc, argv, "u:d:q:v", opts, NULL)) != -1) {
		switch (opt) {
		case 'u': snprintf(att.uuid, sizeof(att.uuid), "%s", optarg); break;
		case 'd': g_dev_ordinal = atoi(optarg); break;
		case 'q': quota_mb = strtoul(optarg, NULL, 0); break;
		case 'v': g_verbose++; break;
		case 'f': shm_file = optarg; break;
		case 'm': shm_mb = strtoul(optarg, NULL, 0); break;
		default: usage(argv[0]); return 2;
		}
	}
	if (!att.uuid[0] && !shm_file) {
		usage(argv[0]);
		return 2;
	}
	g_quota_bytes = (size_t)quota_mb << 20;

	g_allocs = calloc(MAX_ALLOCS, sizeof(*g_allocs));
	if (!g_allocs)
		return 1;

	if (shm_file) {
		/* Mode bouclage : on joue aussi le rôle du module noyau. */
		int sfd = open(shm_file, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);

		if (shm_mb < 1 || shm_mb > 1024 || sfd < 0 ||
		    ftruncate(sfd, (off_t)shm_mb << 20) < 0) {
			perror("shm-file");
			return 1;
		}
		s.size = (uint64_t)shm_mb << 20;
		s.base = mmap(NULL, s.size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
		close(sfd);
		if (s.base == MAP_FAILED) {
			perror("mmap shm-file");
			return 1;
		}
		s.hdr = (struct nvpv_shm_hdr *)s.base;
		s.hdr->ring_entries = NVPV_RING_ENTRIES;
		s.hdr->msg_size = NVPV_MSG_SIZE;
		s.hdr->cmd_ring_off = NVPV_CMD_RING_OFF;
		s.hdr->rsp_ring_off = NVPV_RSP_RING_OFF;
		s.hdr->heap_off = NVPV_HEAP_OFF;
		s.hdr->heap_size = s.size - NVPV_HEAP_OFF;
		s.hdr->version = NVPV_VERSION;
		__atomic_store_n(&s.hdr->magic, NVPV_MAGIC, __ATOMIC_RELEASE);
		goto mapped;
	}

	/* 1. Attache à l'instance mdev et projection de la BAR2. */
	fd = open("/dev/" NVPV_CTL_NAME, O_RDWR | O_CLOEXEC);
	if (fd < 0) {
		perror("open /dev/nvpv");
		return 1;
	}
	if (ioctl(fd, NVPV_IOC_ATTACH, &att) < 0) {
		perror("NVPV_IOC_ATTACH");
		return 1;
	}
	if (ioctl(fd, NVPV_IOC_GET_INFO, &info) < 0) {
		perror("NVPV_IOC_GET_INFO");
		return 1;
	}
	s.size = info.shm_size;
	s.base = mmap(NULL, s.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (s.base == MAP_FAILED) {
		perror("mmap");
		return 1;
	}
	s.hdr = (struct nvpv_shm_hdr *)s.base;
mapped:
	if (s.hdr->magic != NVPV_MAGIC || s.hdr->version != NVPV_VERSION) {
		logmsg(0, "en-tête shm invalide");
		return 1;
	}
	/* Disposition fixée par le protocole : on n'utilise PAS les offsets
	 * de l'en-tête, que l'invité pourrait avoir réécrits. */
	s.cmd = (struct nvpv_msg *)(s.base + NVPV_CMD_RING_OFF);
	s.rsp = (struct nvpv_msg *)(s.base + NVPV_RSP_RING_OFF);
	s.heap = s.base + NVPV_HEAP_OFF;
	s.heap_size = s.size - NVPV_HEAP_OFF;

	/* 2. Sonnette : eventfd signalé par le noyau à chaque écriture DOORBELL. */
	efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	if (efd < 0 || (fd >= 0 && ioctl(fd, NVPV_IOC_SET_DOORBELL, &efd) < 0)) {
		perror("doorbell");
		return 1;
	}

	/* 3. CUDA hôte : contexte primaire pour l'enregistrement du tas. */
	CK(cuInit(0));
	CK(cuDeviceGet(&g_dev, g_dev_ordinal));
	{
		char name[128];

		CK(cuDeviceGetName(name, sizeof(name), g_dev));
		logmsg(0, "GPU délégué : %s (ordinal %d), quota %lu MiB, BAR2 %llu MiB",
		       name, g_dev_ordinal, quota_mb, (unsigned long long)(s.size >> 20));
	}
	CK(cuDevicePrimaryCtxRetain(&primary, g_dev));
	CK(cuCtxSetCurrent(primary));
	/* Épingle les pages de la BAR2 : les memcpy deviennent des DMA directs
	 * depuis la mémoire que l'invité voit (zéro copie côté hôte). */
	if (cuMemHostRegister(s.heap, s.heap_size, CU_MEMHOSTREGISTER_PORTABLE) == CUDA_SUCCESS) {
		registered = true;
		logmsg(0, "tas partagé épinglé (DMA direct)");
	} else {
		logmsg(0, "cuMemHostRegister refusé : copies via tampon de transit du pilote");
	}

	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);

	gen = __atomic_load_n(&s.hdr->generation, __ATOMIC_ACQUIRE);
	logmsg(0, "prêt (génération %u), en attente de l'invité", gen);

	/* 4. Boucle : réveil sur sonnette, sinon re-scan toutes les 100 ms
	 *    (filet de sécurité si une sonnette a été manquée). */
	while (!g_stop) {
		struct pollfd p = { .fd = efd, .events = POLLIN };
		uint32_t cur;
		uint64_t cnt;

		/* En bouclage il n'y a pas de sonnette : scrutation à 1 ms. */
		if (poll(&p, 1, fd >= 0 ? 100 : 1) < 0 && errno != EINTR)
			break;
		if (p.revents & POLLIN)
			(void)!read(efd, &cnt, sizeof(cnt));

		cur = __atomic_load_n(&s.hdr->generation, __ATOMIC_ACQUIRE);
		if (cur != gen) {
			/* Reset du périphérique (reboot VM) : tout ce que l'invité avait
			 * alloué sur le GPU est rendu à l'hôte. */
			logmsg(0, "reset invité (génération %u -> %u) : libération GPU", gen, cur);
			cuCtxSetCurrent(primary);
			destroy_all();
			gen = cur;
			continue;
		}

		if (process_ring(&s)) {
			uint32_t bits = NVPV_IRQ_RSP;

			cuCtxSetCurrent(primary);
			if (fd >= 0)
				ioctl(fd, NVPV_IOC_RAISE_IRQ, &bits);
		}
	}

	logmsg(0, "arrêt");
	cuCtxSetCurrent(primary);
	destroy_all();
	if (registered)
		cuMemHostUnregister(s.heap);
	cuDevicePrimaryCtxRelease(g_dev);
	munmap(s.base, s.size);
	close(efd);
	if (fd >= 0)
		close(fd);
	free(g_allocs);
	return 0;
}
