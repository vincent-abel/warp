/* SPDX-License-Identifier: (GPL-2.0 OR MIT) */
/*
 * nvpv_proto.h - Protocole partagé entre :
 *   - le module noyau hôte   (nv_paravirt_mdev.ko)
 *   - le démon hôte          (nv_virt_daemon)
 *   - la bibliothèque invitée (libcuda.so.1 de remplacement)
 *
 * Ce fichier ne dépend que de types à taille fixe : il compile en
 * espace noyau (<linux/types.h>) comme en espace utilisateur (<stdint.h>).
 *
 * Périphérique PCI virtuel exposé à l'invité :
 *
 *   BAR0  4 KiB, MMIO piégé (chaque accès = sortie VM -> QEMU -> module)
 *         registres de contrôle, dont la sonnette (doorbell).
 *   BAR2  N MiB, 64 bits préfetchable, mmap direct (aucune sortie VM)
 *         = mémoire partagée invité <-> démon : en-tête, 2 anneaux, tas.
 *
 * Disposition de BAR2 :
 *
 *   0x00000  struct nvpv_shm_hdr       (1 page)
 *   0x00200  struct nvpv_evt_ring      (dans la page 0) hôte -> invité
 *   0x01000  anneau de commandes       (NVPV_RING_ENTRIES x 256 o) invité -> hôte
 *   0x11000  anneau de réponses        (NVPV_RING_ENTRIES x 256 o) hôte  -> invité
 *   0x21000  tas de données            (reste de la BAR)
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
 * Identifiants PCI. 0x1b36 est le vendeur "Red Hat, Inc." utilisé par
 * les périphériques QEMU ; 0x00f0 n'y est pas attribué à ce jour.
 * Usage de laboratoire uniquement : changer avant toute diffusion.
 */
#define NVPV_PCI_VENDOR_ID      0x1b36
#define NVPV_PCI_DEVICE_ID      0x00f0
#define NVPV_PCI_CLASS          0x038000   /* Display controller, other */

#define NVPV_MAGIC              0x5650564eu /* "NVPV" en little-endian */
#define NVPV_VERSION            1u

/* ---------------------------------------------------------------- BAR0 */
#define NVPV_BAR0_SIZE          0x1000

#define NVPV_REG_MAGIC          0x00 /* RO  NVPV_MAGIC                         */
#define NVPV_REG_VERSION        0x04 /* RO  NVPV_VERSION                       */
#define NVPV_REG_SHM_SIZE_LO    0x08 /* RO  taille de BAR2                     */
#define NVPV_REG_SHM_SIZE_HI    0x0c /* RO                                     */
#define NVPV_REG_DOORBELL       0x10 /* WO  toute écriture réveille le démon   */
#define NVPV_REG_IRQ_STATUS     0x14 /* RO  bits d'interruption en attente     */
#define NVPV_REG_IRQ_ACK        0x18 /* WO  écrire 1 efface le bit             */
#define NVPV_REG_HOST_STATUS    0x1c /* RO  NVPV_HOST_*                        */

#define NVPV_IRQ_RSP            (1u << 0) /* réponses disponibles */
#define NVPV_IRQ_EVENT          (1u << 1) /* événements RM : anneau d'événements */
#define NVPV_HOST_DAEMON_READY  (1u << 0) /* un démon est attaché */

/* ---------------------------------------------------------------- BAR2 */
#define NVPV_RING_ENTRIES       256u                /* puissance de 2 */
#define NVPV_MSG_SIZE           256u
#define NVPV_HDR_OFF            0x00000u
#define NVPV_CMD_RING_OFF       0x01000u
#define NVPV_RSP_RING_OFF       (NVPV_CMD_RING_OFF + NVPV_RING_ENTRIES * NVPV_MSG_SIZE)
#define NVPV_HEAP_OFF           (NVPV_RSP_RING_OFF + NVPV_RING_ENTRIES * NVPV_MSG_SIZE)

/*
 * En-tête de la mémoire partagée. Chaque indice vit sur sa propre ligne
 * de cache (64 o) et n'a qu'un seul écrivain :
 *   cmd_head : invité   cmd_tail : démon
 *   rsp_head : démon    rsp_tail : invité
 * Les indices sont des compteurs libres (u32) ; position = idx & (N-1).
 * Producteur : écrit l'entrée, puis publie head avec une barrière release.
 * Consommateur : lit head avec acquire, consomme, publie tail en release.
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
	/* Incrémenté par le noyau à chaque reset du périphérique (reboot VM) :
	 * le démon libère alors toutes les ressources GPU de l'invité. */
	nvpv_u32 generation;
	nvpv_u32 _pad0[5];
	/* 64 */ nvpv_u32 cmd_head; nvpv_u32 _pad1[15];
	/* 128 */ nvpv_u32 cmd_tail; nvpv_u32 _pad2[15];
	/* 192 */ nvpv_u32 rsp_head; nvpv_u32 _pad3[15];
	/* 256 */ nvpv_u32 rsp_tail; nvpv_u32 _pad4[15];
};

/*
 * Anneau d'événements RM (hôte -> invité), dans la page 0 de BAR2, après
 * l'en-tête. Chaque entrée est l'identifiant de session invitée dont le fd
 * hôte est devenu lisible (événement OS RM en attente). Le démon écrit
 * l'entrée, publie head (release), puis lève NVPV_IRQ_EVENT ; l'invité lit
 * head (acquire), consomme, publie tail (release). Indices libres (u32),
 * position = idx & mask. Anneau plein : l'événement est perdu et drop
 * est incrémenté (l'invité doit alors réveiller toutes ses sessions).
 * Le démon (ré)initialise l'anneau à son démarrage et à chaque reset.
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
 * Message (commande ou réponse), 256 octets fixes.
 *  - commande : opcode, seq, ctx (poignée de contexte courant), a[] = arguments
 *  - réponse  : même opcode/seq, status = CUresult, a[] = valeurs de retour
 * Les données volumineuses passent par le tas : a[i] contient alors un
 * décalage relatif au début du tas et a[i+1] une longueur.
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

/* Nombre maximal de paramètres de noyau CUDA renvoyés par GET_FUNCTION. */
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
	NVPV_OP_MEM_GET_INFO,       /* -> a0=free a1=total (quota appliqué)       */
	NVPV_OP_MAX
};

#endif /* NVPV_PROTO_H */
