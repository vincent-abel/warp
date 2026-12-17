# nvpv : paravirtualisation GPU par API remoting (QEMU/KVM, NVIDIA)

Une VM QEMU/KVM utilise la RTX 5070 Ti de l'hôte pour du calcul CUDA. Pendant
ce temps, le GPU continue d'afficher le bureau de l'hôte. Le GPU n'est
jamais retiré au pilote NVIDIA de l'hôte. Le firmware GSP n'est pas touché.

## Architecture

```
 ┌──────────────────────────── VM (invité Linux) ────────────────────────────┐
 │  application CUDA (Driver API)                                            │
 │      │ cuMemAlloc / cuLaunchKernel / ...                                  │
 │  libcuda.so.1 nvpv (guest/) ── sérialise en nvpv_msg de 256 o             │
 │      │ écrit dans          │ écrit BAR0.DOORBELL                          │
 │      ▼                     ▼                                              │
 │  BAR2 (mmap, RAM)      BAR0 (MMIO piégé)  ◄── PCI 1b36:00f0 virtuel       │
 └──────┼─────────────────────┼──────────────────────────────────────────────┘
        │ memslot KVM         │ sortie VM → QEMU vfio-pci → write() sur le fd vfio
        │ (aucune sortie VM)  ▼
 ┌──────┼──────── noyau hôte : nv_paravirt_mdev.ko (kernel/) ─────────────────┐
 │      │   nvpv_state : config PCI émulée │ regs BAR0 │ shm = vmalloc_user   │
 │      │   DOORBELL ─► eventfd_signal(doorbell_ctx) ───────────┐            │
 │      │   RAISE_IRQ ◄─ ioctl ; eventfd_signal(msi_trigger) ─► irqfd KVM → MSI│
 └──────┼──────────────────────────────────────────────────────┼────────────┘
        │ mmap /dev/nvpv (mêmes pages physiques)                │ poll(eventfd)
 ┌──────▼──────────── nv_virt_daemon (daemon/), 1 par VM ───────▼────────────┐
 │  copie locale du message → validation → table de poignées → CUDA réel     │
 │  tas BAR2 épinglé (cuMemHostRegister) : memcpy = DMA GPU direct           │
 │  quota VRAM, GPU unique exposé, libération complète au reset de la VM     │
 └──────────────────────────────┬────────────────────────────────────────────┘
                                │ libcuda.so (pilote NVIDIA hôte, inchangé)
                    ┌───────────▼───────────┐
                    │  RTX 5070 Ti (GB203)  │◄── compositeur Wayland/X11 hôte
                    └───────────────────────┘    (autre processus, autre VA GPU)
```

### Mémoire partagée (BAR2)

| Offset | Contenu | Écrivain |
|---|---|---|
| `0x00000` | `nvpv_shm_hdr` : magic, génération, 4 indices (une ligne de cache chacun) | noyau (layout), invité (`cmd_head`, `rsp_tail`), démon (`cmd_tail`, `rsp_head`) |
| `0x01000` | anneau de commandes, 256 × 256 o | invité |
| `0x11000` | anneau de réponses, 256 × 256 o | démon |
| `0x21000` | tas de données (le reste de la BAR) | les deux, sous protocole |

Chaque anneau a un seul producteur et un seul consommateur. Les indices sont
des compteurs libres, publiés avec une barrière release et lus avec acquire.

### Isolation et synchronisation

- **Bureau hôte et VM** : le démon est un processus CUDA ordinaire. Le pilote
  NVIDIA lui donne son propre espace d'adressage GPU et le partage dans le
  temps avec le compositeur, comme pour n'importe quelle application. Un
  noyau GPU de l'invité ne peut adresser que la mémoire de ce processus.
- **VRAM** : le démon applique un quota (`--mem-quota-mb`). L'invité voit ce
  quota comme mémoire totale.
- **Confiance** : la BAR2 est considérée comme hostile. Le démon copie chaque
  message avant de le valider, pour éviter les doubles lectures. Il n'expose
  jamais de pointeur hôte : les contextes, modules et fonctions sont des
  indices dans une table typée. Les `memcpy` sont vérifiés contre les
  allocations du contexte appelant. Les tailles des paramètres de noyau
  viennent de `cuFuncGetParamInfo` côté hôte, jamais de l'invité.
- **Fences** : en v1 chaque appel est synchrone. La réponse sert de fence, et
  `cuCtxSynchronize` attend la fin réelle sur le GPU. Le champ `seq` détecte
  toute désynchronisation.
- **Reset ou reboot de la VM** : `VFIO_DEVICE_RESET` incrémente
  `generation`. Le démon détruit alors tous les contextes de l'invité.

## Prérequis hôte

- Noyau 6.8 ou plus avec `CONFIG_VFIO_MDEV=m` (vérifié sur 7.3.0-15-generic).
- Pilote NVIDIA (testé avec 620.73.04) et headers CUDA (`/usr/local/cuda/include`).
- QEMU 9 ou plus (testé avec 11.0.3).
- **Secure Boot actif** : le module doit être signé avec une clé MOK enrôlée.

## 1. Compilation (hôte)

```bash
make -C kernel
```

```bash
make -C daemon
```

```bash
make -C guest
```

## 2. Test sans VM (bouclage, aucun module requis)

Ce test fait passer toute la chaîne (libcuda invitée → anneaux → démon → GPU)
par un fichier dans `/dev/shm` :

```bash
./daemon/nv_virt_daemon --shm-file /dev/shm/nvpv-test --mem-quota-mb 1024 -v &
```

```bash
NVPV_SHM_FILE=/dev/shm/nvpv-test ./guest/vecadd
```

Résultat attendu : `vecadd n=16777216 : OK (0 erreurs)`.

## 3. Signature et chargement du module

Sur Ubuntu, la clé MOK de DKMS est déjà enrôlée :

```bash
sudo /usr/src/linux-headers-$(uname -r)/scripts/sign-file sha256 /path/to/MOK.priv /path/to/MOK.der kernel/nv_paravirt_mdev.ko
```

```bash
sudo modprobe -a vfio mdev vfio_iommu_type1
```

```bash
sudo insmod kernel/nv_paravirt_mdev.ko shm_mb=64 max_instances=2
```

## 4. Création de l'instance mdev

```bash
ls /sys/class/nv_paravirt/nv_paravirt_mdev/mdev_supported_types/
```

Le type porte le nom `<parent>-1`, choisi par le cœur mdev. Remplace
`TYPE` ci-dessous par le nom affiché :

```bash
UUID=$(uuidgen); echo "$UUID" | sudo tee /sys/class/nv_paravirt/nv_paravirt_mdev/mdev_supported_types/TYPE/create
```

```bash
ls /sys/bus/mdev/devices/
```

## 5. Démon puis VM

```bash
sudo ./daemon/nv_virt_daemon --uuid "$UUID" --mem-quota-mb 6144 -v
```

Dans un autre terminal (l'image disque `guest.qcow2` est un exemple) :

```bash
sudo qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -smp 4 -m 8G -drive file=guest.qcow2,if=virtio -device vfio-pci,sysfsdev=/sys/bus/mdev/devices/$UUID,display=off -nic user,model=virtio-net-pci -display none -serial mon:stdio
```

Variante iommufd au lieu du conteneur VFIO historique : ajoute
`-object iommufd,id=iommufd0` et `iommufd=iommufd0` à l'option `-device vfio-pci`.

## 6. Dans la VM

Copie `guest/` et `include/` dans la VM. Aucun pilote NVIDIA n'y est nécessaire.

```bash
lspci -nn -d 1b36:00f0
```

```bash
make -C guest
```

```bash
sudo ./guest/vecadd
```

`sudo` est nécessaire pour projeter `/sys/bus/pci/devices/*/resource{0,2}`.
Pour s'en passer, faire un `chown` de ces fichiers vers l'utilisateur.

Pendant ce temps, le bureau hôte reste utilisable. `nvidia-smi` sur l'hôte
montre `nv_virt_daemon` comme processus de calcul, à côté du compositeur.

## Vulkan (triangle) : utiliser Venus, pas un ICD maison

Un ICD Vulkan qui sérialise l'API doit couvrir plusieurs centaines de points
d'entrée, le mappage mémoire, les objets de synchronisation et la
présentation. C'est exactement ce que font déjà **Venus** (pilote Mesa invité)
et **virglrenderer** (hôte), par le même principe d'API remoting. Avec un hôte
NVIDIA :

```bash
qemu-system-x86_64 -enable-kvm -machine q35,memory-backend=mem0 -object memory-backend-memfd,id=mem0,size=8G,share=on -cpu host -smp 4 -m 8G -drive file=guest.qcow2,if=virtio -device virtio-vga-gl,hostmem=4G,blob=true,venus=true -display gtk,gl=on
```

Dans la VM (Mesa récent avec le pilote `virtio`) :

```bash
vulkaninfo --summary
```

```bash
vkcube
```

Le périphérique doit apparaître sous le nom « Virtio-GPU Venus (NVIDIA
GeForce RTX 5070 Ti) ». Le support de Venus sur un hôte NVIDIA propriétaire
dépend des versions de virglrenderer et du pilote : il faut le vérifier sur
ta configuration.

## Limites connues de la v1

- Seul le calcul CUDA via la Driver API est pris en charge, avec du PTX
  uniquement. Il n'y a pas de `cuGetProcAddress` : `libcudart` et les
  binaires produits par `nvcc` en runtime API ne fonctionnent pas encore.
- Les appels sont synchrones, sur le flux NULL, et un seul processus client
  peut être actif par VM. Si un processus invité plante sans appeler
  `cuCtxDestroy`, ses ressources ne sont libérées qu'au reset de la VM ou à
  l'arrêt du démon. La correction passe par un pilote noyau invité avec une
  session par fd.
- L'invité attend les réponses par scrutation. Le module lève bien une MSI
  (`RAISE_IRQ`), mais aucun pilote invité ne la consomme encore.
- Chaque sonnette coûte une sortie VM puis un aller-retour dans QEMU.
  L'optimisation suivante est un ioeventfd KVM sur `DOORBELL`.
- L'ID PCI `1b36:00f0` est réservé à un usage de laboratoire.
