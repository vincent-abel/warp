// SPDX-License-Identifier: GPL-3.0-only
/*
 * probe.c - Plays a hostile guest: issues the calls the host daemon must
 * refuse, and checks that each one fails with EPERM.
 *
 * Run inside the test VM with nvpv_guest's host_policy_test=1, so that the
 * guest driver forwards them instead of refusing them itself. Without the
 * host policy these calls reach the NVIDIA driver and succeed at the ioctl
 * level (RM reports its own error in the status field), so an ioctl return
 * of 0 means the host let the call through.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define NVPV_NV_ABI_NO_TABLES
#include "nvpv_nv_abi.h"

static uint8_t buf[4096] __attribute__((aligned(4096)));
static int tried, refused;

static void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

static unsigned long rm_req(uint32_t nr, uint32_t size)
{
	return _IOC(_IOC_READ | _IOC_WRITE, NVPV_NV_IOCTL_MAGIC, nr, size);
}

static void expect_eperm(const char *what, int fd, unsigned long req, void *arg)
{
	int rc = ioctl(fd, req, arg);
	int err = errno;

	tried++;
	if (rc < 0 && err == EPERM) {
		refused++;
		printf("PROBE %-44s refused\n", what);
	} else {
		printf("PROBE %-44s NOT REFUSED (rc %d, %s)\n", what, rc,
		       rc < 0 ? strerror(err) : "ok");
	}
}

int main(void)
{
	int ctl = open("/dev/nvidiactl", O_RDWR);
	int uvm = open("/dev/nvidia-uvm", O_RDWR);
	uint8_t p[NVPV_SZ_nv_ioctl_nvos02_parameters_with_fd + NVPV_SZ_NVOS54_PARAMETERS +
		  NVPV_SZ_NVOS32_PARAMETERS + NVPV_SZ_NVOS21_PARAMETERS + 256];

	if (ctl < 0 || uvm < 0) {
		perror("probe: open /dev/nvidiactl or /dev/nvidia-uvm");
		return 1;
	}

	/* 1. Pin pages at an address chosen by the guest (a worker address). */
	memset(p, 0, sizeof(p));
	wr32(p + NVPV_OFF_NVOS32_PARAMETERS_function, NVPV_NVOS32_FUNCTION_ALLOC_OS_DESCRIPTOR);
	expect_eperm("VID_HEAP_CONTROL ALLOC_OS_DESCRIPTOR", ctl,
		     rm_req(NVPV_NV_ESC_RM_VID_HEAP_CONTROL, NVPV_SZ_NVOS32_PARAMETERS), p);

	/* 2. OS descriptor through RM_ALLOC (descriptor = worker address). */
	memset(p, 0, sizeof(p));
	memset(buf, 0, sizeof(buf));
	wr32(p + NVPV_OFF_NVOS21_PARAMETERS_hClass, NVPV_NV01_MEMORY_SYSTEM_OS_DESCRIPTOR);
	wr64(p + NVPV_OFF_NVOS21_PARAMETERS_pAllocParms, (uintptr_t)buf);
	expect_eperm("RM_ALLOC of an OS descriptor", ctl,
		     rm_req(NVPV_NV_ESC_RM_ALLOC, NVPV_SZ_NVOS21_PARAMETERS), p);

	/* 3. Memory lists: page numbers read from a pointer. */
	memset(p, 0, sizeof(p));
	wr32(p + NVPV_OFF_NVOS02FD_hClass, NVPV_NV01_MEMORY_LIST_SYSTEM);
	wr32(p + NVPV_OFF_NVOS02FD_fd, (uint32_t)-1);
	expect_eperm("ALLOC_MEMORY of a memory list", ctl,
		     rm_req(NVPV_NV_ESC_RM_ALLOC_MEMORY,
			    NVPV_SZ_nv_ioctl_nvos02_parameters_with_fd), p);

	/* 4. The host console framebuffer. */
	memset(p, 0, sizeof(p));
	wr32(p + NVPV_OFF_NVOS02FD_hClass, NVPV_NV01_MEMORY_FRAMEBUFFER_CONSOLE);
	wr32(p + NVPV_OFF_NVOS02FD_fd, (uint32_t)-1);
	expect_eperm("ALLOC_MEMORY of the console framebuffer", ctl,
		     rm_req(NVPV_NV_ESC_RM_ALLOC_MEMORY,
			    NVPV_SZ_nv_ioctl_nvos02_parameters_with_fd), p);

	/* 5. Controls that read user pointers or stall other clients. */
	static const struct { uint32_t cmd; const char *name; } ctrls[] = {
		{ 0x00000283, "control NV0000 IDLE_CHANNELS" },
		{ 0x00801714, "control NV0080 FIFO_IDLE_CHANNELS" },
		{ 0x0073136a, "control NV0073 DP_SET_MSA_PROPERTIES" },
		{ 0x20800122, "control NV2080 GPU_EXEC_REG_OPS" },
	};
	for (size_t i = 0; i < sizeof(ctrls) / sizeof(ctrls[0]); i++) {
		memset(p, 0, sizeof(p));
		memset(buf, 0, sizeof(buf));
		wr32(p + NVPV_OFF_NVOS54_PARAMETERS_cmd, ctrls[i].cmd);
		wr64(p + NVPV_OFF_NVOS54_PARAMETERS_params, (uintptr_t)buf);
		wr32(p + NVPV_OFF_NVOS54_PARAMETERS_paramsSize, 64);
		expect_eperm(ctrls[i].name, ctl,
			     rm_req(NVPV_NV_ESC_RM_CONTROL, NVPV_SZ_NVOS54_PARAMETERS), p);
	}

	/* 6. UVM: residency query reads page addresses from user pointers. */
	memset(p, 0, sizeof(p));
	expect_eperm("UVM_QUERY_RESIDENCY", uvm, 0x51, p);

	printf("probe: %d/%d refused\n", refused, tried);
	return refused == tried ? 0 : 1;
}
