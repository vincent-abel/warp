// SPDX-License-Identifier: GPL-3.0-only
/*
 * vramfill.c - VRAM quota test, linked against the real libcuda.
 *
 *   vramfill            allocate 64 MiB blocks until CUDA refuses, print
 *                       "vramfill: N MiB", free everything, exit
 *   vramfill HOLD SECS  allocate HOLD MiB, print "vramfill: holding N MiB",
 *                       keep it SECS seconds, exit
 */
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define BLOCK (64ULL << 20)
#define MAX_BLOCKS 4096

int main(int argc, char **argv)
{
	static CUdeviceptr blk[MAX_BLOCKS];
	unsigned long long hold = argc > 2 ? strtoull(argv[1], NULL, 0) << 20 : 0;
	int secs = argc > 2 ? atoi(argv[2]) : 0;
	CUcontext ctx;
	CUdevice dev;
	CUresult r;
	int n = 0;

	if (cuInit(0) || cuDeviceGet(&dev, 0) || cuCtxCreate(&ctx, NULL, 0, dev)) {
		fprintf(stderr, "vramfill: CUDA init failed\n");
		return 1;
	}
	while (n < MAX_BLOCKS && (!hold || (unsigned long long)n * BLOCK < hold)) {
		r = cuMemAlloc(&blk[n], BLOCK);
		if (r != CUDA_SUCCESS)
			break;
		n++;
	}
	if (hold) {
		printf("vramfill: holding %llu MiB\n", (unsigned long long)n * BLOCK >> 20);
		fflush(stdout);
		sleep(secs);
	} else {
		printf("vramfill: %llu MiB\n", (unsigned long long)n * BLOCK >> 20);
	}
	while (n)
		cuMemFree(blk[--n]);
	cuCtxDestroy(ctx);
	return 0;
}
