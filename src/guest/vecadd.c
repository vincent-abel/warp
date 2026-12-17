// SPDX-License-Identifier: GPL-3.0-only
/*
 * vecadd.c - Premier test de calcul dans la VM : c[i] = a[i] + b[i].
 *
 * Le noyau GPU est du PTX écrit à la main (pas besoin de nvcc dans
 * l'invité) ; le pilote hôte le compile à la volée pour sm_120 (Blackwell).
 *
 * Construit deux fois par le Makefile :
 *   vecadd       -> libcuda_nvpv (invité, ou bouclage hôte)
 *   vecadd-host  -> vraie libcuda de l'hôte (-DUSE_REAL_CUDA), référence
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef USE_REAL_CUDA
#include <cuda.h>
#define CTX_CREATE(pctx, flags, dev) cuCtxCreate(pctx, NULL, flags, dev)
#else
#include "nvpv_cuda.h"
#define CTX_CREATE(pctx, flags, dev) cuCtxCreate(pctx, flags, dev)
#endif

static const char ptx[] =
	".version 7.0\n"
	".target sm_52\n"
	".address_size 64\n"
	".visible .entry vadd(\n"
	"    .param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u32 pn)\n"
	"{\n"
	"    .reg .pred %p<2>;\n"
	"    .reg .b32  %r<6>;\n"
	"    .reg .f32  %f<4>;\n"
	"    .reg .b64  %rd<11>;\n"
	"    ld.param.u64 %rd1, [pa];\n"
	"    ld.param.u64 %rd2, [pb];\n"
	"    ld.param.u64 %rd3, [pc];\n"
	"    ld.param.u32 %r2, [pn];\n"
	"    mov.u32 %r3, %ctaid.x;\n"
	"    mov.u32 %r4, %ntid.x;\n"
	"    mov.u32 %r5, %tid.x;\n"
	"    mad.lo.s32 %r1, %r3, %r4, %r5;\n"
	"    setp.ge.u32 %p1, %r1, %r2;\n"
	"    @%p1 bra DONE;\n"
	"    cvta.to.global.u64 %rd4, %rd1;\n"
	"    cvta.to.global.u64 %rd5, %rd2;\n"
	"    cvta.to.global.u64 %rd6, %rd3;\n"
	"    mul.wide.u32 %rd7, %r1, 4;\n"
	"    add.s64 %rd8, %rd4, %rd7;\n"
	"    add.s64 %rd9, %rd5, %rd7;\n"
	"    add.s64 %rd10, %rd6, %rd7;\n"
	"    ld.global.f32 %f1, [%rd8];\n"
	"    ld.global.f32 %f2, [%rd9];\n"
	"    add.f32 %f3, %f1, %f2;\n"
	"    st.global.f32 [%rd10], %f3;\n"
	"DONE:\n"
	"    ret;\n"
	"}\n";

#define CHECK(call) do {                                                  \
	CUresult _r = (call);                                             \
	if (_r != CUDA_SUCCESS) {                                         \
		const char *_s = NULL;                                    \
		cuGetErrorName(_r, &_s);                                  \
		fprintf(stderr, "%s:%d %s -> %d (%s)\n", __FILE__, __LINE__, \
			#call, (int)_r, _s ? _s : "?");                   \
		return 1;                                                 \
	}                                                                 \
} while (0)

int main(int argc, char **argv)
{
	unsigned int n = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : (1u << 24);
	size_t bytes = (size_t)n * sizeof(float);
	float *a = malloc(bytes), *b = malloc(bytes), *c = malloc(bytes);
	CUdevice dev;
	CUcontext ctx;
	CUmodule mod;
	CUfunction fn;
	CUdeviceptr da, db, dc;
	char name[128];
	int ver, major, minor, count;
	size_t total;
	unsigned int errors = 0;

	if (!a || !b || !c)
		return 1;
	for (unsigned int i = 0; i < n; i++) {
		a[i] = (float)i;
		b[i] = 2.0f * (float)i + 0.5f;
	}

	CHECK(cuInit(0));
	CHECK(cuDriverGetVersion(&ver));
	CHECK(cuDeviceGetCount(&count));
	CHECK(cuDeviceGet(&dev, 0));
	CHECK(cuDeviceGetName(name, sizeof(name), dev));
	CHECK(cuDeviceTotalMem(&total, dev));
	CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
	CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
	printf("pilote %d.%d, %d GPU visible(s) : %s, sm_%d%d, %zu MiB disponibles\n",
	       ver / 1000, (ver % 1000) / 10, count, name, major, minor, total >> 20);

	CHECK(CTX_CREATE(&ctx, 0, dev));
	CHECK(cuModuleLoadData(&mod, ptx));
	CHECK(cuModuleGetFunction(&fn, mod, "vadd"));

	CHECK(cuMemAlloc(&da, bytes));
	CHECK(cuMemAlloc(&db, bytes));
	CHECK(cuMemAlloc(&dc, bytes));
	CHECK(cuMemcpyHtoD(da, a, bytes));
	CHECK(cuMemcpyHtoD(db, b, bytes));

	{
		void *params[] = { &da, &db, &dc, &n };
		unsigned int block = 256, grid = (n + block - 1) / block;

		CHECK(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL));
	}
	CHECK(cuCtxSynchronize());
	CHECK(cuMemcpyDtoH(c, dc, bytes));

	for (unsigned int i = 0; i < n; i++)
		if (fabsf(c[i] - (a[i] + b[i])) > 1e-3f * fabsf(a[i] + b[i]) + 1e-6f)
			errors++;

	CHECK(cuMemFree(da));
	CHECK(cuMemFree(db));
	CHECK(cuMemFree(dc));
	CHECK(cuModuleUnload(mod));
	CHECK(cuCtxDestroy(ctx));

	printf("vecadd n=%u : %s (%u erreurs)\n", n, errors ? "ÉCHEC" : "OK", errors);
	free(a);
	free(b);
	free(c);
	return errors ? 1 : 0;
}
