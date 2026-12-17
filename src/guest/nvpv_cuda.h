/* SPDX-License-Identifier: GPL-3.0-only */
/*
 * nvpv_cuda.h - Sous-ensemble de la CUDA Driver API fourni par la
 * libcuda.so.1 paravirtualisée de l'invité. Déclarations écrites à la
 * main (pas de copie de cuda.h) ; les valeurs numériques des codes
 * d'erreur et la sémantique suivent la documentation publique CUDA.
 *
 * Limites v1 : un seul GPU visible, flux NULL uniquement, appels
 * synchrones, pas de cuGetProcAddress (donc pas de libcudart / nvcc
 * runtime API : les programmes doivent utiliser la Driver API).
 */
#ifndef NVPV_CUDA_H
#define NVPV_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int CUresult;
typedef int CUdevice;
typedef int CUdevice_attribute;
typedef unsigned long long CUdeviceptr;
typedef struct nvpv_ctx_s  *CUcontext;
typedef struct nvpv_mod_s  *CUmodule;
typedef struct nvpv_func_s *CUfunction;
typedef struct nvpv_strm_s *CUstream;

#define CUDA_SUCCESS                 0
#define CUDA_ERROR_INVALID_VALUE     1
#define CUDA_ERROR_OUT_OF_MEMORY     2
#define CUDA_ERROR_NOT_INITIALIZED   3
#define CUDA_ERROR_NO_DEVICE         100
#define CUDA_ERROR_INVALID_DEVICE    101
#define CUDA_ERROR_INVALID_CONTEXT   201
#define CUDA_ERROR_INVALID_HANDLE    400
#define CUDA_ERROR_NOT_SUPPORTED     801
#define CUDA_ERROR_UNKNOWN           999

#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT        16
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR    75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR    76

CUresult cuInit(unsigned int flags);
CUresult cuDriverGetVersion(int *version);
CUresult cuGetErrorName(CUresult error, const char **pstr);
CUresult cuDeviceGetCount(int *count);
CUresult cuDeviceGet(CUdevice *dev, int ordinal);
CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev);
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUresult cuCtxDestroy(CUcontext ctx);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxGetCurrent(CUcontext *pctx);
CUresult cuCtxSynchronize(void);
CUresult cuMemGetInfo(size_t *free_bytes, size_t *total_bytes);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleUnload(CUmodule module);
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
CUresult cuMemFree(CUdeviceptr dptr);
CUresult cuMemcpyHtoD(CUdeviceptr dst, const void *src, size_t bytes);
CUresult cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t bytes);
CUresult cuLaunchKernel(CUfunction f,
			unsigned int gx, unsigned int gy, unsigned int gz,
			unsigned int bx, unsigned int by, unsigned int bz,
			unsigned int shared_mem_bytes, CUstream stream,
			void **kernel_params, void **extra);

#ifdef __cplusplus
}
#endif
#endif /* NVPV_CUDA_H */
