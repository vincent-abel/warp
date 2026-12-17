// SPDX-License-Identifier: GPL-3.0-only
/*
 * gen_alloc_table.c - part of the ABI generator, separate translation unit.
 *
 * RM sizes allocation parameters from its own class table (resource_list.h:
 * class -> RS_REQUIRED(type) / RS_OPTIONAL(type) / RS_NONE), and ignores
 * the paramsSize passed by userspace. This compiles that very table to print
 * { class, sizeof(type), required }.
 *
 * Built with -w: g_allclasses.h and the class headers define the same class
 * ids with different spellings of the same value.
 */
#include <stdio.h>
#include <stddef.h>

#include "nvtypes.h"
#include "nvos.h"
#include "g_allclasses.h"
#include "resource_list_required_includes.h"
#include "alloc_inc.h"            /* generated: headers of the alloc parameter types */

void print_alloc_table(void);

void print_alloc_table(void)
{
	/* OS event objects: NV0005_ALLOC_PARAMETERS.data carries an fd (the one
	 * registered with NV_ESC_ALLOC_OS_EVENT), not a pointer. */
	printf("#define %-52s 0x%x\n", "NVPV_NV01_EVENT_OS_EVENT", (unsigned)NV01_EVENT_OS_EVENT);
	printf("#define %-52s %zu\n\n", "NVPV_OFF_NV0005_ALLOC_PARAMETERS_data",
	       offsetof(NV0005_ALLOC_PARAMETERS, data));
	printf("struct nvpv_alloc_desc {\n"
	       "\tunsigned int cls, size, required;\n"
	       "};\n\n"
	       "static const struct nvpv_alloc_desc nvpv_alloc_table[] = {\n");
#define RS_REQUIRED(T) sizeof(T), 1
#define RS_OPTIONAL(T) sizeof(T), 0
#define RS_NONE        0, 0
#define RS_ENTRY(ext, intl, multi, parents, ...) NVPV_RS_ENTRY_(#ext, ext, __VA_ARGS__)
#define NVPV_RS_ENTRY_(name, ext, sz, req, ...)                                \
	printf("\t{ 0x%08x, %5zu, %d }, /* %s */\n", (unsigned)(ext), (size_t)(sz), \
	       req, name);
#include "resource_list.h"
	printf("};\n\n");
}
