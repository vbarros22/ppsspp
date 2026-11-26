// Copyright (C) 2003 Dolphin Project.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2.0 or later versions.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License 2.0 for more details.

// A copy of the GPL 2.0 should have been included with the program.
// If not, see http://www.gnu.org/licenses/

// Official SVN repository and contact information can be found at
// http://code.google.com/p/dolphin-emu/

#include "ppsspp_config.h"

// Also used on the Wii U: plain heap allocations, no executable memory.
#if PPSSPP_PLATFORM(SWITCH) || PPSSPP_PLATFORM(WIIU)
#include <cstring>
#include <cstdlib>

#include "Common/CommonTypes.h"
#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Common/StringUtils.h"
#include "Common/SysError.h"

#include <errno.h>
#include <stdio.h>

#include <malloc.h> // memalign

#define MEM_PAGE_SIZE (0x1000)
#define MEM_PAGE_MASK ((MEM_PAGE_SIZE)-1)
#define ppsspp_round_page(x) ((((uintptr_t)(x)) + MEM_PAGE_MASK) & ~(MEM_PAGE_MASK))

#if PPSSPP_PLATFORM(WIIU)
#include <coreinit/codegen.h>

static uint8_t *g_codegenBase = nullptr;
static uint32_t g_codegenSize = 0;
static uint32_t g_codegenUsed = 0;
static bool g_codegenQueried = false;

static void QueryCodegen() {
	if (g_codegenQueried)
		return;
	g_codegenQueried = true;
	void *addr = nullptr;
	uint32_t size = 0;
	OSGetCodegenVirtAddrRange(&addr, &size);
	g_codegenBase = (uint8_t *)addr;
	g_codegenSize = addr ? size : 0;
	NOTICE_LOG(Log::JIT, "Wii U codegen area: %p, %u bytes (core %u, mode %u, sec mode %u)", addr, size,
		OSGetCodegenCore(), OSGetCodegenMode(), OSGetSecCodeGenMode());
}

bool WiiUCodegenAvailable() {
	QueryCodegen();
	// Enough for a useful code space.
	return g_codegenSize >= 2 * 1024 * 1024;
}

size_t WiiUCodegenFreeSize() {
	QueryCodegen();
	return g_codegenSize - g_codegenUsed;
}

bool WiiUCodegenCopy(void *dst, const void *src, size_t size) {
	static int failures = 0;
	BOOL ok = OSCodegenCopy(dst, (void *)src, size);
	if (!ok && failures++ < 10) {
		ERROR_LOG(Log::JIT, "OSCodegenCopy(%p, %p, %u) failed", dst, src, (uint32_t)size);
	}
	return ok != FALSE;
}

// Hands out the codegen area. There's only one JIT, so this doesn't need to free anything.
void *AllocateExecutableMemory(size_t size) {
	QueryCodegen();
	size = ppsspp_round_page(size);
	if (g_codegenUsed + size > g_codegenSize) {
		// Take what's left if it's still a reasonable amount.
		ERROR_LOG(Log::JIT, "Codegen area too small: want %u, have %u", (uint32_t)size, g_codegenSize - g_codegenUsed);
		return nullptr;
	}
	void *ptr = g_codegenBase + g_codegenUsed;
	g_codegenUsed += (uint32_t)size;
	return ptr;
}
#else
// On Switch we dont support allocating executable memory here
// See CodeBlock.h
void *AllocateExecutableMemory(size_t size) {
	return nullptr;
}
#endif

void *AllocateMemoryPages(size_t size, uint32_t memProtFlags) {
	void* ptr = nullptr;
	size = ppsspp_round_page(size);
	ptr = memalign(MEM_PAGE_SIZE, size);
	return ptr;
}

// No lazy commit here, the whole reservation is backed (and zeroed) up front.
void *ReserveMemoryPages(size_t size) {
	size = ppsspp_round_page(size);
	void *ptr = memalign(MEM_PAGE_SIZE, size);
	if (ptr) {
		memset(ptr, 0, size);
	}
	return ptr;
}

bool CommitMemoryPages(void *ptr, size_t size) {
	return true;
}

void *AllocateAlignedMemory(size_t size, size_t alignment) {
	void* ptr = memalign(alignment, size);

	_assert_msg_(ptr != nullptr, "Failed to allocate aligned memory of size %lu", size);
	return ptr;
}

void FreeMemoryPages(void *ptr, size_t size) {
	if (!ptr)
		return;

	free(ptr);
	return;
}

void FreeExecutableMemory(void *ptr, size_t size) {
#if PPSSPP_PLATFORM(WIIU)
	// Only the last allocation can be given back, which is the JIT's when it's recreated.
	if (ptr && (uint8_t *)ptr + ppsspp_round_page(size) == g_codegenBase + g_codegenUsed)
		g_codegenUsed -= (uint32_t)ppsspp_round_page(size);
#endif
	return; // Not supported on Switch
}

void FreeAlignedMemory(void* ptr) {
	if (!ptr)
		return;
		
	free(ptr);
}

bool PlatformIsWXExclusive() {
	return false; // Switch technically is W^X but we use dual mappings instead of reprotecting the pages to allow a W and X mapping
}

bool ProtectMemoryPages(const void* ptr, size_t size, uint32_t memProtFlags) {
	return true;
}

int GetMemoryProtectPageSize() {
	return MEM_PAGE_SIZE;
}
#endif // PPSSPP_PLATFORM(SWITCH)
