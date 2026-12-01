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
#include <coreinit/cache.h>
#include <coreinit/core.h>
#include <coreinit/interrupts.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>

static uint8_t *g_codegenBase = nullptr;
static uint32_t g_codegenSize = 0;
static uint32_t g_codegenUsed = 0;
static bool g_codegenQueried = false;
// 0: none works, 1: OSCodegenCopy, 2: switch the area to RW, memcpy, switch back.
static int g_codegenMethod = 0;
static char g_codegenReport[512];

static bool CopyBySwitching(void *dst, const void *src, size_t size) {
	// The mode may be per core: don't let the thread move to another core in the middle.
	int irq = OSDisableInterrupts();
	bool ok = false;
	if (OSSwitchSecCodeGenMode(CODEGEN_RW_)) {
		memcpy(dst, src, size);
		DCFlushRange(dst, size);
		ok = OSSwitchSecCodeGenMode(CODEGEN_R_X) != FALSE;
	}
	OSRestoreInterrupts(irq);
	return ok;
}

static void QueryCodegen() {
	if (g_codegenQueried)
		return;
	g_codegenQueried = true;
	void *addr = nullptr;
	uint32_t size = 0;
	OSGetCodegenVirtAddrRange(&addr, &size);
	g_codegenBase = (uint8_t *)addr;
	g_codegenSize = addr ? size : 0;

	bool copyOk = false, switchOk = false;
	if (g_codegenSize >= 4096) {
		// Try both ways of writing it, at the end of the area, and read it back.
		uint32_t *probe = (uint32_t *)(g_codegenBase + g_codegenSize - 8);
		static uint32_t pattern[2] __attribute__((aligned(32))) = { 0x38600000 | 42, 0x4E800020 };  // li r3,42; blr
		copyOk = OSCodegenCopy(probe, pattern, sizeof(pattern)) && probe[0] == pattern[0];
		if (!copyOk) {
			pattern[0] = 0x38600000 | 43;
			switchOk = CopyBySwitching(probe, pattern, sizeof(pattern)) && probe[0] == pattern[0];
		}
		g_codegenMethod = copyOk ? 1 : (switchOk ? 2 : 0);
	}

	snprintf(g_codegenReport, sizeof(g_codegenReport),
		"Wii U codegen area: %p, %u bytes; codegen core %u, this core %u; mode %u, sec mode %u; OSCodegenCopy %s, switch mode %s",
		addr, size, OSGetCodegenCore(), OSGetCoreId(), OSGetCodegenMode(), OSGetSecCodeGenMode(),
		copyOk ? "ok" : "failed", copyOk ? "not tried" : (switchOk ? "ok" : "failed"));
	NOTICE_LOG(Log::JIT, "%s", g_codegenReport);
}

void WiiUCodegenPinThread() {
	// Keep the thread that writes and runs the JIT code on the codegen core.
	const uint32_t core = OSGetCodegenCore();
	const uint32_t before = OSGetCoreId();
	if (core <= 2) {
		OSSetThreadAffinity(OSGetCurrentThread(), (OSThreadAttributes)(1 << core));
		// The affinity only applies once the thread is rescheduled, and a yield doesn't always do that
		// (at boot the loader thread stayed on core 0, and the codegen copy then hung). Sleep until it moved.
		for (int i = 0; i < 200 && OSGetCoreId() != core; i++) {
			OSYieldThread();
			if (OSGetCoreId() != core)
				OSSleepTicks(OSMicrosecondsToTicks(500));
		}
	}
	NOTICE_LOG(Log::JIT, "JIT thread pinned to core %u (was on %u, now on %u)", core, before, OSGetCoreId());
}

void WiiUCodegenLogReport() {
	QueryCodegen();
	NOTICE_LOG(Log::JIT, "%s (now on core %u)", g_codegenReport, OSGetCoreId());
}

bool WiiUCodegenAvailable() {
	QueryCodegen();
	// Enough for a useful code space, and a way to write it.
	return g_codegenSize >= 2 * 1024 * 1024 && g_codegenMethod != 0;
}

size_t WiiUCodegenFreeSize() {
	QueryCodegen();
	return g_codegenSize - g_codegenUsed;
}

bool WiiUCodegenCopy(void *dst, const void *src, size_t size) {
	// The codegen area can only be switched to writable on its core: anywhere else the copy hangs.
	if (OSGetCoreId() != OSGetCodegenCore())
		WiiUCodegenPinThread();
	if (OSGetCoreId() != OSGetCodegenCore()) {
		ERROR_LOG(Log::JIT, "Codegen copy: can't get onto the codegen core %u (on %u)", OSGetCodegenCore(), OSGetCoreId());
		return false;
	}
	static int failures = 0;
	static int logged = 0;
	const bool log = logged++ < 3;
	if (log)
		NOTICE_LOG(Log::JIT, "Codegen copy %u bytes to %p from %p, core %u, thread %p", (uint32_t)size, dst, src, OSGetCoreId(), (void *)OSGetCurrentThread());
	bool ok = g_codegenMethod == 2 ? CopyBySwitching(dst, src, size) : OSCodegenCopy(dst, (void *)src, size) != FALSE;
	if (!ok && failures++ < 10) {
		ERROR_LOG(Log::JIT, "Codegen copy (method %d) to %p, %u bytes failed, on core %u", g_codegenMethod, dst, (uint32_t)size, OSGetCoreId());
	}
	if (log)
		NOTICE_LOG(Log::JIT, "Codegen copy done (%s)", ok ? "ok" : "failed");
	return ok;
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
