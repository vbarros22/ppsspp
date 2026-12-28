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

#ifdef __SWITCH2__
// Before CommonTypes.h, which defines u64 as _u64 and undefines BIT after
// it includes switch.h: kaihen.h's inline functions use both.
#include <switch.h>
#include <kaihen.h>
#endif

#include "Common/CommonTypes.h"
#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Common/StringUtils.h"
#include "Common/SysError.h"

#include <errno.h>
#include <stdio.h>

#include <malloc.h> // memalign

#ifdef __SWITCH2__
#include <algorithm>
#include <mutex>
#include <vector>
#include "Common/CodeBlock.h"
#endif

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

// Returns -1 if the thread isn't on the codegen core (where the switch works: elsewhere it hangs), else
// whether it worked.
static int CopyBySwitchingHere(void *dst, const void *src, size_t size) {
	// With interrupts off, the thread can't be switched out in the middle: the switched mode doesn't survive
	// that (with them on, the copy hit a write-protected page at startup on the 2.0 merge).
	const OSTime start = OSGetSystemTime();
	int irq = OSDisableInterrupts();
	int result = -1;
	if (OSGetCoreId() == OSGetCodegenCore()) {
		result = 0;
		if (OSSwitchSecCodeGenMode(CODEGEN_RW_)) {
			memcpy(dst, src, size);
			DCFlushRange(dst, size);
			result = OSSwitchSecCodeGenMode(CODEGEN_R_X) != FALSE ? 1 : 0;
		}
	}
	OSRestoreInterrupts(irq);
	const OSTime took = OSGetSystemTime() - start;
	static int slowLogged = 0;
	if (took > (OSTime)OSMillisecondsToTicks(2) && slowLogged++ < 20)
		WARN_LOG(Log::JIT, "Codegen copy of %u bytes took %.2f ms", (uint32_t)size, (double)OSTicksToMicroseconds(took) / 1000.0);
	return result;
}

struct CodegenCopyJob {
	void *dst;
	const void *src;
	size_t size;
	int result;
};

static int CodegenCopyThread(int argc, void *argv) {
	CodegenCopyJob *job = (CodegenCopyJob *)argv;
	job->result = CopyBySwitchingHere(job->dst, job->src, job->size);
	return 0;
}

// Threads don't reliably stay where their affinity says (the loader thread kept moving between cores at
// boot), so off the codegen core, the copy runs on a short-lived thread that can only run there.
static bool CopyBySwitching(void *dst, const void *src, size_t size) {
	int result = CopyBySwitchingHere(dst, src, size);
	if (result >= 0)
		return result != 0;
	static int logged = 0;
	if (logged++ < 3)
		NOTICE_LOG(Log::JIT, "Codegen copy from core %u: running it on a thread on core %u", OSGetCoreId(), OSGetCodegenCore());
	const uint32_t core = OSGetCodegenCore();
	const uint32_t stackSize = 16 * 1024;
	OSThread *thread = (OSThread *)memalign(16, sizeof(OSThread));
	uint8_t *stack = (uint8_t *)memalign(16, stackSize);
	if (!thread || !stack) {
		free(thread);
		free(stack);
		return false;
	}
	memset(thread, 0, sizeof(OSThread));
	CodegenCopyJob job{ dst, src, size, -1 };
	bool ok = false;
	if (OSCreateThread(thread, &CodegenCopyThread, 0, &job, stack + stackSize, stackSize,
			OSGetThreadPriority(OSGetCurrentThread()), (OSThreadAttributes)(1 << core))) {
		OSResumeThread(thread);
		int unused = 0;
		OSJoinThread(thread, &unused);
		ok = job.result == 1;
	}
	free(stack);
	free(thread);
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

#ifdef __SWITCH2__
static std::mutex jitLock;
static std::vector<Jit *> jits;

Result Switch2JitCreate(Jit *jit, size_t size) {
	Result rc = jitCreate(jit, size);
	if (R_FAILED(rc))
		return rc;
	// Code is patched while the rest of it stays mapped (and may be running): that takes a writable
	// view apart from the running one, which the unmap-write-map kind of JIT doesn't have.
	if (jit->type != JitType_CodeMemory && jit->rw_addr == jit->src_addr) {
		jitClose(jit);
		return MAKERESULT(Module_Libnx, LibnxError_JitUnavailable);
	}
	std::lock_guard<std::mutex> guard(jitLock);
	jits.push_back(jit);
	return rc;
}

void Switch2JitClose(Jit *jit) {
	{
		std::lock_guard<std::mutex> guard(jitLock);
		jits.erase(std::remove(jits.begin(), jits.end(), jit), jits.end());
	}
	jitClose(jit);
}

// start and end are addresses of the executable view.
void Switch2JitPublish(const u8 *start, const u8 *end) {
	if (end <= start)
		return;
	std::lock_guard<std::mutex> guard(jitLock);
	for (Jit *jit : jits) {
		const u8 *rx = (const u8 *)jit->rx_addr;
		if (start < rx || start >= rx + jit->size)
			continue;
		const size_t offset = start - rx;
		const size_t size = end - start;
		u8 *written = (u8 *)jit->rw_addr + offset;
		if (jit->type == JitType_CodeMemory) {
			armDCacheFlush(written, size);
		} else {
			const Result rc = kaihenPublishJitAlias(jit, offset, written, size);
			// What would run next isn't the code that was compiled.
			_assert_msg_(R_SUCCEEDED(rc), "Publishing JIT code failed: %08x", (unsigned)rc);
		}
		return;
	}
}

bool Switch2JitAvailable() {
	static const bool available = [] {
		Jit jit{};
		if (R_FAILED(Switch2JitCreate(&jit, 0x1000)))
			return false;
		Switch2JitClose(&jit);
		return true;
	}();
	return available;
}
#endif

int GetMemoryProtectPageSize() {
	return MEM_PAGE_SIZE;
}
#endif // PPSSPP_PLATFORM(SWITCH)
