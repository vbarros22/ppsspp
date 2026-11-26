// Copyright (c) 2026- PPSSPP Project.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2.0 or later versions.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License 2.0 for more details.

// A copy of the GPL 2.0 should have been included with the program.
// If not, see http://www.gnu.org/licenses/

#include "ppsspp_config.h"

#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Common/PpcEmitter.h"

#if PPSSPP_PLATFORM(WIIU)
#include <coreinit/cache.h>
#endif

namespace PpcGen {

void PpcEmitter::SetCodePointer(const u8 *ptr, u8 *writePtr) {
	code_ = ptr;
	writable_ = writePtr;
	lastCacheFlushEnd_ = ptr;
}

void PpcEmitter::ReserveCodeSpace(u32 bytes) {
	_assert_msg_((bytes & 3) == 0, "Must reserve whole instructions");
	for (u32 i = 0; i < bytes / 4; ++i)
		TRAP();
}

const u8 *PpcEmitter::AlignCode16() {
	while (((uintptr_t)code_ & 15) != 0)
		NOP();
	return code_;
}

const u8 *PpcEmitter::AlignCodePage() {
	const int page = GetMemoryProtectPageSize();
	while (((uintptr_t)code_ & (page - 1)) != 0)
		TRAP();
	return code_;
}

void PpcEmitter::FlushIcache() {
	FlushIcacheSection(lastCacheFlushEnd_, code_);
	lastCacheFlushEnd_ = code_;
}

void PpcEmitter::FlushIcacheSection(const u8 *start, const u8 *end) {
	if (end <= start)
		return;
#if PPSSPP_PLATFORM(WIIU)
	const uint32_t size = (uint32_t)(end - start);
	const ptrdiff_t writableOffset = writable_ - code_;
	if (writableOffset != 0) {
		// The codegen area isn't writable: the code was built in a shadow copy, which the kernel
		// copies over (leaving the area executable).
		WiiUCodegenCopy((void *)start, (const void *)(start + writableOffset), size);
	} else {
		// The code is written through the data cache: store it out, then drop stale instructions.
		DCFlushRange((void *)start, size);
	}
	ICInvalidateRange((void *)start, size);
#endif
}

void PpcEmitter::MOVI2R(PpcReg rd, u32 imm) {
	const s32 simm = (s32)imm;
	if (simm >= -32768 && simm <= 32767) {
		LI(rd, (s16)simm);
		return;
	}
	LIS(rd, (s16)(imm >> 16));
	if (imm & 0xFFFF)
		ORI(rd, rd, (u16)(imm & 0xFFFF));
}

void PpcEmitter::ADDI32(PpcReg rd, PpcReg ra, s32 imm) {
	if (imm >= -32768 && imm <= 32767) {
		if (imm != 0 || rd != ra)
			ADDI(rd, ra, (s16)imm);
		return;
	}
	// addi sign-extends its low half, so round the high half up to make up for it.
	s16 lo = (s16)(imm & 0xFFFF);
	s16 hi = (s16)((imm - lo) >> 16);
	ADDIS(rd, ra, hi);
	if (lo != 0)
		ADDI(rd, rd, lo);
}

bool PpcEmitter::BInRange(const void *dst) const {
	const intptr_t d = (intptr_t)dst - (intptr_t)code_;
	return d >= -0x2000000 && d < 0x2000000;
}

bool PpcEmitter::BCInRange(const void *dst) const {
	const intptr_t d = (intptr_t)dst - (intptr_t)code_;
	return d >= -0x8000 && d < 0x8000;
}

FixupBranch PpcEmitter::B() {
	FixupBranch f;
	f.ptr = writable_;
	f.conditional = false;
	Write32(18u << 26);
	return f;
}

FixupBranch PpcEmitter::BC(Cond c) {
	FixupBranch f;
	f.ptr = writable_;
	f.conditional = true;
	Write32(BCBits(c));
	return f;
}

void PpcEmitter::SetJumpTarget(const FixupBranch &branch) {
	SetJumpTarget(branch, code_);
}

void PpcEmitter::SetJumpTarget(const FixupBranch &branch, const void *dst) {
	const u8 *branchCode = code_ - (writable_ - branch.ptr);
	const intptr_t d = (intptr_t)dst - (intptr_t)branchCode;
	u32 inst;
	memcpy(&inst, branch.ptr, 4);
	if (branch.conditional) {
		_assert_msg_(d >= -0x8000 && d < 0x8000, "bc out of range: %d", (int)d);
		inst |= (u32)d & 0xFFFC;
	} else {
		_assert_msg_(d >= -0x2000000 && d < 0x2000000, "b out of range: %d", (int)d);
		inst |= (u32)d & 0x03FFFFFC;
	}
	memcpy(branch.ptr, &inst, 4);
}

void PpcEmitter::B(const void *dst) {
	const intptr_t d = (intptr_t)dst - (intptr_t)code_;
	_assert_msg_(BInRange(dst), "b out of range");
	Write32((18u << 26) | ((u32)d & 0x03FFFFFC));
}

void PpcEmitter::BL(const void *dst) {
	const intptr_t d = (intptr_t)dst - (intptr_t)code_;
	_assert_msg_(BInRange(dst), "bl out of range");
	Write32((18u << 26) | ((u32)d & 0x03FFFFFC) | 1);
}

void PpcEmitter::BC(Cond c, const void *dst) {
	if (BCInRange(dst)) {
		const intptr_t d = (intptr_t)dst - (intptr_t)code_;
		Write32(BCBits(c) | ((u32)d & 0xFFFC));
	} else {
		Cond inv = c;
		inv.ifTrue = !c.ifTrue;
		FixupBranch skip = BC(inv);
		B(dst);
		SetJumpTarget(skip);
	}
}

void PpcEmitter::QuickCallFunction(const void *func, PpcReg scratch) {
	if (BInRange(func)) {
		BL(func);
	} else {
		MOVI2R(scratch, (u32)(uintptr_t)func);
		MTCTR(scratch);
		BCTRL();
	}
}

void PpcEmitter::QuickJ(const void *dst, PpcReg scratch) {
	if (BInRange(dst)) {
		B(dst);
	} else {
		MOVI2R(scratch, (u32)(uintptr_t)dst);
		MTCTR(scratch);
		BCTR();
	}
}

void PpcCodeBlock::PoisonMemory(int offset, int end) {
	// The writable view, which might be the same.
	const ptrdiff_t writable = writable_ - code_;
	u32 *ptr = (u32 *)(region + offset + writable);
	u32 *maxptr = (u32 *)(region + end + writable);
	// trap: an unconditional trap word.
	while (ptr < maxptr)
		*ptr++ = 0x7FE00008;
}

}  // namespace PpcGen
