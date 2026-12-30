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
// #define PPC_JIT_VERIFY 1
// #define PPC_JIT_VERIFY_ONLY_NEW 1  // Diagnostic: check each native IR instruction against the interpreter.

#if PPSSPP_ARCH(POWERPC)

#include <cstddef>
#include <algorithm>

#include "Common/Log.h"
#include "Common/MemoryUtil.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/MemMap.h"
#include "Core/MIPS/MIPS.h"
#include "Core/MIPS/IR/IRInterpreter.h"
#include "Core/MIPS/PPC/PpcJit.h"

namespace MIPSComp {

using namespace PpcGen;

// Fixed registers, all callee-saved so C calls keep them.
static constexpr PpcReg CTXREG = R31;
static constexpr PpcReg MEMBASEREG = R30;
static constexpr PpcReg JITBASEREG = R29;
static constexpr PpcReg DOWNCOUNTREG = R28;
// Volatile, free between ops. SCRATCH1/2 are also the first two argument registers.
static constexpr PpcReg SCRATCH1 = R3;
static constexpr PpcReg SCRATCH2 = R4;
static constexpr PpcReg SCRATCH3 = R5;
static constexpr PpcReg SCRATCH4 = R6;

// The code space is well under 32MB, so a jump within it is always a single b.
static constexpr int MIN_BLOCK_EXIT_LEN = 4;
// Room for the li/lis+ori of a PC and a b, which is what InvalidateBlock writes.
static constexpr int MIN_BLOCK_NORMAL_LEN = 12;

// Stack frame of the dispatcher: back chain, LR save word for callees, r14-r31.
static constexpr int SAVED_GPRS = 32 - 14;
static constexpr int FRAME_SIZE = (8 + SAVED_GPRS * 4 + 15) & ~15;

static_assert(offsetof(MIPSState, downcount) < 0x8000, "downcount must be reachable by d-form");
static_assert(offsetof(MIPSState, pc) < 0x8000, "pc must be reachable by d-form");
static_assert((u32)Memory::BLOCK_SHADOW_ENTRY_MASK == 0x0FFFFFFC, "expected 32-bit block shadow mask");
static_assert((u32)Memory::MEMVIEW32_MASK == 0x0FFFFFFF, "expected 32-bit memory mask");

static inline s16 GPROffset(IRReg reg) {
	return (s16)(offsetof(MIPSState, r) + reg * 4);
}

static int NativeCodeSpaceSize() {
	int size = 8 * 1024 * 1024;
#if PPSSPP_PLATFORM(WIIU)
	// The codegen area's size comes from the title's cos.xml, and may be smaller.
	size = std::min(size, (int)(WiiUCodegenFreeSize() & ~0xFFF));
#endif
	return size;
}

PpcJitBackend::PpcJitBackend(JitOptions &jitopt) : jo(jitopt) {
	jo.enablePointerify = false;
	jo.optimizeForInterpreter = false;
	jo.useStaticAlloc = false;
	// A checked entry at the start of each block.
	jo.useBackJump = false;

	int size = NativeCodeSpaceSize();
	AllocCodeSpace(size);
	_assert_msg_(GetBasePtr() != nullptr, "PPC JIT: no executable memory");
	NOTICE_LOG(Log::JIT, "PPC JIT: code space %p (shadow %p), %d bytes", GetBasePtr(), GetWritablePtrFromCodePtr(GetBasePtr()), size);
}

PpcJitBackend::~PpcJitBackend() {
}

void PpcJitBackend::SaveDowncount() {
	STW(DOWNCOUNTREG, CTXREG, (s16)offsetof(MIPSState, downcount));
}

void PpcJitBackend::LoadDowncount() {
	LWZ(DOWNCOUNTREG, CTXREG, (s16)offsetof(MIPSState, downcount));
}

static constexpr PpcReg CACHE_BASE = R14;

static bool CacheableGPR(IRReg ir) {
	// Only registers nothing reaches except through LoadGPR/StoreGPR: the MIPS GPRs and the IR temps.
	// LO, HI, fpcond and the VFPU control registers are also read and written straight in MIPSState.
	return (ir >= 1 && ir < 32) || (ir >= IRTEMP_0 && ir <= IRTEMP_LR_SHIFT);
}

int PpcJitBackend::CachedHost(IRReg ir) const {
	for (int i = 0; i < NUM_CACHE_REGS; i++) {
		if (cache_[i].used && cache_[i].ir == ir)
			return i;
	}
	return -1;
}

void PpcJitBackend::MapOperands(const IRInst &inst) {
	opIndex_++;
	const IRMeta *m = GetIRMeta(inst.op);
	IRReg regs[3];
	bool load[3];
	int n = 0;
	// Whether the dest slot is read: stores keep their value there, and MovZ and friends may leave it.
	const bool destRead = (m->flags & (IRFLAG_SRC3 | IRFLAG_SRC3DST)) != 0 ||
		inst.op == IROp::OptAddConst || inst.op == IROp::OptAndConst || inst.op == IROp::OptOrConst;
	if (m->types[0] == 'G' && CacheableGPR(inst.dest)) {
		regs[n] = inst.dest;
		load[n++] = destRead;
	}
	if (m->types[0] != '\0' && m->types[1] == 'G' && CacheableGPR(inst.src1)) {
		regs[n] = inst.src1;
		load[n++] = true;
	}
	if (m->types[0] != '\0' && m->types[1] != '\0' && m->types[2] == 'G' && CacheableGPR(inst.src2)) {
		regs[n] = inst.src2;
		load[n++] = true;
	}

	// One entry per register: an op like AddConst sp, sp, -16 names sp as a write-only dest and as a
	// source, and it still has to be loaded.
	for (int i = 0; i < n; i++) {
		for (int j = i + 1; j < n; j++) {
			if (regs[j] == regs[i]) {
				load[i] = load[i] || load[j];
				regs[j] = regs[n - 1];
				load[j] = load[n - 1];
				n--;
				j--;
			}
		}
	}

	// Mark what's already mapped as in use by this op first, so nothing it needs is evicted.
	for (int i = 0; i < n; i++) {
		int h = CachedHost(regs[i]);
		if (h >= 0)
			cache_[h].lastUse = opIndex_;
	}
	for (int i = 0; i < n; i++) {
		int h = CachedHost(regs[i]);
		if (h >= 0) {
			continue;
		}
		// A free register, else the least recently used one, clean ones first.
		int best = -1;
		for (int j = 0; j < NUM_CACHE_REGS; j++) {
			if (!cache_[j].used) {
				best = j;
				break;
			}
		}
		if (best < 0) {
			for (int j = 0; j < NUM_CACHE_REGS; j++) {
				if (cache_[j].lastUse == opIndex_)
					continue;
				if (best < 0 || (!cache_[j].dirty && cache_[best].dirty) ||
					(cache_[j].dirty == cache_[best].dirty && cache_[j].lastUse < cache_[best].lastUse))
					best = j;
			}
			if (cache_[best].dirty)
				STW((PpcReg)(CACHE_BASE + best), CTXREG, GPROffset(cache_[best].ir));
		}
		cache_[best].used = true;
		cache_[best].ir = regs[i];
		cache_[best].dirty = false;
		cache_[best].lastUse = opIndex_;
		if (load[i])
			LWZ((PpcReg)(CACHE_BASE + best), CTXREG, GPROffset(regs[i]));
	}
}

void PpcJitBackend::WriteBackGPRs() {
	for (int i = 0; i < NUM_CACHE_REGS; i++) {
		if (cache_[i].used && cache_[i].dirty)
			STW((PpcReg)(CACHE_BASE + i), CTXREG, GPROffset(cache_[i].ir));
	}
}

void PpcJitBackend::FlushGPRs() {
	WriteBackGPRs();
	for (int i = 0; i < NUM_CACHE_REGS; i++)
		cache_[i].dirty = false;
}

void PpcJitBackend::DiscardGPRs() {
	for (int i = 0; i < NUM_CACHE_REGS; i++) {
		_dbg_assert_(!cache_[i].used || !cache_[i].dirty);
		cache_[i].used = false;
		cache_[i].dirty = false;
	}
}

void PpcJitBackend::LoadGPR(PpcReg r, IRReg ir) {
	if (ir == MIPS_REG_ZERO) {
		LI(r, 0);
		return;
	}
	int h = CachedHost(ir);
	if (h >= 0) {
		if (r != CACHE_BASE + h)
			MR(r, (PpcReg)(CACHE_BASE + h));
	} else {
		LWZ(r, CTXREG, GPROffset(ir));
	}
}

void PpcJitBackend::StoreGPR(PpcReg r, IRReg ir) {
	// Only ll can target $zero (for the llBit), and that goes through the interpreter.
	if (ir == MIPS_REG_ZERO)
		return;
	int h = CachedHost(ir);
	if (h >= 0) {
		if (r != CACHE_BASE + h)
			MR((PpcReg)(CACHE_BASE + h), r);
		cache_[h].dirty = true;
	} else {
		STW(r, CTXREG, GPROffset(ir));
	}
}

PpcReg PpcJitBackend::SrcGPR(IRReg ir, PpcReg scratch) {
	int h = ir == MIPS_REG_ZERO ? -1 : CachedHost(ir);
	if (h >= 0)
		return (PpcReg)(CACHE_BASE + h);
	LoadGPR(scratch, ir);
	return scratch;
}

PpcReg PpcJitBackend::DestGPR(IRReg ir, PpcReg scratch) {
	int h = ir == MIPS_REG_ZERO ? -1 : CachedHost(ir);
	if (h >= 0) {
		cache_[h].dirty = true;
		return (PpcReg)(CACHE_BASE + h);
	}
	return scratch;
}

void PpcJitBackend::FinishDest(PpcReg r, IRReg ir) {
	StoreGPR(r, ir);
}

void PpcJitBackend::GenerateFixedCode(MIPSState *mipsState) {
	const u8 *start = AlignCodePage();
	BeginWrite(GetMemoryProtectPageSize());

	NOTICE_LOG(Log::JIT, "PPC JIT: generating fixed code");
	hooks_.enterDispatcher = (IRNativeFuncNoArg)AlignCode16();

	// Prologue: a frame with LR saved in the caller's frame, as the ABI wants, and r14-r31.
	MFLR(R0);
	STWU(R_SP, R_SP, -FRAME_SIZE);
	STW(R0, R_SP, FRAME_SIZE + 4);
	STMW(R14, R_SP, 8);

	MOVI2R(MEMBASEREG, (u32)(uintptr_t)mipsState->space->base);
	MOVI2R(CTXREG, (u32)(uintptr_t)mipsState);
	MOVI2R(JITBASEREG, (u32)(uintptr_t)GetBasePtr());

	LoadDowncount();
	LWZ(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));

	outerLoopPCInR3_ = GetCodePtr();
	STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
	outerLoop_ = GetCodePtr();
	// Advance can change the downcount (or thread), so must save/restore around it.
	SaveDowncount();
	MR(R3, CTXREG);
	QuickCallFunction((const void *)&CoreTiming::Advance);
	LoadDowncount();

	dispatcherCheckCoreState_ = GetCodePtr();
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LWZ(SCRATCH1, SCRATCH2, 0);
	CMPWI(SCRATCH1, 0);
	FixupBranch badCoreState = BC(CondNE());

	// We just checked coreState, so go to advance if downcount is negative.
	CMPWI(DOWNCOUNTREG, 0);
	BC(CondLT(), outerLoop_);
	FixupBranch skipToRealDispatch = B();

	dispatcherPCInR3_ = GetCodePtr();
	STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));

	hooks_.dispatcher = GetCodePtr();
	CMPWI(DOWNCOUNTREG, 0);
	FixupBranch bail = BC(CondLT());
	SetJumpTarget(skipToRealDispatch);

	dispatcherNoCheck_ = GetCodePtr();
	LWZ(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
	// & BLOCK_SHADOW_ENTRY_MASK (0x0FFFFFFC).
	RLWINM(SCRATCH1, SCRATCH1, 0, 4, 29);
	MOVI2R(SCRATCH2, (u32)(uintptr_t)mipsState->space->blockShadow);
	hooks_.dispatchFetch = GetCodePtr();
	LWZX(SCRATCH1, SCRATCH2, SCRATCH1);
	// The entry is the block's offset into the code space, or 0 for none.
	CMPWI(SCRATCH1, 0);
	FixupBranch needsCompile = BC(CondEQ());
	ADD(SCRATCH1, JITBASEREG, SCRATCH1);
	MTCTR(SCRATCH1);
	BCTR();
	SetJumpTarget(needsCompile);

	// No block found, let's jit. A replacement hook's block shadow entry jumps here too.
	hooks_.blockShadowHook = GetCodePtr();
	MR(R3, CTXREG);
	QuickCallFunction((const void *)&MIPSComp::JitAt);
	// Dispatch again, through the coreState check: JitAt stops the core on a bad pc.
	B(dispatcherCheckCoreState_);

	SetJumpTarget(bail);
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LWZ(SCRATCH1, SCRATCH2, 0);
	CMPWI(SCRATCH1, 0);
	BC(CondEQ(), outerLoop_);

	const u8 *quitLoop = GetCodePtr();
	SetJumpTarget(badCoreState);
	SaveDowncount();
	LMW(R14, R_SP, 8);
	LWZ(R0, R_SP, FRAME_SIZE + 4);
	MTLR(R0);
	ADDI(R_SP, R_SP, FRAME_SIZE);
	BLR();

	hooks_.crashHandler = GetCodePtr();
	MOVI2R(SCRATCH2, (u32)(uintptr_t)&coreState);
	LI(SCRATCH1, (s16)CORE_RUNTIME_ERROR);
	STW(SCRATCH1, SCRATCH2, 0);
	B(quitLoop);

	// Let's spare the pre-generated code from unprotect-reprotect.
	AlignCodePage();
	jitStartOffset_ = (int)(GetCodePtr() - start);
	NOTICE_LOG(Log::JIT, "PPC JIT: fixed code emitted, copying %d bytes", jitStartOffset_);
	// Don't forget to zap the instruction cache! This must stay at the end of this function.
	FlushIcache();
	EndWrite();
	NOTICE_LOG(Log::JIT, "PPC JIT: fixed code ready, %d bytes", jitStartOffset_);
}

void PpcJitBackend::GetFixedCodeLabels(std::vector<IRNativeFixedCodeLabel> &labels) const {
	labels.push_back({ outerLoop_, "outerLoop", false });
	labels.push_back({ outerLoopPCInR3_, "outerLoopPCInR3", false });
	labels.push_back({ dispatcherCheckCoreState_, "dispatcherCheckCoreState", false });
	labels.push_back({ dispatcherPCInR3_, "dispatcherPCInR3", false });
	labels.push_back({ dispatcherNoCheck_, "dispatcherNoCheck", false });
}

#ifdef PPC_JIT_VERIFY
// Diagnostic: after each natively compiled IR instruction, run it again in the IR interpreter from the
// state before it, compare, log differences, and continue from the interpreter's result.
alignas(16) static u8 g_verifySnap[sizeof(MIPSState)];
alignas(16) static u8 g_verifyScratch[sizeof(MIPSState)];
static u32 g_verifyFails[256];

static void VerifySnapshot(MIPSState *mips) {
	memcpy(g_verifySnap, (const void *)mips, sizeof(MIPSState));
}

static int VerifyRegIndex(char type, int reg) {
	switch (type) {
	case 'G': return reg;
	case 'F': case 'V': case '2': return 32 + reg;
	default: return -1;
	}
}

static void VerifyCheck(u32 hi, u32 lo, MIPSState *mips) {
	u64 value = ((u64)hi << 32) | lo;
	IRInst inst[2]{};
	memcpy(&inst[0], &value, sizeof(value));
	inst[1].op = IROp::ExitToPC;
	MIPSState *scratch = (MIPSState *)g_verifyScratch;
	memcpy(g_verifyScratch, g_verifySnap, sizeof(MIPSState));
	IRInterpret(scratch, &inst[0]);
	u32 *want = (u32 *)&scratch->r[0];
	u32 *got = (u32 *)&mips->r[0];
	int first = -1, count = 0;
	for (int i = 0; i < 256; i++) {
		if (i == 241)  // pc
			continue;
		if (want[i] != got[i]) {
			if (first < 0)
				first = i;
			count++;
		}
	}
	if (count == 0)
		return;
	u32 &fails = g_verifyFails[(u8)inst[0].op];
	if (fails++ < 6) {
		char dis[128];
		DisassembleIR(dis, sizeof(dis), inst[0]);
		const u32 *before = (const u32 *)&((const MIPSState *)g_verifySnap)->r[0];
		const IRMeta *meta = GetIRMeta(inst[0].op);
		char ins[160] = "";
		int pos = 0;
		const u8 srcs[3] = { inst[0].src1, inst[0].src2, inst[0].src3 };
		for (int k = 0; k < 3; k++) {
			int idx = VerifyRegIndex(meta->types[k + 1], srcs[k]);
			if (idx >= 0 && idx < 256) {
				int lanes = meta->types[k + 1] == 'V' ? 4 : 1;
				for (int l = 0; l < lanes && idx + l < 256 && pos < 140; l++)
					pos += snprintf(ins + pos, sizeof(ins) - pos, " %08x", before[idx + l]);
				pos += snprintf(ins + pos, sizeof(ins) - pos, " |");
			}
		}
		ERROR_LOG(Log::JIT, "JIT verify: %s: %d words differ, first r[%d] native %08x interp %08x (next: %08x/%08x) inputs:%s",
			dis, count, first, got[first], want[first], first + 1 < 256 ? got[first + 1] : 0, first + 1 < 256 ? want[first + 1] : 0, ins);
	}
	// Carry on as the interpreter would.
	memcpy(got, want, 256 * 4);
	mips->pc = ((const MIPSState *)g_verifySnap)->pc;
}

static bool VerifyWanted(const IRInst &inst) {
	const IRMeta *meta = GetIRMeta(inst.op);
	if (!meta || (meta->flags & (IRFLAG_EXIT | IRFLAG_BARRIER)) != 0)
		return false;
#ifdef PPC_JIT_VERIFY_ONLY_NEW
	// Only the ops being checked, so the game stays playable.
	switch (inst.op) {
	case IROp::FSign: case IROp::FCmpVfpuBit: case IROp::FCmovVfpuCC: case IROp::FSin: case IROp::FCos:
	case IROp::FRSqrt: case IROp::FRecip: case IROp::FAsin: case IROp::FVSqrt: case IROp::FExp2: case IROp::FLog2:
	case IROp::FSat0_1: case IROp::FSatMinus1_1: case IROp::FMin: case IROp::FMax:
		return true;
	default:
		return false;
	}
#endif
	switch (inst.op) {
	case IROp::Downcount: case IROp::SetPC: case IROp::SetPCConst: case IROp::Interpret:
	case IROp::Store8: case IROp::Store16: case IROp::Store32: case IROp::StoreFloat: case IROp::StoreVec4:
	case IROp::Store32Left: case IROp::Store32Right: case IROp::Store32Conditional:
		return false;
	default:
		return true;
	}
}
#endif

void PpcJitBackend::CompileInst(const IRInst &inst) {
	MapOperands(inst);
#ifdef PPC_JIT_VERIFY
	const bool verify = VerifyWanted(inst);
	if (verify) {
		FlushGPRs();
		MR(R3, CTXREG);
		QuickCallFunction((const void *)&VerifySnapshot);
	}
	lastGeneric_ = false;
	CompileIRInst(inst);
	if (verify && !lastGeneric_) {
		FlushGPRs();
		uint64_t value;
		memcpy(&value, &inst, sizeof(value));
		MOVI2R(R3, (u32)(value >> 32));
		MOVI2R(R4, (u32)value);
		MR(R5, CTXREG);
		QuickCallFunction((const void *)&VerifyCheck);
	}
#else
	CompileIRInst(inst);
#endif
}

static void NoBlockExits() {
	_assert_msg_(false, "Never exited block, invalid IR?");
}

bool PpcJitBackend::CompileBlock(int block_num, u32 startPC, const IRInst *instructions, int count) {
	if (GetSpaceLeft() < 0x1000)
		return false;

	size_t sizeEstimate = 64;
	for (int i = 0; i < count; ++i)
		sizeEstimate += 64;
#ifdef PPC_JIT_VERIFY
	sizeEstimate += count * 64;
#endif
	BeginWrite(std::min(GetSpaceLeft(), sizeEstimate));

	bool wroteCheckedOffset = false;
	if (jo.enableBlocklink && !jo.useBackJump) {
		SetBlockCheckedOffset(block_num, (int)GetOffset(GetCodePointer()));
		wroteCheckedOffset = true;

		CMPWI(DOWNCOUNTREG, 0);
		FixupBranch normalEntry = BC(CondGE());
		MOVI2R(SCRATCH1, startPC);
		QuickJ(outerLoopPCInR3_);
		SetJumpTarget(normalEntry);
	}

	const u8 *blockStart = GetCodePointer();
	SetBlockEntry(block_num, startPC, (int)GetOffset(blockStart));
	for (int i = 0; i < NUM_CACHE_REGS; i++)
		cache_[i] = CachedGPR{};
	opIndex_ = 0;
	compilingBlockNum_ = block_num;

	std::vector<const u8 *> &addresses = irAddresses_;
	addresses.clear();
	for (int i = 0; i < count; ++i) {
		addresses.push_back(GetCodePtr());
		CompileInst(instructions[i]);

		// Safety check, in case we get a bunch of really large jit ops without a lot of branching.
		if (GetSpaceLeft() < 0x1000) {
			compilingBlockNum_ = -1;
			EndWrite();
			return false;
		}
	}

	if (DebugStatsEnabled()) {
		QuickCallFunction((const void *)&NoBlockExits);
		QuickJ(hooks_.crashHandler);
	}

	int len = (int)GetOffset(GetCodePointer()) - GetBlockEntry(block_num);
	if (len < MIN_BLOCK_NORMAL_LEN) {
		// We need room to invalidate blocks with.
		ReserveCodeSpace(MIN_BLOCK_NORMAL_LEN - len);
	}

	if (!wroteCheckedOffset) {
		// Always record this, even if block link disabled - it's used for size calc.
		SetBlockCheckedOffset(block_num, (int)GetOffset(GetCodePointer()));
	}

	RecordIRAddresses(block_num, addresses);

	if (logBlocks_ > 0) {
		--logBlocks_;
		INFO_LOG(Log::JIT, "=============== PPC (%08x, %d bytes) ===============", startPC, len);
	}

	EndWrite();
	FlushIcache();
	compilingBlockNum_ = -1;
	return true;
}

void PpcJitBackend::WriteConstExit(uint32_t pc) {
	// Before exitStart: OverwriteExit rewrites what's after it.
	WriteBackGPRs();
	int block_num = FindBlockByStart(pc);
	const IRNativeBlock *nativeBlock = block_num >= 0 ? GetNativeBlock(block_num) : nullptr;

	int exitStart = (int)GetOffset(GetCodePointer());
	if (block_num >= 0 && jo.enableBlocklink && nativeBlock && nativeBlock->checkedOffset != 0) {
		B(GetBasePtr() + nativeBlock->checkedOffset);
	} else {
		MOVI2R(SCRATCH1, pc);
		QuickJ(dispatcherPCInR3_);
	}

	if (jo.enableBlocklink) {
		int len = (int)GetOffset(GetCodePointer()) - exitStart;
		if (len < MIN_BLOCK_EXIT_LEN) {
			ReserveCodeSpace(MIN_BLOCK_EXIT_LEN - len);
			len = MIN_BLOCK_EXIT_LEN;
		}
		AddLinkableExit(compilingBlockNum_, pc, exitStart, len);
	}
}

void PpcJitBackend::OverwriteExit(int srcOffset, int len, int block_num) {
	_dbg_assert_(len >= MIN_BLOCK_EXIT_LEN);

	const IRNativeBlock *nativeBlock = GetNativeBlock(block_num);
	if (nativeBlock) {
		u8 *writable = GetWritablePtrFromCodePtr(GetBasePtr()) + srcOffset;
		PpcEmitter emitter(GetBasePtr() + srcOffset, writable);
		emitter.B(GetBasePtr() + nativeBlock->checkedOffset);
		int bytesWritten = (int)(emitter.GetWritableCodePtr() - writable);
		if (bytesWritten < len)
			emitter.ReserveCodeSpace(len - bytesWritten);
		emitter.FlushIcache();
	}
}

void PpcJitBackend::ClearAllBlocks() {
	const size_t end = ClearCodeSpace(jitStartOffset_);
	FlushIcacheSection(region + jitStartOffset_, region + end);
	EraseAllLinks(-1);
}

void PpcJitBackend::InvalidateBlock(int block_num) {
	const IRNativeBlock *nativeBlock = GetNativeBlock(block_num);
	int offset = nativeBlock->entryOffset;
	u8 *writable = GetWritablePtrFromCodePtr(GetBasePtr()) + offset;

	// Overwrite the block with a jump to compile it again.
	u32 pc = nativeBlock->startPC;
	if (pc != 0) {
		PpcEmitter emitter(GetBasePtr() + offset, writable);
		emitter.MOVI2R(SCRATCH1, pc);
		emitter.B(dispatcherPCInR3_);
		int bytesWritten = (int)(emitter.GetWritableCodePtr() - writable);
		if (bytesWritten < MIN_BLOCK_NORMAL_LEN)
			emitter.ReserveCodeSpace(MIN_BLOCK_NORMAL_LEN - bytesWritten);
		emitter.FlushIcache();
	}

	EraseAllLinks(block_num);
}

bool PpcJitBackend::DescribeCodePtr(const u8 *ptr, std::string &name) const {
	if (ptr == dispatcherPCInR3_) {
		name = "dispatcherPCInR3";
	} else if (ptr == outerLoopPCInR3_) {
		name = "outerLoopPCInR3";
	} else if (ptr == dispatcherNoCheck_) {
		name = "dispatcherNoCheck";
	} else if (ptr >= GetBasePtr() && ptr < GetBasePtr() + jitStartOffset_) {
		name = DescribeFixedCode(ptr);
	} else {
		return IRNativeBackend::DescribeCodePtr(ptr, name);
	}
	return true;
}

// The slow way: run the one instruction in the IR interpreter.
void PpcJitBackend::CompIR_Generic(IRInst inst) {
	lastGeneric_ = true;
	uint64_t value;
	memcpy(&value, &inst, sizeof(inst));

	FlushGPRs();
	SaveDowncount();
	// A u64 argument goes in r3:r4, high word first.
	MOVI2R(R3, (u32)(value >> 32));
	MOVI2R(R4, (u32)value);
	MOVI2R(R5, (u32)(uintptr_t)mips_);
	QuickCallFunction((const void *)&DoIRInst);
	LoadDowncount();
	DiscardGPRs();

	// We only need to check the return value if it's a potential exit.
	if ((GetIRMeta(inst.op)->flags & IRFLAG_EXIT) != 0) {
		CMPWI(R3, 0);
		BC(CondNE(), dispatcherPCInR3_);
	}
}

void PpcJitBackend::CompIR_Basic(IRInst inst) {
	switch (inst.op) {
	case IROp::SetConst:
	{
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		MOVI2R(d, inst.constant);
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::SetConstF:
		MOVI2R(SCRATCH1, inst.constant);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	case IROp::Downcount:
		ADDI32(DOWNCOUNTREG, DOWNCOUNTREG, -(s32)inst.constant);
		break;

	case IROp::SetPC:
		LoadGPR(SCRATCH1, inst.src1);
		STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
		break;

	case IROp::SetPCConst:
		MOVI2R(SCRATCH1, inst.constant);
		STW(SCRATCH1, CTXREG, (s16)offsetof(MIPSState, pc));
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Arith(IRInst inst) {
	switch (inst.op) {
	case IROp::Add:
	case IROp::Sub:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg b = SrcGPR(inst.src2, SCRATCH2);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		if (inst.op == IROp::Add)
			ADD(d, a, b);
		else
			SUB(d, a, b);
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::AddConst:
	case IROp::SubConst:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		s32 c = inst.op == IROp::AddConst ? (s32)inst.constant : -(s32)inst.constant;
		if (c == 0) {
			if (d != a)
				MR(d, a);
		} else {
			ADDI32(d, a, c);
		}
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::Neg:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		NEG(d, a);
		FinishDest(d, inst.dest);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Logic(IRInst inst) {
	switch (inst.op) {
	case IROp::And:
	case IROp::Or:
	case IROp::Xor:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg b = SrcGPR(inst.src2, SCRATCH2);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		if (inst.op == IROp::And)
			AND(d, a, b);
		else if (inst.op == IROp::Or)
			OR(d, a, b);
		else
			XOR(d, a, b);
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::AndConst:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		if ((inst.constant & 0xFFFF0000) == 0) {
			ANDI_(d, a, (u16)inst.constant);
		} else if ((inst.constant & 0x0000FFFF) == 0) {
			ANDIS_(d, a, (u16)(inst.constant >> 16));
		} else {
			MOVI2R(SCRATCH2, inst.constant);
			AND(d, a, SCRATCH2);
		}
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::OrConst:
	case IROp::XorConst:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		const u16 lo = (u16)inst.constant;
		const u16 hi = (u16)(inst.constant >> 16);
		if (!lo && !hi && d != a)
			MR(d, a);
		if (inst.op == IROp::OrConst) {
			if (lo)
				ORI(d, a, lo);
			if (hi)
				ORIS(d, lo ? d : a, hi);
		} else {
			if (lo)
				XORI(d, a, lo);
			if (hi)
				XORIS(d, lo ? d : a, hi);
		}
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::Not:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		NOT(d, a);
		FinishDest(d, inst.dest);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Assign(IRInst inst) {
	switch (inst.op) {
	case IROp::Mov:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		if (d != a)
			MR(d, a);
		FinishDest(d, inst.dest);
		break;
	}

	case IROp::Ext8to32:
		LoadGPR(SCRATCH1, inst.src1);
		EXTSB(SCRATCH1, SCRATCH1);
		StoreGPR(SCRATCH1, inst.dest);
		break;

	case IROp::Ext16to32:
		LoadGPR(SCRATCH1, inst.src1);
		EXTSH(SCRATCH1, SCRATCH1);
		StoreGPR(SCRATCH1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Bits(IRInst inst) {
	switch (inst.op) {
	case IROp::Clz:
		LoadGPR(SCRATCH1, inst.src1);
		CNTLZW(SCRATCH1, SCRATCH1);
		StoreGPR(SCRATCH1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Shift(IRInst inst) {
	switch (inst.op) {
	case IROp::Shl:
	case IROp::Shr:
	case IROp::Sar:
	case IROp::Ror:
		LoadGPR(SCRATCH1, inst.src1);
		LoadGPR(SCRATCH2, inst.src2);
		// MIPS only uses the low 5 bits; slw and friends use 6.
		ANDI_(SCRATCH2, SCRATCH2, 31);
		if (inst.op == IROp::Shl) {
			SLW(SCRATCH1, SCRATCH1, SCRATCH2);
		} else if (inst.op == IROp::Shr) {
			SRW(SCRATCH1, SCRATCH1, SCRATCH2);
		} else if (inst.op == IROp::Sar) {
			SRAW(SCRATCH1, SCRATCH1, SCRATCH2);
		} else {
			// Rotate right by n is rotate left by 32 - n, and rlwnm only looks at 5 bits.
			SUBFIC(SCRATCH2, SCRATCH2, 32);
			RLWNM(SCRATCH1, SCRATCH1, SCRATCH2, 0, 31);
		}
		StoreGPR(SCRATCH1, inst.dest);
		break;

	case IROp::ShlImm:
	case IROp::ShrImm:
	case IROp::SarImm:
	case IROp::RorImm:
	{
		const int n = inst.src2 & 31;
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg d = DestGPR(inst.dest, SCRATCH1);
		if (n != 0) {
			if (inst.op == IROp::ShlImm)
				SLWI(d, a, n);
			else if (inst.op == IROp::ShrImm)
				SRWI(d, a, n);
			else if (inst.op == IROp::SarImm)
				SRAWI(d, a, n);
			else
				ROTRWI(d, a, n);
		} else if (d != a) {
			MR(d, a);
		}
		FinishDest(d, inst.dest);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Compare(IRInst inst) {
	switch (inst.op) {
	case IROp::Slt:
	case IROp::SltU:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg b = SrcGPR(inst.src2, SCRATCH2);
		if (inst.op == IROp::Slt)
			CMPW(a, b);
		else
			CMPLW(a, b);
		break;
	}

	case IROp::SltConst:
		LoadGPR(SCRATCH1, inst.src1);
		if ((s32)inst.constant >= -32768 && (s32)inst.constant <= 32767) {
			CMPWI(SCRATCH1, (s16)(s32)inst.constant);
		} else {
			MOVI2R(SCRATCH2, inst.constant);
			CMPW(SCRATCH1, SCRATCH2);
		}
		break;

	case IROp::SltUConst:
		LoadGPR(SCRATCH1, inst.src1);
		if (inst.constant <= 0xFFFF) {
			CMPLWI(SCRATCH1, (u16)inst.constant);
		} else {
			MOVI2R(SCRATCH2, inst.constant);
			CMPLW(SCRATCH1, SCRATCH2);
		}
		break;

	default:
		CompIR_Generic(inst);
		return;
	}

	// cr0.lt is bit 0 of the cr: rotate it down to bit 31.
	MFCR(SCRATCH1);
	RLWINM(SCRATCH1, SCRATCH1, 1, 31, 31);
	StoreGPR(SCRATCH1, inst.dest);
}

void PpcJitBackend::CompIR_CondAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::MovZ:
	case IROp::MovNZ:
	{
		LoadGPR(SCRATCH1, inst.src1);
		CMPWI(SCRATCH1, 0);
		FixupBranch skip = BC(inst.op == IROp::MovZ ? CondNE() : CondEQ());
		LoadGPR(SCRATCH2, inst.src2);
		StoreGPR(SCRATCH2, inst.dest);
		SetJumpTarget(skip);
		break;
	}

	case IROp::Max:
	case IROp::Min:
	{
		LoadGPR(SCRATCH1, inst.src1);
		LoadGPR(SCRATCH2, inst.src2);
		CMPW(SCRATCH1, SCRATCH2);
		// Keep src1 if it's greater (Max) or less (Min), otherwise take src2.
		FixupBranch keep = BC(inst.op == IROp::Max ? CondGT() : CondLT());
		MR(SCRATCH1, SCRATCH2);
		SetJumpTarget(keep);
		StoreGPR(SCRATCH1, inst.dest);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_HiLo(IRInst inst) {
	switch (inst.op) {
	case IROp::MtLo:
		LoadGPR(SCRATCH1, inst.src1);
		StoreGPR(SCRATCH1, IRREG_LO);
		break;
	case IROp::MtHi:
		LoadGPR(SCRATCH1, inst.src1);
		StoreGPR(SCRATCH1, IRREG_HI);
		break;
	case IROp::MfLo:
		LoadGPR(SCRATCH1, IRREG_LO);
		StoreGPR(SCRATCH1, inst.dest);
		break;
	case IROp::MfHi:
		LoadGPR(SCRATCH1, IRREG_HI);
		StoreGPR(SCRATCH1, inst.dest);
		break;
	default:
		CompIR_Generic(inst);
		break;
	}
}

PpcReg PpcJitBackend::GuestAddress(PpcReg addrReg, s32 offset, PpcReg temp) {
	// Same as the interpreter: (reg + offset) & MEMVIEW32_MASK, as an index off MEMBASEREG.
	ADDI32(temp, addrReg, offset);
	CLRLWI(temp, temp, 4);
	return temp;
}

// 16-bit accesses to the depth mirrors, while they're active (see Memory::DepthMirrored16).
static u32 JitLoad16Mirrored(u32 addr) {
	return Memory::ReadUnchecked_U16(addr);
}

static void JitStore16Mirrored(u32 addr, u32 value) {
	Memory::WriteUnchecked_U16((u16)value, addr);
}

// With depth mirrors active, a 16-bit access whose address is in one goes to a helper; others stay
// inline. Leaves the full guest address in SCRATCH1 and branches to the returned fixup for the helper.
FixupBranch PpcJitBackend::BranchIfDepthMirror(PpcReg addrReg, s32 offset) {
	ADDI32(SCRATCH1, addrReg, offset);
	// (addr & 0xBFA00000) == 0x04200000
	LIS(R7, (s16)0xBFA0);
	AND(R7, SCRATCH1, R7);
	LIS(R8, 0x0420);
	CMPW(R7, R8);
	return BC(CondEQ());
}

void PpcJitBackend::CompIR_Load(IRInst inst) {
	switch (inst.op) {
	case IROp::Load8:
	case IROp::Load8Ext:
	case IROp::Load16:
	case IROp::Load16Ext:
	case IROp::Load32:
		break;
	default:
		CompIR_Generic(inst);
		return;
	}

	if ((inst.op == IROp::Load16 || inst.op == IROp::Load16Ext) && Memory::DepthMirrorsActive()) {
		LoadGPR(SCRATCH1, inst.src1);
		FixupBranch slow = BranchIfDepthMirror(SCRATCH1, (s32)inst.constant);
		CLRLWI(SCRATCH2, SCRATCH1, 4);
		LHBRX(SCRATCH2, MEMBASEREG, SCRATCH2);
		FixupBranch done = B();
		SetJumpTarget(slow);
		SaveDowncount();
		QuickCallFunction((const void *)&JitLoad16Mirrored);  // Address already in r3.
		LoadDowncount();
		MR(SCRATCH2, R3);
		SetJumpTarget(done);
		if (inst.op == IROp::Load16Ext)
			EXTSH(SCRATCH2, SCRATCH2);
		StoreGPR(SCRATCH2, inst.dest);
		return;
	}

	PpcReg base = SrcGPR(inst.src1, SCRATCH1);
	PpcReg addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	PpcReg d = DestGPR(inst.dest, SCRATCH2);
	// PSP memory is little-endian, so the 16/32-bit accesses are byte-reversed.
	switch (inst.op) {
	case IROp::Load8:
		LBZX(d, MEMBASEREG, addr);
		break;
	case IROp::Load8Ext:
		LBZX(d, MEMBASEREG, addr);
		EXTSB(d, d);
		break;
	case IROp::Load16:
		LHBRX(d, MEMBASEREG, addr);
		break;
	case IROp::Load16Ext:
		LHBRX(d, MEMBASEREG, addr);
		EXTSH(d, d);
		break;
	case IROp::Load32:
		LWBRX(d, MEMBASEREG, addr);
		break;
	default:
		break;
	}
	FinishDest(d, inst.dest);
}

void PpcJitBackend::CompIR_Store(IRInst inst) {
	switch (inst.op) {
	case IROp::Store8:
	case IROp::Store16:
	case IROp::Store32:
		break;
	default:
		CompIR_Generic(inst);
		return;
	}

	if (inst.op == IROp::Store16 && Memory::DepthMirrorsActive()) {
		LoadGPR(SCRATCH1, inst.src1);
		FixupBranch slow = BranchIfDepthMirror(SCRATCH1, (s32)inst.constant);
		LoadGPR(SCRATCH2, inst.src3);
		CLRLWI(SCRATCH3, SCRATCH1, 4);
		STHBRX(SCRATCH2, MEMBASEREG, SCRATCH3);
		FixupBranch done = B();
		SetJumpTarget(slow);
		LoadGPR(R4, inst.src3);  // Address already in r3.
		SaveDowncount();
		QuickCallFunction((const void *)&JitStore16Mirrored);
		LoadDowncount();
		SetJumpTarget(done);
		return;
	}

	PpcReg base = SrcGPR(inst.src1, SCRATCH1);
	PpcReg addr = GuestAddress(base, (s32)inst.constant, SCRATCH1);
	PpcReg value = SrcGPR(inst.src3, SCRATCH2);
	switch (inst.op) {
	case IROp::Store8:
		STBX(value, MEMBASEREG, addr);
		break;
	case IROp::Store16:
		STHBRX(value, MEMBASEREG, addr);
		break;
	case IROp::Store32:
		STWBRX(value, MEMBASEREG, addr);
		break;
	default:
		break;
	}
}

void PpcJitBackend::CompIR_Exit(IRInst inst) {
	switch (inst.op) {
	case IROp::ExitToConst:
		WriteConstExit(inst.constant);
		break;

	case IROp::ExitToReg:
		LoadGPR(SCRATCH1, inst.src1);
		WriteBackGPRs();
		QuickJ(dispatcherPCInR3_);
		break;

	case IROp::ExitToPC:
		WriteBackGPRs();
		QuickJ(dispatcherCheckCoreState_);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_ExitIf(IRInst inst) {
	FixupBranch skip;
	switch (inst.op) {
	case IROp::ExitToConstIfEq:
	case IROp::ExitToConstIfNeq:
	{
		PpcReg a = SrcGPR(inst.src1, SCRATCH1);
		PpcReg b = SrcGPR(inst.src2, SCRATCH2);
		CMPW(a, b);
		skip = BC(inst.op == IROp::ExitToConstIfEq ? CondNE() : CondEQ());
	}
		break;

	case IROp::ExitToConstIfGtZ:
		CMPWI(SrcGPR(inst.src1, SCRATCH1), 0);
		skip = BC(CondLE());
		break;
	case IROp::ExitToConstIfGeZ:
		CMPWI(SrcGPR(inst.src1, SCRATCH1), 0);
		skip = BC(CondLT());
		break;
	case IROp::ExitToConstIfLtZ:
		CMPWI(SrcGPR(inst.src1, SCRATCH1), 0);
		skip = BC(CondGE());
		break;
	case IROp::ExitToConstIfLeZ:
		CMPWI(SrcGPR(inst.src1, SCRATCH1), 0);
		skip = BC(CondGT());
		break;

	default:
		CompIR_Generic(inst);
		return;
	}

	WriteConstExit(inst.constant);
	SetJumpTarget(skip);
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
