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

// FPU, VFPU (the simple vector ops), multiplies and transfers for the PowerPC JIT.
//
// The arithmetic uses the host's single precision ops, the same ones the IR interpreter compiles to
// on this CPU, so results match it. Moves, negation and abs work on the bits in GPRs, so NaNs keep
// their payloads. Anything with special PSP rounding or edge cases goes to the interpreter.

#include "ppsspp_config.h"

#if PPSSPP_ARCH(POWERPC)

#include <cstddef>
#include <cstring>

#include "Core/MIPS/MIPS.h"
#include "Core/MIPS/MIPSVFPUUtils.h"
#include "Core/MIPS/PPC/PpcJit.h"

namespace MIPSComp {

using namespace PpcGen;

static constexpr PpcReg SCRATCH1 = R3;
static constexpr PpcReg SCRATCH2 = R4;
static constexpr PpcReg SCRATCH3 = R5;
static constexpr PpcReg SCRATCH4 = R6;
static constexpr PpcReg MEMBASEREG = R30;
static constexpr PpcReg CTXREG = R31;

static inline s16 FPROffset(IRReg reg) {
	return (s16)(offsetof(MIPSState, f) + reg * 4);
}

static inline s16 GPRSlot(IRReg reg) {
	return (s16)(offsetof(MIPSState, r) + reg * 4);
}

void PpcJitBackend::LoadFPRBits(PpcReg r, IRReg ir) {
	LWZ(r, CTXREG, FPROffset(ir));
}

void PpcJitBackend::StoreFPRBits(PpcReg r, IRReg ir) {
	STW(r, CTXREG, FPROffset(ir));
}

void PpcJitBackend::LoadFPR(PpcFReg f, IRReg ir) {
	LFS(f, CTXREG, FPROffset(ir));
}

void PpcJitBackend::StoreFPR(PpcFReg f, IRReg ir) {
	STFS(f, CTXREG, FPROffset(ir));
}

void PpcJitBackend::CompIR_FLoad(IRInst inst) {
	if (inst.op != IROp::LoadFloat) {
		CompIR_Generic(inst);
		return;
	}
	LoadGPR(SCRATCH1, inst.src1);
	PpcReg addr = GuestAddress(SCRATCH1, (s32)inst.constant, SCRATCH1);
	LWBRX(SCRATCH2, MEMBASEREG, addr);
	StoreFPRBits(SCRATCH2, inst.dest);
}

void PpcJitBackend::CompIR_FStore(IRInst inst) {
	if (inst.op != IROp::StoreFloat) {
		CompIR_Generic(inst);
		return;
	}
	LoadGPR(SCRATCH1, inst.src1);
	PpcReg addr = GuestAddress(SCRATCH1, (s32)inst.constant, SCRATCH1);
	LoadFPRBits(SCRATCH2, inst.src3);
	STWBRX(SCRATCH2, MEMBASEREG, addr);
}

void PpcJitBackend::CompIR_VecLoad(IRInst inst) {
	if (inst.op != IROp::LoadVec4) {
		CompIR_Generic(inst);
		return;
	}
	LoadGPR(SCRATCH1, inst.src1);
	PpcReg addr = GuestAddress(SCRATCH1, (s32)inst.constant, SCRATCH1);
	for (int i = 0; i < 4; i++) {
		if (i != 0)
			ADDI(addr, addr, 4);
		LWBRX(SCRATCH2, MEMBASEREG, addr);
		StoreFPRBits(SCRATCH2, inst.dest + i);
	}
}

void PpcJitBackend::CompIR_VecStore(IRInst inst) {
	if (inst.op != IROp::StoreVec4) {
		CompIR_Generic(inst);
		return;
	}
	LoadGPR(SCRATCH1, inst.src1);
	PpcReg addr = GuestAddress(SCRATCH1, (s32)inst.constant, SCRATCH1);
	for (int i = 0; i < 4; i++) {
		if (i != 0)
			ADDI(addr, addr, 4);
		LoadFPRBits(SCRATCH2, inst.src3 + i);
		STWBRX(SCRATCH2, MEMBASEREG, addr);
	}
}

void PpcJitBackend::CompIR_FArith(IRInst inst) {
	switch (inst.op) {
	case IROp::FAdd:
	case IROp::FSub:
	case IROp::FMul:
	case IROp::FDiv:
		LoadFPR(F0, inst.src1);
		LoadFPR(F1, inst.src2);
		if (inst.op == IROp::FAdd)
			FADDS(F0, F0, F1);
		else if (inst.op == IROp::FSub)
			FSUBS(F0, F0, F1);
		else if (inst.op == IROp::FMul)
			FMULS(F0, F0, F1);  // inf * 0 gives PowerPC's default NaN, 0x7FC00000, as the PSP does.
		else
			FDIVS(F0, F0, F1);
		StoreFPR(F0, inst.dest);
		break;

	case IROp::FNeg:
		LoadFPRBits(SCRATCH1, inst.src1);
		XORIS(SCRATCH1, SCRATCH1, 0x8000);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_FAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::FMov:
		LoadFPRBits(SCRATCH1, inst.src1);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	case IROp::FAbs:
		LoadFPRBits(SCRATCH1, inst.src1);
		CLRLWI(SCRATCH1, SCRATCH1, 1);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

static inline s16 VfpuCtrlOffset(int which) {
	return (s16)(offsetof(MIPSState, vfpuCtrl) + which * 4);
}

void PpcJitBackend::CompIR_FCompare(IRInst inst) {
	if (inst.op == IROp::FCmpVfpuBit) {
		const int op = inst.dest & 0xF;
		const int bit = inst.dest >> 4;
		// The two-operand compares, from the CR bits of an unordered compare (all false with a NaN, but NE).
		int crA = -1, crB = -1;
		bool invert = false;
		switch (op) {
		case VC_EQ: crA = 2; break;
		case VC_NE: crA = 2; invert = true; break;
		case VC_LT: crA = 0; break;
		case VC_LE: crA = 0; crB = 2; break;
		case VC_GT: crA = 1; break;
		case VC_GE: crA = 1; crB = 2; break;
		case VC_TR: case VC_FL: break;
		default:
			CompIR_Generic(inst);
			return;
		}
		if (op == VC_TR) {
			LI(SCRATCH2, 1);
		} else if (op == VC_FL) {
			LI(SCRATCH2, 0);
		} else {
			LoadFPR(F0, inst.src1);
			LoadFPR(F1, inst.src2);
			FCMPU(F0, F1);
			MFCR(SCRATCH1);
			RLWINM(SCRATCH2, SCRATCH1, crA + 1, 31, 31);
			if (crB >= 0) {
				RLWINM(SCRATCH3, SCRATCH1, crB + 1, 31, 31);
				OR(SCRATCH2, SCRATCH2, SCRATCH3);
			}
			if (invert)
				XORI(SCRATCH2, SCRATCH2, 1);
		}
		// cc = (cc & ~(1 << bit)) | (result << bit)
		LWZ(SCRATCH1, CTXREG, VfpuCtrlOffset(VFPU_CTRL_CC));
		MOVI2R(SCRATCH3, 1u << bit);
		ANDC(SCRATCH1, SCRATCH1, SCRATCH3);
		if (bit != 0)
			SLWI(SCRATCH2, SCRATCH2, bit);
		OR(SCRATCH1, SCRATCH1, SCRATCH2);
		STW(SCRATCH1, CTXREG, VfpuCtrlOffset(VFPU_CTRL_CC));
		return;
	}
	if (inst.op == IROp::FCmpVfpuAggregate) {
		const u32 mask = inst.dest;
		if (mask > 0xFFFF) {
			CompIR_Generic(inst);
			return;
		}
		LWZ(SCRATCH1, CTXREG, VfpuCtrlOffset(VFPU_CTRL_CC));
		ANDI_(SCRATCH2, SCRATCH1, (u16)mask);
		// any = (cc & mask) != 0, all = (cc & mask) == mask, from cntlzw (32 only for zero).
		CNTLZW(SCRATCH3, SCRATCH2);
		SRWI(SCRATCH3, SCRATCH3, 5);
		XORI(SCRATCH3, SCRATCH3, 1);
		XORI(SCRATCH4, SCRATCH2, (u16)mask);
		CNTLZW(SCRATCH4, SCRATCH4);
		SRWI(SCRATCH4, SCRATCH4, 5);
		MOVI2R(SCRATCH2, 0x30);
		ANDC(SCRATCH1, SCRATCH1, SCRATCH2);
		SLWI(SCRATCH3, SCRATCH3, 4);
		SLWI(SCRATCH4, SCRATCH4, 5);
		OR(SCRATCH1, SCRATCH1, SCRATCH3);
		OR(SCRATCH1, SCRATCH1, SCRATCH4);
		STW(SCRATCH1, CTXREG, VfpuCtrlOffset(VFPU_CTRL_CC));
		return;
	}
	if (inst.op != IROp::FCmp) {
		CompIR_Generic(inst);
		return;
	}

	const s16 fpcondOffset = GPRSlot(IRREG_FPCOND);
	if ((IRFpCompareMode)inst.dest == IRFpCompareMode::False) {
		LI(SCRATCH1, 0);
		STW(SCRATCH1, CTXREG, fpcondOffset);
		return;
	}

	LoadFPR(F0, inst.src1);
	LoadFPR(F1, inst.src2);
	FCMPU(F0, F1);
	// cr0 is the top nibble of the cr: LT, GT, EQ, UN. Rotate the wanted bit down to bit 31.
	MFCR(SCRATCH1);
	auto bit = [&](PpcReg dst, int crBit) {
		RLWINM(dst, SCRATCH1, crBit + 1, 31, 31);
	};
	switch ((IRFpCompareMode)inst.dest) {
	case IRFpCompareMode::EitherUnordered:
		bit(SCRATCH2, 3);
		break;
	case IRFpCompareMode::EqualOrdered:
		bit(SCRATCH2, 2);
		break;
	case IRFpCompareMode::EqualUnordered:
		bit(SCRATCH2, 2);
		bit(SCRATCH3, 3);
		OR(SCRATCH2, SCRATCH2, SCRATCH3);
		break;
	case IRFpCompareMode::LessEqualOrdered:
		bit(SCRATCH2, 0);
		bit(SCRATCH3, 2);
		OR(SCRATCH2, SCRATCH2, SCRATCH3);
		break;
	case IRFpCompareMode::LessEqualUnordered:
		// !(a > b)
		bit(SCRATCH2, 1);
		XORI(SCRATCH2, SCRATCH2, 1);
		break;
	case IRFpCompareMode::LessOrdered:
		bit(SCRATCH2, 0);
		break;
	case IRFpCompareMode::LessUnordered:
		// !(a >= b): less, or unordered.
		bit(SCRATCH2, 0);
		bit(SCRATCH3, 3);
		OR(SCRATCH2, SCRATCH2, SCRATCH3);
		break;
	default:
		LI(SCRATCH2, 0);
		break;
	}
	STW(SCRATCH2, CTXREG, fpcondOffset);
}

void PpcJitBackend::CompIR_Transfer(IRInst inst) {
	switch (inst.op) {
	case IROp::FMovFromGPR:
		LoadGPR(SCRATCH1, inst.src1);
		StoreFPRBits(SCRATCH1, inst.dest);
		break;

	case IROp::FMovToGPR:
		LoadFPRBits(SCRATCH1, inst.src1);
		StoreGPR(SCRATCH1, inst.dest);
		break;

	case IROp::FpCondFromReg:
		LoadGPR(SCRATCH1, inst.src1);
		STW(SCRATCH1, CTXREG, GPRSlot(IRREG_FPCOND));
		break;

	case IROp::FpCondToReg:
		LWZ(SCRATCH1, CTXREG, GPRSlot(IRREG_FPCOND));
		StoreGPR(SCRATCH1, inst.dest);
		break;

	case IROp::VfpuCtrlToReg:
		LWZ(SCRATCH1, CTXREG, VfpuCtrlOffset(inst.src1));
		StoreGPR(SCRATCH1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_Mult(IRInst inst) {
	LoadGPR(SCRATCH1, inst.src1);
	LoadGPR(SCRATCH2, inst.src2);
	const bool isSigned = inst.op == IROp::Mult || inst.op == IROp::Madd || inst.op == IROp::Msub;
	switch (inst.op) {
	case IROp::Mult:
	case IROp::MultU:
	case IROp::Madd:
	case IROp::MaddU:
	case IROp::Msub:
	case IROp::MsubU:
		break;
	default:
		CompIR_Generic(inst);
		return;
	}

	// The 64-bit product in SCRATCH4 (high) : SCRATCH3 (low).
	MULLW(SCRATCH3, SCRATCH1, SCRATCH2);
	if (isSigned)
		MULHW(SCRATCH4, SCRATCH1, SCRATCH2);
	else
		MULHWU(SCRATCH4, SCRATCH1, SCRATCH2);

	if (inst.op == IROp::Mult || inst.op == IROp::MultU) {
		StoreGPR(SCRATCH3, IRREG_LO);
		StoreGPR(SCRATCH4, IRREG_HI);
		return;
	}

	LWZ(SCRATCH1, CTXREG, GPRSlot(IRREG_LO));
	LWZ(SCRATCH2, CTXREG, GPRSlot(IRREG_HI));
	if (inst.op == IROp::Madd || inst.op == IROp::MaddU) {
		ADDC(SCRATCH1, SCRATCH1, SCRATCH3);
		ADDE(SCRATCH2, SCRATCH2, SCRATCH4);
	} else {
		// HI:LO - product. subfc/subfe compute rb - ra.
		SUBFC(SCRATCH1, SCRATCH3, SCRATCH1);
		SUBFE(SCRATCH2, SCRATCH4, SCRATCH2);
	}
	StoreGPR(SCRATCH1, IRREG_LO);
	StoreGPR(SCRATCH2, IRREG_HI);
}

void PpcJitBackend::CompIR_VecAssign(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4Mov:
		for (int i = 0; i < 4; i++) {
			LoadFPRBits(SCRATCH1, inst.src1 + i);
			StoreFPRBits(SCRATCH1, inst.dest + i);
		}
		break;

	case IROp::Vec4Init:
	{
		static const float initValues[7][4] = {
			{ 0.0f, 0.0f, 0.0f, 0.0f },
			{ 1.0f, 1.0f, 1.0f, 1.0f },
			{ -1.0f, -1.0f, -1.0f, -1.0f },
			{ 1.0f, 0.0f, 0.0f, 0.0f },
			{ 0.0f, 1.0f, 0.0f, 0.0f },
			{ 0.0f, 0.0f, 1.0f, 0.0f },
			{ 0.0f, 0.0f, 0.0f, 1.0f },
		};
		if (inst.src1 >= 7) {
			CompIR_Generic(inst);
			return;
		}
		for (int i = 0; i < 4; i++) {
			u32 bits;
			memcpy(&bits, &initValues[inst.src1][i], 4);
			MOVI2R(SCRATCH1, bits);
			StoreFPRBits(SCRATCH1, inst.dest + i);
		}
		break;
	}

	case IROp::Vec4Blend:
	{
		// Read all four first: the destination can overlap either source.
		static const PpcReg lanes[4] = { R3, R4, R5, R6 };
		for (int i = 0; i < 4; i++)
			LoadFPRBits(lanes[i], (((inst.constant >> i) & 1) ? inst.src2 : inst.src1) + i);
		for (int i = 0; i < 4; i++)
			StoreFPRBits(lanes[i], inst.dest + i);
		break;
	}

	case IROp::Vec4Shuffle:
	{
		// Read all four first: the destination can overlap the source.
		static const PpcReg lanes[4] = { R3, R4, R5, R6 };
		for (int i = 0; i < 4; i++)
			LoadFPRBits(lanes[i], inst.src1 + Vec4ShuffleLane(inst.src2, i));
		for (int i = 0; i < 4; i++)
			StoreFPRBits(lanes[i], inst.dest + i);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_VecArith(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4Add:
	case IROp::Vec4Sub:
	case IROp::Vec4Mul:
	case IROp::Vec4Div:
		// Lane by lane. Each lane is read before its result is written, and lanes don't mix, so
		// overlapping registers are fine.
		for (int i = 0; i < 4; i++) {
			LoadFPR(F0, inst.src1 + i);
			LoadFPR(F1, inst.src2 + i);
			if (inst.op == IROp::Vec4Add)
				FADDS(F0, F0, F1);
			else if (inst.op == IROp::Vec4Sub)
				FSUBS(F0, F0, F1);
			else if (inst.op == IROp::Vec4Mul)
				FMULS(F0, F0, F1);
			else
				FDIVS(F0, F0, F1);
			StoreFPR(F0, inst.dest + i);
		}
		break;

	case IROp::Vec4Scale:
		// The factor first: it may be one of the destination lanes.
		LoadFPR(F1, inst.src2);
		for (int i = 0; i < 4; i++) {
			LoadFPR(F0, inst.src1 + i);
			FMULS(F0, F0, F1);
			StoreFPR(F0, inst.dest + i);
		}
		break;

	case IROp::Vec4Neg:
	case IROp::Vec4Abs:
		for (int i = 0; i < 4; i++) {
			LoadFPRBits(SCRATCH1, inst.src1 + i);
			if (inst.op == IROp::Vec4Neg)
				XORIS(SCRATCH1, SCRATCH1, 0x8000);
			else
				CLRLWI(SCRATCH1, SCRATCH1, 1);
			StoreFPRBits(SCRATCH1, inst.dest + i);
		}
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

// 2^52 + 2^31: an int x ^ 0x80000000 in its low word gives this plus x, exactly.
static const double kIntToDoubleMagic = 4503601774854144.0;

void PpcJitBackend::CompIR_FCvt(IRInst inst) {
	switch (inst.op) {
	case IROp::FCvtSW:
	{
		// (float)int: through the exact double, rounded once (frsp), like the C cast.
		const s16 tmp = (s16)offsetof(MIPSState, sincostemp);
		LoadFPRBits(SCRATCH1, inst.src1);
		XORIS(SCRATCH1, SCRATCH1, 0x8000);
		LIS(SCRATCH2, 0x4330);
		STW(SCRATCH2, CTXREG, tmp);
		STW(SCRATCH1, CTXREG, tmp + 4);
		MOVI2R(SCRATCH3, (u32)(uintptr_t)&kIntToDoubleMagic);
		LFD(F1, SCRATCH3, 0);
		LFD(F0, CTXREG, tmp);
		FSUB(F0, F0, F1);
		FRSP(F0, F0);
		StoreFPR(F0, inst.dest);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_FRound(IRInst inst) {
	switch (inst.op) {
	case IROp::FTrunc:
	{
		// fctiwz saturates like SaturatedFloatToInt(truncf()), but gives 0x80000000 for NaN, where that gives
		// 0x7FFFFFFF.
		LoadFPR(F0, inst.src1);
		FCTIWZ(F1, F0);
		ADDI(SCRATCH1, CTXREG, FPROffset(inst.dest));
		STFIWX(F1, R0, SCRATCH1);
		FCMPU(F0, F0);
		FixupBranch ordered = BC(Cond{ CrBit::SO, false, 0 });
		MOVI2R(SCRATCH2, 0x7FFFFFFF);
		STW(SCRATCH2, SCRATCH1, 0);
		SetJumpTarget(ordered);
		break;
	}

	default:
		CompIR_Generic(inst);
		break;
	}
}

void PpcJitBackend::CompIR_VecHoriz(IRInst inst) {
	switch (inst.op) {
	case IROp::Vec4VfpuDot:
		// vfpu_dot() directly, rather than through the interpreter.
		SaveDowncount();
		ADDI(R3, CTXREG, FPROffset(inst.src1));
		ADDI(R4, CTXREG, FPROffset(inst.src2));
		QuickCallFunction((const void *)&vfpu_dot);
		LoadDowncount();
		StoreFPR(F1, inst.dest);
		break;

	default:
		CompIR_Generic(inst);
		break;
	}
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
