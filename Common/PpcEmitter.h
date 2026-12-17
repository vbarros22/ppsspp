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

// A small 32-bit PowerPC emitter (750CL / Wii U Espresso), for the IR JIT.

#pragma once

#include <cstdint>
#include <cstring>

#include "Common/CommonTypes.h"
#include "Common/CodeBlock.h"

namespace PpcGen {

enum PpcReg : u8 {
	R0 = 0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11, R12, R13, R14, R15,
	R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27, R28, R29, R30, R31,
	R_SP = R1,
};

enum PpcFReg : u8 {
	F0 = 0, F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, F15,
	F16, F17, F18, F19, F20, F21, F22, F23, F24, F25, F26, F27, F28, F29, F30, F31,
};

// Condition register bits within a field.
enum class CrBit : u8 { LT = 0, GT = 1, EQ = 2, SO = 3 };

// A conditional branch: on cr field `cr`, bit `bit` is set (`ifTrue`) or clear.
struct Cond {
	CrBit bit;
	bool ifTrue;
	int cr = 0;
};

inline Cond CondEQ(int cr = 0) { return { CrBit::EQ, true, cr }; }
inline Cond CondNE(int cr = 0) { return { CrBit::EQ, false, cr }; }
inline Cond CondLT(int cr = 0) { return { CrBit::LT, true, cr }; }
inline Cond CondGE(int cr = 0) { return { CrBit::LT, false, cr }; }
inline Cond CondGT(int cr = 0) { return { CrBit::GT, true, cr }; }
inline Cond CondLE(int cr = 0) { return { CrBit::GT, false, cr }; }

struct FixupBranch {
	u8 *ptr = nullptr;
	bool conditional = false;
};

class PpcEmitter {
public:
	PpcEmitter() {}
	PpcEmitter(const u8 *codePtr, u8 *writablePtr) { SetCodePointer(codePtr, writablePtr); }
	virtual ~PpcEmitter() {}

	void SetCodePointer(const u8 *ptr, u8 *writePtr);
	const u8 *GetCodePointer() const { return code_; }
	u8 *GetWritableCodePtr() { return writable_; }
	void ReserveCodeSpace(u32 bytes);
	const u8 *AlignCode16();
	const u8 *AlignCodePage();
	void FlushIcache();
	void FlushIcacheSection(const u8 *start, const u8 *end);

	void Write32(u32 value) {
		// Native (big-endian) instruction words.
		memcpy(writable_, &value, 4);
		code_ += 4;
		writable_ += 4;
	}

	// Branches.
	FixupBranch B();
	FixupBranch BC(Cond c);
	void SetJumpTarget(const FixupBranch &branch);
	void SetJumpTarget(const FixupBranch &branch, const void *dst);
	bool BInRange(const void *dst) const;
	bool BCInRange(const void *dst) const;
	void B(const void *dst);
	void BL(const void *dst);
	// Conditional branch to a fixed target, through a skip if it's out of bc range.
	void BC(Cond c, const void *dst);
	void BLR() { Write32(0x4E800020); }
	void BCTR() { Write32(0x4E800420); }
	void BCTRL() { Write32(0x4E800421); }
	void MFLR(PpcReg r) { Write32((31u << 26) | (r << 21) | (0x100 << 11) | (339 << 1)); }
	void MTLR(PpcReg r) { Write32((31u << 26) | (r << 21) | (0x100 << 11) | (467 << 1)); }
	void MTCTR(PpcReg r) { Write32((31u << 26) | (r << 21) | (0x120 << 11) | (467 << 1)); }
	void MFCR(PpcReg r) { Write32((31u << 26) | (r << 21) | (19 << 1)); }

	// Calls a C function through CTR (works at any distance). Clobbers `scratch`.
	void QuickCallFunction(const void *func, PpcReg scratch = R12);
	// Jumps to a fixed address, through CTR if needed.
	void QuickJ(const void *dst, PpcReg scratch = R12);

	// Integer.
	void ADDI(PpcReg rd, PpcReg ra, s16 imm) { DForm(14, rd, ra, (u16)imm); }
	void ADDIS(PpcReg rd, PpcReg ra, s16 imm) { DForm(15, rd, ra, (u16)imm); }
	void LI(PpcReg rd, s16 imm) { ADDI(rd, R0, imm); }
	void LIS(PpcReg rd, s16 imm) { ADDIS(rd, R0, imm); }
	void MOVI2R(PpcReg rd, u32 imm);
	template <class T> void MOVP2R(PpcReg rd, T *p) { MOVI2R(rd, (u32)(uintptr_t)p); }
	// rd = ra + imm, any 32-bit imm. rd may equal ra; uses addis+addi.
	void ADDI32(PpcReg rd, PpcReg ra, s32 imm);

	void ADD(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 266); }
	void SUBF(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 40); }  // rd = rb - ra
	void SUB(PpcReg rd, PpcReg ra, PpcReg rb) { SUBF(rd, rb, ra); }  // rd = ra - rb
	void NEG(PpcReg rd, PpcReg ra) { XOForm(rd, ra, R0, 104); }
	void MULLW(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 235); }
	void MULHW(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 75); }
	void MULHWU(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 11); }
	// Carrying adds and subtracts, for 64-bit HI:LO.
	void ADDC(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 10); }
	void ADDE(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 138); }
	void SUBFC(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 8); }  // rd = rb - ra
	void SUBFE(PpcReg rd, PpcReg ra, PpcReg rb) { XOForm(rd, ra, rb, 136); }
	void SUBFIC(PpcReg rd, PpcReg ra, s16 imm) { DForm(8, rd, ra, (u16)imm); }

	void AND(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 28); }
	void OR(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 444); }
	void XOR(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 316); }
	void NOR(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 124); }
	void ANDC(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 60); }
	void MR(PpcReg ra, PpcReg rs) { OR(ra, rs, rs); }
	void NOT(PpcReg ra, PpcReg rs) { NOR(ra, rs, rs); }
	void ORI(PpcReg ra, PpcReg rs, u16 imm) { DForm(24, rs, ra, imm); }
	void ORIS(PpcReg ra, PpcReg rs, u16 imm) { DForm(25, rs, ra, imm); }
	void XORI(PpcReg ra, PpcReg rs, u16 imm) { DForm(26, rs, ra, imm); }
	void XORIS(PpcReg ra, PpcReg rs, u16 imm) { DForm(27, rs, ra, imm); }
	// Note: these set cr0.
	void ANDI_(PpcReg ra, PpcReg rs, u16 imm) { DForm(28, rs, ra, imm); }
	void ANDIS_(PpcReg ra, PpcReg rs, u16 imm) { DForm(29, rs, ra, imm); }
	void NOP() { ORI(R0, R0, 0); }

	void SLW(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 24); }
	void SRW(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 536); }
	void SRAW(PpcReg ra, PpcReg rs, PpcReg rb) { XLogic(ra, rs, rb, 792); }
	void SRAWI(PpcReg ra, PpcReg rs, int sh) { XLogic(ra, rs, (PpcReg)(sh & 31), 824); }
	void CNTLZW(PpcReg ra, PpcReg rs) { XLogic(ra, rs, R0, 26); }
	void EXTSB(PpcReg ra, PpcReg rs) { XLogic(ra, rs, R0, 954); }
	void EXTSH(PpcReg ra, PpcReg rs) { XLogic(ra, rs, R0, 922); }
	void RLWINM(PpcReg ra, PpcReg rs, int sh, int mb, int me) {
		Write32((21u << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | ((mb & 31) << 6) | ((me & 31) << 1));
	}
	void RLWNM(PpcReg ra, PpcReg rs, PpcReg rb, int mb, int me) {
		Write32((23u << 26) | (rs << 21) | (ra << 16) | (rb << 11) | ((mb & 31) << 6) | ((me & 31) << 1));
	}
	void SLWI(PpcReg ra, PpcReg rs, int n) { RLWINM(ra, rs, n, 0, 31 - n); }
	void SRWI(PpcReg ra, PpcReg rs, int n) { RLWINM(ra, rs, 32 - n, n, 31); }
	void ROTRWI(PpcReg ra, PpcReg rs, int n) { RLWINM(ra, rs, 32 - n, 0, 31); }
	void CLRLWI(PpcReg ra, PpcReg rs, int n) { RLWINM(ra, rs, 0, n, 31); }

	// Compares (into cr field `cr`).
	void CMPW(PpcReg ra, PpcReg rb, int cr = 0) { Write32((31u << 26) | (cr << 23) | (ra << 16) | (rb << 11) | (0 << 1)); }
	void CMPLW(PpcReg ra, PpcReg rb, int cr = 0) { Write32((31u << 26) | (cr << 23) | (ra << 16) | (rb << 11) | (32 << 1)); }
	void CMPWI(PpcReg ra, s16 imm, int cr = 0) { Write32((11u << 26) | (cr << 23) | (ra << 16) | (u16)imm); }
	void CMPLWI(PpcReg ra, u16 imm, int cr = 0) { Write32((10u << 26) | (cr << 23) | (ra << 16) | imm); }

	// Loads/stores, D-form.
	void LWZ(PpcReg rd, PpcReg ra, s16 off) { DForm(32, rd, ra, (u16)off); }
	void LBZ(PpcReg rd, PpcReg ra, s16 off) { DForm(34, rd, ra, (u16)off); }
	void LHZ(PpcReg rd, PpcReg ra, s16 off) { DForm(40, rd, ra, (u16)off); }
	void STW(PpcReg rs, PpcReg ra, s16 off) { DForm(36, rs, ra, (u16)off); }
	void STWU(PpcReg rs, PpcReg ra, s16 off) { DForm(37, rs, ra, (u16)off); }
	void STB(PpcReg rs, PpcReg ra, s16 off) { DForm(38, rs, ra, (u16)off); }
	void STH(PpcReg rs, PpcReg ra, s16 off) { DForm(44, rs, ra, (u16)off); }
	void LMW(PpcReg rd, PpcReg ra, s16 off) { DForm(46, rd, ra, (u16)off); }
	void STMW(PpcReg rs, PpcReg ra, s16 off) { DForm(47, rs, ra, (u16)off); }
	void LFD(PpcFReg fd, PpcReg ra, s16 off) { DForm(50, (PpcReg)fd, ra, (u16)off); }
	void STFD(PpcFReg fs, PpcReg ra, s16 off) { DForm(54, (PpcReg)fs, ra, (u16)off); }
	void LFS(PpcFReg fd, PpcReg ra, s16 off) { DForm(48, (PpcReg)fd, ra, (u16)off); }
	void STFS(PpcFReg fs, PpcReg ra, s16 off) { DForm(52, (PpcReg)fs, ra, (u16)off); }

	// Single precision arithmetic (A-form, primary 59).
	void FADDS(PpcFReg fd, PpcFReg fa, PpcFReg fb) { Write32((59u << 26) | ((u32)fd << 21) | ((u32)fa << 16) | ((u32)fb << 11) | (21 << 1)); }
	void FSUBS(PpcFReg fd, PpcFReg fa, PpcFReg fb) { Write32((59u << 26) | ((u32)fd << 21) | ((u32)fa << 16) | ((u32)fb << 11) | (20 << 1)); }
	void FDIVS(PpcFReg fd, PpcFReg fa, PpcFReg fb) { Write32((59u << 26) | ((u32)fd << 21) | ((u32)fa << 16) | ((u32)fb << 11) | (18 << 1)); }
	void FMULS(PpcFReg fd, PpcFReg fa, PpcFReg fc) { Write32((59u << 26) | ((u32)fd << 21) | ((u32)fa << 16) | ((u32)fc << 6) | (25 << 1)); }
	// Double precision subtract, round to single, and convert to int with truncation (saturating; NaN gives 0x80000000).
	void FSUB(PpcFReg fd, PpcFReg fa, PpcFReg fb) { Write32((63u << 26) | ((u32)fd << 21) | ((u32)fa << 16) | ((u32)fb << 11) | (20 << 1)); }
	void FRSP(PpcFReg fd, PpcFReg fb) { Write32((63u << 26) | ((u32)fd << 21) | ((u32)fb << 11) | (12 << 1)); }
	void FCTIWZ(PpcFReg fd, PpcFReg fb) { Write32((63u << 26) | ((u32)fd << 21) | ((u32)fb << 11) | (15 << 1)); }
	// Stores the low word of an FPR (fctiwz's result) at (ra|0) + rb.
	void STFIWX(PpcFReg fs, PpcReg ra, PpcReg rb) { XLoad((PpcReg)fs, ra, rb, 983); }
	// Unordered compare into a CR field: LT, GT, EQ, UN.
	void FCMPU(PpcFReg fa, PpcFReg fb, int cr = 0) { Write32((63u << 26) | ((u32)cr << 23) | ((u32)fa << 16) | ((u32)fb << 11)); }

	// Indexed, and byte-reversed (for little-endian guest memory).
	void LWZX(PpcReg rd, PpcReg ra, PpcReg rb) { XLoad(rd, ra, rb, 23); }
	void STWX(PpcReg rs, PpcReg ra, PpcReg rb) { XLoad(rs, ra, rb, 151); }
	void LBZX(PpcReg rd, PpcReg ra, PpcReg rb) { XLoad(rd, ra, rb, 87); }
	void LWBRX(PpcReg rd, PpcReg ra, PpcReg rb) { XLoad(rd, ra, rb, 534); }
	void LHBRX(PpcReg rd, PpcReg ra, PpcReg rb) { XLoad(rd, ra, rb, 790); }
	void STBX(PpcReg rs, PpcReg ra, PpcReg rb) { XLoad(rs, ra, rb, 215); }
	void STWBRX(PpcReg rs, PpcReg ra, PpcReg rb) { XLoad(rs, ra, rb, 662); }
	void STHBRX(PpcReg rs, PpcReg ra, PpcReg rb) { XLoad(rs, ra, rb, 918); }

	void TRAP() { Write32(0x7FE00008); }

protected:
	void DForm(u32 op, PpcReg rt, PpcReg ra, u16 imm) { Write32((op << 26) | (rt << 21) | (ra << 16) | imm); }
	void XOForm(PpcReg rt, PpcReg ra, PpcReg rb, u32 xo) { Write32((31u << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)); }
	void XLogic(PpcReg ra, PpcReg rs, PpcReg rb, u32 xo) { Write32((31u << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (xo << 1)); }
	void XLoad(PpcReg rt, PpcReg ra, PpcReg rb, u32 xo) { Write32((31u << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)); }

	static u32 BCBits(Cond c) {
		const u32 bo = c.ifTrue ? 12 : 4;
		const u32 bi = (u32)c.cr * 4 + (u32)c.bit;
		return (16u << 26) | (bo << 21) | (bi << 16);
	}

	const u8 *code_ = nullptr;
	u8 *writable_ = nullptr;
	const u8 *lastCacheFlushEnd_ = nullptr;
};

class PpcCodeBlock : public CodeBlock<PpcEmitter> {
private:
	void PoisonMemory(int offset, int end) override;
};

}  // namespace PpcGen
