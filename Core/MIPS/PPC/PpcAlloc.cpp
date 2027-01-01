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

// Whole-block register allocation for the PowerPC JIT, by CafeJIT (Core/MIPS/PPC/cafejit).
//
// The block's IR becomes CafeJIT's SSA form, which forwards values between instructions, drops dead
// stores to MIPSState and keeps the rest in r7-r12, r14-r26 and f4-f25. Integer work, memory accesses
// and basic float arithmetic are expressed there. Everything else (float compares, calls, exits) is a
// "raw" op: PpcJitBackend's usual CompIR_ function emits it, working on MIPSState, and here we only
// say which parts of MIPSState it reads and writes.

#include "ppsspp_config.h"

#if PPSSPP_ARCH(POWERPC)

#include <cstddef>

#include "Core/MemMap.h"
#include "Core/MIPS/IR/IRInst.h"
#include "Core/MIPS/MIPSVFPUUtils.h"
#include "Core/MIPS/PPC/PpcAlloc.h"
#include "Core/MIPS/PPC/PpcJit.h"

namespace MIPSComp {

using cafejit::Builder;
using cafejit::RawEffects;
using cafejit::Value;

static_assert(offsetof(MIPSState, r) == 0 && offsetof(MIPSState, f) == 32 * 4, "expected r, then f");
static_assert(offsetof(MIPSState, t) == 192 * 4 && offsetof(MIPSState, vt) == 224 * 4, "unexpected IR temp offsets");
static_assert(offsetof(MIPSState, vfpuCtrl) == 208 * 4 && offsetof(MIPSState, lo) == IRREG_LO * 4, "unexpected control reg offsets");
static_assert(PpcJitBackend::SPILL_SLOTS == cafejit::ppc::kSpillSlots, "the dispatcher's frame must hold the spills");

namespace {

constexpr u32 F_BASE = 32;
constexpr u32 CTRL_BASE = 208;

// Adds the registers an operand of this type covers. False if it isn't a plain register set.
bool AddOperand(cafejit::RangeList &list, char type, int reg) {
	switch (type) {
	case 'G': list.add(reg * 4, 4); return true;
	case 'F': list.add((F_BASE + reg) * 4, 4); return true;
	case '2': list.add((F_BASE + reg) * 4, 8); return true;
	case 'V': list.add((F_BASE + reg) * 4, 16); return true;
	case 'M': list.add((F_BASE + reg) * 4, 64); return true;
	// Immediates and constants.
	case 'C': case 'c': case 'I': case 's': case 'v': case '\0': return true;
	default: return false;
	}
}

// What an instruction does to MIPSState, or a full barrier when that's not certain.
RawEffects EffectsOf(const IRInst &inst) {
	RawEffects e;
	const IRMeta *meta = GetIRMeta(inst.op);
	if (!meta || (meta->flags & (IRFLAG_EXIT | IRFLAG_BARRIER)) != 0)
		return e;

	char types[4]{};
	for (int i = 0; i < 4 && meta->types[i]; i++)
		types[i] = meta->types[i];

	bool writesCC = false, readsCC = false, writesFpCond = false;
	switch (inst.op) {
	case IROp::FCmp:
		writesFpCond = true;
		types[0] = 'I';
		break;
	case IROp::FCmpVfpuBit:
	case IROp::Vec4CmpVfpu:
		// Merges bits into the register.
		readsCC = writesCC = true;
		break;
	case IROp::Load32Linked:
	case IROp::Store32Conditional:
	case IROp::FpCtrlFromReg:
	case IROp::FpCtrlToReg:
	case IROp::ApplyRoundingMode:
	case IROp::RestoreRoundingMode:
	case IROp::UpdateRoundingMode:
	case IROp::LogIRBlock:
		return e;
	default:
		break;
	}

	cafejit::RangeList reads, writes;
	if (!AddOperand(reads, types[1], inst.src1) || !AddOperand(reads, types[2], inst.src2))
		return e;
	if ((meta->flags & (IRFLAG_SRC3 | IRFLAG_SRC3DST)) != 0 && !AddOperand(reads, types[0], inst.src3))
		return e;
	if ((meta->flags & IRFLAG_SRC3) == 0 && !AddOperand(writes, types[0], inst.dest))
		return e;
	if (readsCC)
		reads.add(IRREG_VFPU_CC * 4, 4);
	if (writesCC)
		writes.add(IRREG_VFPU_CC * 4, 4);
	if (writesFpCond)
		writes.add(IRREG_FPCOND * 4, 4);
	e.barrier = false;
	e.reads = reads;
	e.writes = writes;
	return e;
}

cafejit::Op FloatOp(IROp op) {
	switch (op) {
	case IROp::FAdd: case IROp::Vec4Add: return cafejit::Op::FAdd;
	case IROp::FSub: case IROp::Vec4Sub: return cafejit::Op::FSub;
	case IROp::FDiv: case IROp::Vec4Div: return cafejit::Op::FDiv;
	default: return cafejit::Op::FMul;
	}
}

struct Translator {
	enum : u8 { BITS = 1, FLOAT = 2 };
	Builder b;
	u8 held[TOTAL_MAPPABLE_IRREGS]{};

	explicit Translator(cafejit::Block &block) : b(nullptr, block, ~0U) {}

	Value G(int reg) { return reg == MIPS_REG_ZERO ? b.imm(0) : b.get32(reg * 4); }
	void SetG(int reg, Value v) {
		if (reg != MIPS_REG_ZERO)
			b.set32(reg * 4, v);
	}

	// Float registers can be held as bits in a GPR (from a load, say) or as a float in an FPR. Changing
	// from one to the other goes through memory, so remember what's at hand to move them around as is.
	Value F(int reg) {
		held[reg] |= BITS;
		return b.get32((F_BASE + reg) * 4);
	}
	void SetF(int reg, Value v) {
		held[reg] = BITS;
		b.set32((F_BASE + reg) * 4, v);
	}
	Value FP(int reg) {
		held[reg] |= FLOAT;
		return b.getf((F_BASE + reg) * 4);
	}
	void SetFP(int reg, Value v) {
		held[reg] = FLOAT;
		b.setf((F_BASE + reg) * 4, v);
	}
	bool PreferFloat(int reg) const { return held[reg] != BITS; }
	// Reads the sources before anything is written.
	struct Lane {
		Value v;
		bool fp;
	};
	Lane Read(int reg) {
		const bool fp = PreferFloat(reg);
		return { fp ? FP(reg) : F(reg), fp };
	}
	void Write(int reg, const Lane &l) {
		if (l.fp)
			SetFP(reg, l.v);
		else
			SetF(reg, l.v);
	}
	Lane Neg(Lane l) {
		l.v = l.fp ? b.un(cafejit::Op::FNeg, l.v) : l.v ^ 0x80000000;
		return l;
	}
	Lane Abs(Lane l) {
		l.v = l.fp ? b.un(cafejit::Op::FAbs, l.v) : l.v & 0x7FFFFFFF;
		return l;
	}

	// An index off the memory base, as PpcJitBackend::GuestAddress().
	Value Address(const IRInst &inst) { return (G(inst.src1) + inst.constant) & (u32)Memory::MEMVIEW32_MASK; }

	void SetHiLo(Value lo, Value hi) {
		b.set32(IRREG_LO * 4, lo);
		b.set32(IRREG_HI * 4, hi);
	}

	// vfpu_minmax_key(): 0 for zeros and denormals, else the bits made to order as signed ints.
	Value MinMaxKey(Value x) {
		return b.select((x & 0x7F800000).eq(0), b.imm(0), x ^ (x.sar(31) >> 1));
	}

	void Raw(const IRInst &inst, int index) {
		RawEffects e = EffectsOf(inst);
		e.id = index;
		b.raw(e);
		if (e.barrier)
			memset(held, 0, sizeof(held));
		for (const cafejit::Range &w : e.writes) {
			for (u32 reg = w.off / 4; reg < (w.off + w.len) / 4; reg++) {
				if (reg >= F_BASE)
					held[reg - F_BASE] = 0;
			}
		}
	}

	// Returns false for the instructions left to PpcJitBackend.
	bool Inst(const IRInst &inst, int index);
};

bool Translator::Inst(const IRInst &inst, int index) {
	const u32 c = inst.constant;
	switch (inst.op) {
	case IROp::Nop: return true;
	case IROp::SetConst: SetG(inst.dest, b.imm(c)); return true;
	case IROp::SetConstF: SetF(inst.dest, b.imm(c)); return true;
	case IROp::Mov: SetG(inst.dest, G(inst.src1)); return true;

	case IROp::Add: SetG(inst.dest, G(inst.src1) + G(inst.src2)); return true;
	case IROp::Sub: SetG(inst.dest, G(inst.src1) - G(inst.src2)); return true;
	case IROp::And: SetG(inst.dest, G(inst.src1) & G(inst.src2)); return true;
	case IROp::Or: SetG(inst.dest, G(inst.src1) | G(inst.src2)); return true;
	case IROp::Xor: SetG(inst.dest, G(inst.src1) ^ G(inst.src2)); return true;
	case IROp::Neg: SetG(inst.dest, b.imm(0) - G(inst.src1)); return true;
	case IROp::Not: SetG(inst.dest, ~G(inst.src1)); return true;
	case IROp::AddConst: SetG(inst.dest, G(inst.src1) + c); return true;
	case IROp::SubConst: SetG(inst.dest, G(inst.src1) - c); return true;
	case IROp::AndConst: SetG(inst.dest, G(inst.src1) & c); return true;
	case IROp::OrConst: SetG(inst.dest, G(inst.src1) | c); return true;
	case IROp::XorConst: SetG(inst.dest, G(inst.src1) ^ c); return true;

	// Shift amounts are taken modulo 32.
	case IROp::Shl: SetG(inst.dest, G(inst.src1) << G(inst.src2)); return true;
	case IROp::Shr: SetG(inst.dest, G(inst.src1) >> G(inst.src2)); return true;
	case IROp::Sar: SetG(inst.dest, G(inst.src1).sar(G(inst.src2))); return true;
	case IROp::Ror: SetG(inst.dest, G(inst.src1).rotr(G(inst.src2))); return true;
	case IROp::ShlImm: SetG(inst.dest, G(inst.src1) << (u32)inst.src2); return true;
	case IROp::ShrImm: SetG(inst.dest, G(inst.src1) >> (u32)inst.src2); return true;
	case IROp::SarImm: SetG(inst.dest, G(inst.src1).sar((u32)inst.src2)); return true;
	case IROp::RorImm: SetG(inst.dest, G(inst.src1).rotr((u32)inst.src2)); return true;

	case IROp::Slt: SetG(inst.dest, G(inst.src1).lts(G(inst.src2))); return true;
	case IROp::SltU: SetG(inst.dest, G(inst.src1).ltu(G(inst.src2))); return true;
	case IROp::SltConst: SetG(inst.dest, G(inst.src1).lts(c)); return true;
	case IROp::SltUConst: SetG(inst.dest, G(inst.src1).ltu(c)); return true;
	case IROp::Clz: SetG(inst.dest, b.clz(G(inst.src1))); return true;
	case IROp::Ext8to32: SetG(inst.dest, G(inst.src1).sext8()); return true;
	case IROp::Ext16to32: SetG(inst.dest, G(inst.src1).sext16()); return true;
	case IROp::BSwap32: SetG(inst.dest, b.bswap(G(inst.src1))); return true;
	case IROp::BSwap16: SetG(inst.dest, b.bswap(G(inst.src1)).rotr(16U)); return true;

	case IROp::MovZ: SetG(inst.dest, b.select(G(inst.src1).eq(0), G(inst.src2), G(inst.dest))); return true;
	case IROp::MovNZ: SetG(inst.dest, b.select(G(inst.src1).ne(0), G(inst.src2), G(inst.dest))); return true;
	case IROp::Max: SetG(inst.dest, b.select(G(inst.src2).lts(G(inst.src1)), G(inst.src1), G(inst.src2))); return true;
	case IROp::Min: SetG(inst.dest, b.select(G(inst.src1).lts(G(inst.src2)), G(inst.src1), G(inst.src2))); return true;

	case IROp::MtLo: b.set32(IRREG_LO * 4, G(inst.src1)); return true;
	case IROp::MtHi: b.set32(IRREG_HI * 4, G(inst.src1)); return true;
	case IROp::MfLo: SetG(inst.dest, b.get32(IRREG_LO * 4)); return true;
	case IROp::MfHi: SetG(inst.dest, b.get32(IRREG_HI * 4)); return true;

	case IROp::Mult: case IROp::MultU:
	case IROp::Madd: case IROp::MaddU:
	case IROp::Msub: case IROp::MsubU:
	{
		const bool isSigned = inst.op == IROp::Mult || inst.op == IROp::Madd || inst.op == IROp::Msub;
		Value x = G(inst.src1), y = G(inst.src2);
		Value lo = x * y;
		Value hi = isSigned ? b.mulhs(x, y) : b.mulhu(x, y);
		if (inst.op == IROp::Madd || inst.op == IROp::MaddU) {
			Value sum = b.get32(IRREG_LO * 4) + lo;
			hi = b.get32(IRREG_HI * 4) + hi + sum.ltu(lo);
			lo = sum;
		} else if (inst.op == IROp::Msub || inst.op == IROp::MsubU) {
			Value old = b.get32(IRREG_LO * 4);
			hi = b.get32(IRREG_HI * 4) - hi - old.ltu(lo);
			lo = old - lo;
		}
		SetHiLo(lo, hi);
		return true;
	}

	case IROp::Div:
	{
		// CafeJIT defines INT_MIN / -1 as INT_MIN remainder 0, and x % 0 as x, as the PSP has them.
		Value x = G(inst.src1), y = G(inst.src2);
		Value byZero = b.select(x.lts(0), b.imm(1), b.imm(~0U));
		SetHiLo(b.select(y.eq(0), byZero, b.divs(x, y)), b.rems(x, y));
		return true;
	}
	case IROp::DivU:
	{
		Value x = G(inst.src1), y = G(inst.src2);
		Value byZero = b.select(x.ltu(0x10000), b.imm(0xFFFF), b.imm(~0U));
		SetHiLo(b.select(y.eq(0), byZero, x / y), x % y);
		return true;
	}

	case IROp::Load8: SetG(inst.dest, b.load8(Address(inst))); return true;
	case IROp::Load8Ext: SetG(inst.dest, b.load8(Address(inst)).sext8()); return true;
	case IROp::Load32: SetG(inst.dest, b.load32(Address(inst))); return true;
	case IROp::LoadFloat: SetF(inst.dest, b.load32(Address(inst))); return true;
	case IROp::Store8: b.store8(Address(inst), G(inst.src3)); return true;
	case IROp::Store32: b.store32(Address(inst), G(inst.src3)); return true;
	case IROp::StoreFloat: b.store32(Address(inst), F(inst.src3)); return true;
	case IROp::Load16:
	case IROp::Load16Ext:
	case IROp::Store16:
		if (Memory::DepthMirrorsActive())
			return false;
		if (inst.op == IROp::Load16)
			SetG(inst.dest, b.load16(Address(inst)));
		else if (inst.op == IROp::Load16Ext)
			SetG(inst.dest, b.load16(Address(inst)).sext16());
		else
			b.store16(Address(inst), G(inst.src3));
		return true;
	case IROp::LoadVec4:
	{
		Value addr = Address(inst);
		for (u32 i = 0; i < 4; i++)
			SetF(inst.dest + i, b.load32(addr + i * 4));
		return true;
	}
	case IROp::StoreVec4:
	{
		Value addr = Address(inst);
		for (u32 i = 0; i < 4; i++)
			b.store32(addr + i * 4, F(inst.src3 + i));
		return true;
	}

	// Float ops that are only about bits.
	case IROp::FMov: Write(inst.dest, Read(inst.src1)); return true;
	case IROp::FNeg: Write(inst.dest, Neg(Read(inst.src1))); return true;
	case IROp::FAbs: Write(inst.dest, Abs(Read(inst.src1))); return true;

	case IROp::FAdd:
	case IROp::FSub:
	case IROp::FMul:
	case IROp::FDiv:
		SetFP(inst.dest, b.bin(FloatOp(inst.op), FP(inst.src1), FP(inst.src2)));
		return true;
	case IROp::Vec4Add:
	case IROp::Vec4Sub:
	case IROp::Vec4Mul:
	case IROp::Vec4Div:
	case IROp::Vec4Scale:
	{
		const bool scale = inst.op == IROp::Vec4Scale;
		Value v[4];
		for (int i = 0; i < 4; i++)
			v[i] = b.bin(FloatOp(inst.op), FP(inst.src1 + i), FP(inst.src2 + (scale ? 0 : i)));
		for (int i = 0; i < 4; i++)
			SetFP(inst.dest + i, v[i]);
		return true;
	}
	case IROp::FSign:
	{
		Value x = F(inst.src1);
		SetF(inst.dest, b.select((x & 0x7F800000).eq(0), b.imm(0), (x & 0x80000000) | 0x3F800000));
		return true;
	}
	case IROp::FMin:
	case IROp::FMax:
	{
		Value x = F(inst.src1), y = F(inst.src2);
		Value kx = MinMaxKey(x), ky = MinMaxKey(y);
		SetF(inst.dest, b.select(inst.op == IROp::FMin ? kx.lts(ky) : ky.lts(kx), x, y));
		return true;
	}
	case IROp::FMovFromGPR: SetF(inst.dest, G(inst.src1)); return true;
	case IROp::FMovToGPR: SetG(inst.dest, F(inst.src1)); return true;
	case IROp::FpCondFromReg: b.set32(IRREG_FPCOND * 4, G(inst.src1)); return true;
	case IROp::FpCondToReg: SetG(inst.dest, b.get32(IRREG_FPCOND * 4)); return true;
	case IROp::VfpuCtrlToReg: SetG(inst.dest, b.get32((CTRL_BASE + inst.src1) * 4)); return true;
	case IROp::SetCtrlVFPU: b.set32((CTRL_BASE + inst.dest) * 4, b.imm(c)); return true;
	case IROp::SetCtrlVFPUReg: b.set32((CTRL_BASE + inst.dest) * 4, G(inst.src1)); return true;
	case IROp::SetCtrlVFPUFReg: b.set32((CTRL_BASE + inst.dest) * 4, F(inst.src1)); return true;
	case IROp::FCmovVfpuCC:
	{
		Value bit = b.get32(IRREG_VFPU_CC * 4).bits(inst.src2 & 0xF, 1);
		SetF(inst.dest, b.select(bit.eq((u32)inst.src2 >> 7), F(inst.src1), F(inst.dest)));
		return true;
	}
	case IROp::FCmpVfpuAggregate:
	{
		const u32 mask = inst.dest;
		Value cc = b.get32(IRREG_VFPU_CC * 4);
		Value hit = cc & mask;
		b.set32(IRREG_VFPU_CC * 4, (cc & ~0x30U) | hit.ne(0) << 4U | hit.eq(mask) << 5U);
		return true;
	}

	case IROp::Vec4Mov:
	case IROp::Vec4Neg:
	case IROp::Vec4Abs:
	case IROp::Vec4Shuffle:
	case IROp::Vec4Blend:
	{
		// Read all four first: the destination can overlap a source.
		Lane v[4];
		for (int i = 0; i < 4; i++) {
			if (inst.op == IROp::Vec4Shuffle)
				v[i] = Read(inst.src1 + Vec4ShuffleLane(inst.src2, i));
			else if (inst.op == IROp::Vec4Blend)
				v[i] = Read((((c >> i) & 1) ? inst.src2 : inst.src1) + i);
			else
				v[i] = Read(inst.src1 + i);
			if (inst.op == IROp::Vec4Neg)
				v[i] = Neg(v[i]);
			else if (inst.op == IROp::Vec4Abs)
				v[i] = Abs(v[i]);
		}
		for (int i = 0; i < 4; i++)
			Write(inst.dest + i, v[i]);
		return true;
	}
	case IROp::Vec4Init:
	{
		if (inst.src1 > (int)Vec4Init::Set_0001)
			return false;
		const Vec4Init init = (Vec4Init)inst.src1;
		for (int i = 0; i < 4; i++) {
			u32 bits = 0;
			if (init == Vec4Init::AllONE || (int)init == (int)Vec4Init::Set_1000 + i)
				bits = 0x3F800000;
			else if (init == Vec4Init::AllMinusONE)
				bits = 0xBF800000;
			SetF(inst.dest + i, b.imm(bits));
		}
		return true;
	}

	case IROp::SetPC: b.set32(offsetof(MIPSState, pc), G(inst.src1)); return true;
	case IROp::SetPCConst: b.set32(offsetof(MIPSState, pc), b.imm(c)); return true;
	case IROp::Downcount:
	{
		// Only touches DOWNCOUNTREG.
		RawEffects e;
		e.id = index;
		e.barrier = false;
		e.clobbers = false;
		b.raw(e);
		return true;
	}

	case IROp::ExitToConst:
	case IROp::ExitToPC:
		b.exit(index);
		return true;
	case IROp::ExitToReg: b.exit_indirect(G(inst.src1), index); return true;
	case IROp::ExitToConstIfEq: b.exit_if(G(inst.src1).eq(G(inst.src2)), index); return true;
	case IROp::ExitToConstIfNeq: b.exit_if(G(inst.src1).ne(G(inst.src2)), index); return true;
	case IROp::ExitToConstIfGtZ: b.exit_if(G(inst.src1).ges(1), index); return true;
	case IROp::ExitToConstIfGeZ: b.exit_if(G(inst.src1).ges(0), index); return true;
	case IROp::ExitToConstIfLtZ: b.exit_if(G(inst.src1).lts(0), index); return true;
	case IROp::ExitToConstIfLeZ: b.exit_if(G(inst.src1).lts(1), index); return true;

	default:
		return false;
	}
}

}  // namespace

void PpcJitBackend::CompileRaw(const IRInst &inst) {
	switch (inst.op) {
	case IROp::ExitToConst:
	case IROp::ExitToConstIfEq:
	case IROp::ExitToConstIfNeq:
	case IROp::ExitToConstIfGtZ:
	case IROp::ExitToConstIfGeZ:
	case IROp::ExitToConstIfLtZ:
	case IROp::ExitToConstIfLeZ:
		// The condition, if any, has been checked.
		WriteConstExit(inst.constant);
		break;
	case IROp::ExitToReg:
		// The target is in R3 already.
		QuickJ(dispatcherPCInR3_);
		break;
	default:
		CompileIRInst(inst);
		break;
	}
}

// Lets CompIR_ functions and exits write through the emitter as usual, so their offsets are right,
// and hands the words to CafeJIT, which patches its own branches around them.
class PpcRawEmitter : public cafejit::RawEmitter {
public:
	PpcRawEmitter(PpcJitBackend &jit, const IRInst *instructions) : jit_(jit), instructions_(instructions) {}

	void emit_raw(uint32_t id, uint32_t base, std::vector<uint32_t> &out) override {
		CatchUp(out);
		const u8 *start = jit_.GetWritableCodePtr();
		jit_.CompileRaw(instructions_[id]);
		const size_t words = (jit_.GetWritableCodePtr() - start) / 4;
		out.resize(written_ + words);
		memcpy(&out[written_], start, words * 4);
		written_ = out.size();
	}

	void CatchUp(const std::vector<uint32_t> &out) {
		for (; written_ < out.size(); written_++)
			jit_.Write32(out[written_]);
	}

private:
	PpcJitBackend &jit_;
	const IRInst *instructions_;
	size_t written_ = 0;
};

bool PpcJitBackend::CompileAllocated(const IRInst *instructions, int count, std::vector<const u8 *> &addresses) {
	// Instructions are numbered in 16 bits. No real block comes close.
	if (count > 4096)
		return false;
	if (!alloc_)
		alloc_ = std::make_unique<PpcAllocState>();
	cafejit::Block &block = alloc_->block;
	block.ir.clear();
	block.raws.clear();
	Translator t(block);
	for (int i = 0; i < count && !t.b.ended(); ++i) {
		t.b.tag(i);
		if (!t.Inst(instructions[i], i))
			t.Raw(instructions[i], i);
	}
	// A conditional exit of the interpreter's can be last in principle, but the frontend always adds one.
	if (!t.b.ended())
		return false;

	// The IR's temporaries mean nothing once the block is left.
	cafejit::OptimizeOptions opt;
	opt.temps.add(offsetof(MIPSState, t), sizeof(MIPSState::t));
	opt.temps.add(offsetof(MIPSState, vt), sizeof(MIPSState::vt));
	alloc_->optimizer.run(block, opt);

	// Everything is a handful of words but raw ops, which are bounded as in CompileBlock.
	const u8 *start = GetCodePtr();
	u8 *writable = GetWritableCodePtr();
	PpcRawEmitter raw(*this, instructions);
	cafejit::Target target;
	target.raw = &raw;
	cafejit::Codegen &gen = alloc_->codegen;
	if (!gen.run(target, block, (u32)(uintptr_t)start)) {
		// Too many values at once. It gives up before emitting anything.
		_assert_msg_(GetCodePtr() == start, "PPC JIT: CafeJIT gave up halfway");
		return false;
	}
	raw.CatchUp(gen.out);
	// Again, now with the branches patched.
	memcpy(writable, gen.out.data(), gen.out.size() * 4);

	size_t next = 0;
	const u8 *at = start;
	for (int i = 0; i < count; ++i) {
		while (next < gen.tags.size() && gen.tags[next].first <= i)
			at = start + gen.tags[next++].second * 4;
		addresses.push_back(at);
	}
	return true;
}

}  // namespace MIPSComp

#endif  // PPSSPP_ARCH(POWERPC)
