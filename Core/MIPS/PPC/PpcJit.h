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

// IR to 32-bit PowerPC (Wii U Espresso). First stage: no register cache, guest registers live in
// MIPSState and every op loads and stores them. Ops without a native version call the IR
// interpreter for that one instruction.

#pragma once

#include <string>
#include <vector>

#include "Common/PpcEmitter.h"
#include "Core/MIPS/IR/IRJit.h"
#include "Core/MIPS/IR/IRNativeCommon.h"
#include "Core/MIPS/JitCommon/JitState.h"
#include "Core/MIPS/JitCommon/JitCommon.h"

namespace MIPSComp {

class PpcJitBackend : public PpcGen::PpcCodeBlock, public IRNativeBackend {
public:
	PpcJitBackend(JitOptions &jo);
	~PpcJitBackend();

	bool DescribeCodePtr(const u8 *ptr, std::string &name) const override;

	void GenerateFixedCode(MIPSState *mipsState) override;
	bool CompileBlock(int block_num, u32 startPC, const IRInst *instructions, int count) override;
	void ClearAllBlocks() override;
	void InvalidateBlock(int block_num) override;

	void GetFixedCodeLabels(std::vector<IRNativeFixedCodeLabel> &labels) const override;

	const CodeBlockCommon &CodeBlock() const override {
		return *this;
	}

private:
	void OverwriteExit(int srcOffset, int len, int block_num) override;

	void CompIR_Arith(IRInst inst) override;
	void CompIR_Assign(IRInst inst) override;
	void CompIR_Basic(IRInst inst) override;
	void CompIR_Bits(IRInst inst) override;
	void CompIR_Breakpoint(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Compare(IRInst inst) override;
	void CompIR_CondAssign(IRInst inst) override;
	void CompIR_CondStore(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Div(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Exit(IRInst inst) override;
	void CompIR_ExitIf(IRInst inst) override;
	void CompIR_FArith(IRInst inst) override;
	void CompIR_FAssign(IRInst inst) override;
	void CompIR_FCompare(IRInst inst) override;
	void CompIR_FCondAssign(IRInst inst) override;
	void CompIR_FCvt(IRInst inst) override;
	void CompIR_FLoad(IRInst inst) override;
	void CompIR_FRound(IRInst inst) override;
	void CompIR_FSat(IRInst inst) override;
	void CompIR_FSpecial(IRInst inst) override;
	void CompIR_FStore(IRInst inst) override;
	void CompIR_Generic(IRInst inst) override;
	void CompIR_HiLo(IRInst inst) override;
	void CompIR_Interpret(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Load(IRInst inst) override;
	PpcGen::FixupBranch BranchIfDepthMirror(PpcGen::PpcReg addrReg, s32 offset);
	void CompIR_LoadShift(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Logic(IRInst inst) override;
	void CompIR_Mult(IRInst inst) override;
	void CompIR_RoundingMode(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Shift(IRInst inst) override;
	void CompIR_Store(IRInst inst) override;
	void CompIR_StoreShift(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_System(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_Transfer(IRInst inst) override;
	void CompIR_VecArith(IRInst inst) override;
	void CompIR_VecAssign(IRInst inst) override;
	void CompIR_VecHoriz(IRInst inst) override;
	void CompIR_VecLoad(IRInst inst) override;
	void CompIR_VecPack(IRInst inst) override { CompIR_Generic(inst); }
	void CompIR_VecStore(IRInst inst) override;
	void CompIR_ValidateAddress(IRInst inst) override { CompIR_Generic(inst); }

	void LoadGPR(PpcGen::PpcReg r, IRReg ir);
	// The register cache: guest GPRs (and the IR temps) live in r14-r27 within a block. Every op's GPR
	// operands are mapped before it's compiled, so code inside an op, branches and all, never changes
	// which host register holds what.
	void MapOperands(const IRInst &inst);
	// The register holding ir: its cached one, or `scratch` with the value loaded into it.
	PpcGen::PpcReg SrcGPR(IRReg ir, PpcGen::PpcReg scratch);
	// Where to compute ir into: its cached register (marked dirty), or `scratch`. Pass the result to
	// FinishDest after writing it.
	PpcGen::PpcReg DestGPR(IRReg ir, PpcGen::PpcReg scratch);
	void FinishDest(PpcGen::PpcReg r, IRReg ir);
	// Stores dirty cached registers to MIPSState and leaves the cache as it was: for exit paths.
	void WriteBackGPRs();
	// Stores dirty cached registers and marks them clean.
	void FlushGPRs();
	// Forgets the cache: after something that may have changed MIPSState.
	void DiscardGPRs();
	int CachedHost(IRReg ir) const;
	// FPRs (and VFPU registers, after them) as raw bits through a GPR, or as floats.
	void LoadFPRBits(PpcGen::PpcReg r, IRReg ir);
	void StoreFPRBits(PpcGen::PpcReg r, IRReg ir);
	void LoadFPR(PpcGen::PpcFReg f, IRReg ir);
	void StoreFPR(PpcGen::PpcFReg f, IRReg ir);
	void StoreGPR(PpcGen::PpcReg r, IRReg ir);
	// Host address of the guest address in `addrReg` plus `offset`, as the index for an indexed
	// access off MEMBASEREG. Returns the register holding it.
	PpcGen::PpcReg GuestAddress(PpcGen::PpcReg addrReg, s32 offset, PpcGen::PpcReg temp);
	void WriteConstExit(uint32_t pc);
	// One IR instruction, checked against the interpreter in diagnostic builds (PPC_JIT_VERIFY).
	void CompileInst(const IRInst &inst);
	// f[dest] = func(f[src]), a float(float) C function.
	void CallFloatFunc(const void *func, IRReg dest, IRReg src);
	void SaveDowncount();
	void LoadDowncount();

	JitOptions &jo;

	const u8 *outerLoop_ = nullptr;
	const u8 *outerLoopPCInR3_ = nullptr;
	const u8 *dispatcherCheckCoreState_ = nullptr;
	const u8 *dispatcherPCInR3_ = nullptr;
	const u8 *dispatcherNoCheck_ = nullptr;

	int jitStartOffset_ = 0;
	int compilingBlockNum_ = -1;
	// Set when the last IR instruction went through the interpreter (CompIR_Generic).
	bool lastGeneric_ = false;
	int logBlocks_ = 0;

	static constexpr int NUM_CACHE_REGS = 14;  // r14-r27
	struct CachedGPR {
		IRReg ir;
		bool used;
		bool dirty;
		int lastUse;
	};
	CachedGPR cache_[NUM_CACHE_REGS]{};
	int opIndex_ = 0;
};

class PpcJit : public IRNativeJit {
public:
	PpcJit(MIPSState *mipsState)
		: IRNativeJit(mipsState), ppcBackend_(jo) {
		Init(ppcBackend_);
	}

private:
	PpcJitBackend ppcBackend_;
};

}  // namespace MIPSComp
