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

#pragma once

#include "Core/MIPS/PPC/cafejit/codegen.h"

namespace MIPSComp {

// CafeJIT's working memory, kept between blocks so compiling one rarely allocates.
struct PpcAllocState {
	cafejit::Block block;
	cafejit::Optimizer optimizer;
	cafejit::Codegen codegen;
};

}  // namespace MIPSComp
