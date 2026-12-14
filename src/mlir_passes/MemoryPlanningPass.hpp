#pragma once

#include "MemoryPlanner.hpp"
#include "mlir/IR/BuiltinOps.h"

MemoryPlan planModule(mlir::ModuleOp module, const std::vector<Buffer>& buffers);
bool rewriteMemory(mlir::ModuleOp module);
