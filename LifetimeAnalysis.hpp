#pragma once

#include "Buffer.hpp"
#include <vector>

namespace mlir { class ModuleOp; }

// Throws std::runtime_error if a lifetime cannot be determined safely.
std::vector<Buffer> analyzeLifetimes(mlir::ModuleOp module);
