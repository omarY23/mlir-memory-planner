#include "LifetimeAnalysis.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace mlir;

std::vector<Buffer> analyzeLifetimes(ModuleOp module) {
    auto functions = module.getOps<func::FuncOp>();
    if (!llvm::hasSingleElement(functions) || !(*functions.begin()).getBody().hasOneBlock())
        throw std::runtime_error("Expected one function with one block");

    auto& block = (*functions.begin()).getBody().front();
    llvm::DenseMap<Operation*, std::size_t> position;
    std::size_t index = 0;
    for (auto& op : block)
        position[&op] = index++;

    std::vector<Buffer> buffers;
    for (auto alloc : block.getOps<memref::AllocOp>()) {
        auto type = alloc.getType();
        if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
            type.getMemorySpace() || !type.getElementType().isF32())
            throw std::runtime_error("Expected dense static f32 buffers in default memory");

        std::size_t bytes = sizeof(float);
        for (auto dim : type.getShape()) {
            if (!dim || bytes > std::numeric_limits<std::size_t>::max() / dim)
                throw std::runtime_error("Empty or oversized buffer");
            bytes *= dim;
        }

        // SSA users can appear in any order. A free is not a data access.
        const auto start = position.lookup(alloc.getOperation());
        auto last = start;
        auto release = index;
        for (Operation* user : alloc.getResult().getUsers()) {
            if (user->getBlock() != &block)
                throw std::runtime_error("Nested buffer use is unsupported");
            if (isa<memref::DeallocOp>(user)) {
                if (release != index)
                    throw std::runtime_error("Duplicate deallocation");
                release = position.lookup(user);
                continue;
            }
            auto name = user->getName().getStringRef();
            if (!isa<memref::LoadOp, memref::StoreOp, memref::CopyOp>(user) &&
                name != "linalg.fill" && name != "linalg.matmul" && name != "linalg.generic")
                throw std::runtime_error("Unsupported buffer use: " + name.str());
            last = std::max(last, position.lookup(user));
        }
        if (release <= last)
            throw std::runtime_error("Buffer accessed after deallocation");
        buffers.push_back({buffers.size(), bytes, {start, last}, alloc.getAlignment().value_or(1)});
    }
    return buffers;
}
