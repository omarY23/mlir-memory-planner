#include "MemoryPlanningPass.hpp"
#include "LifetimeAnalysis.hpp"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;

static Block& body(ModuleOp module) {
    return (*module.getOps<func::FuncOp>().begin()).getBody().front();
}

// Direct SSA replacement requires identical types, even for equal byte sizes.
MemoryPlan planModule(ModuleOp module, const std::vector<Buffer>& buffers) {
    llvm::MapVector<Type, std::vector<Buffer>> groups;
    size_t id = 0;
    for (auto alloc : body(module).getOps<memref::AllocOp>())
        groups[alloc.getType()].push_back(buffers.at(id++));

    MemoryPlan result;
    for (const auto& group : groups) {
        auto plan = planMemory(group.second);
        for (auto [buffer, slot] : plan.slotForBuffer)
            result.slotForBuffer[buffer] = result.slots.size() + slot;
        result.slots.insert(result.slots.end(), plan.slots.begin(), plan.slots.end());
    }
    return result;
}

namespace {
struct MemoryPlanningPass : PassWrapper<MemoryPlanningPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MemoryPlanningPass)

    void runOnOperation() override {
        auto module = getOperation();
        MemoryPlan plan;
        try {
            plan = planModule(module, analyzeLifetimes(module));
        } catch (const std::exception& error) {
            module.emitError(error.what());
            return signalPassFailure();
        }

        auto& block = body(module);
        std::vector<Value> owners(plan.slots.size());
        std::vector<Operation*> releases(plan.slots.size(), nullptr);
        size_t id = 0;
        for (auto alloc : llvm::make_early_inc_range(block.getOps<memref::AllocOp>())) {
            auto slot = plan.slotForBuffer.at(id++);
            auto value = alloc.getResult();
            Operation* release = nullptr;
            for (auto* user : value.getUsers())
                if (isa<memref::DeallocOp>(user))
                    release = user;

            if (!owners[slot]) {
                owners[slot] = value;
                releases[slot] = release;
                continue;
            }

            // Keep one free after all users, even if the owner was freed early.
            if (release && releases[slot])
                release->erase();
            else if (release)
                releases[slot] = release;
            if (releases[slot])
                releases[slot]->moveBefore(block.getTerminator());
            value.replaceAllUsesWith(owners[slot]);
            alloc.erase();
        }
    }
};
}

bool rewriteMemory(ModuleOp module) {
    PassManager manager(module.getContext());
    manager.addPass(std::make_unique<MemoryPlanningPass>());
    return succeeded(manager.run(module));
}
