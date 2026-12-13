#include "LifetimeAnalysis.hpp"
#include "MemoryPlanningPass.hpp"
#include "llvm/Support/FileSystem.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2 && !(argc == 4 && std::string(argv[2]) == "-o")) {
        std::cerr << "Usage: memory-opt input.mlir [-o optimized.mlir]\n";
        return 1;
    }
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                    mlir::memref::MemRefDialect, mlir::linalg::LinalgDialect>();
    mlir::MLIRContext context(registry);
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
    if (!module)
        return 1;

    if (argc == 4) {
        if (!rewriteMemory(*module))
            return 1;
        std::error_code error;
        llvm::raw_fd_ostream output(argv[3], error);
        if (error) {
            std::cerr << error.message() << "\n";
            return 1;
        }
        module->print(output);
        output.close();
        return output.has_error() ? 1 : 0;
    }
    try {
        const auto buffers = analyzeLifetimes(*module);
        const auto plan = planModule(*module, buffers);
        std::size_t original = 0, planned = 0;
        std::cout << "Buffer  Bytes  Lifetime  Slot\n";
        for (const auto& b : buffers) {
            original += b.sizeBytes;
            // MLIR source names are temporary. Label allocations in program order.
            auto label = b.id < 26 ? std::string(1, char('A' + b.id)) : std::to_string(b.id);
            std::cout << std::left << std::setw(8) << label << std::setw(7) << b.sizeBytes
                      << b.lifetime.start << "-" << b.lifetime.lastUse
                      << "       " << plan.slotForBuffer.at(b.id) << "\n";
        }
        for (const auto& slot : plan.slots)
            planned += slot.capacityBytes;
        std::cout << "Original memory: " << original << " bytes\n"
                  << "Planned memory: " << planned << " bytes\n"
                  << "Reduction: " << std::fixed << std::setprecision(2)
                  << (original ? 100.0 * (original - planned) / original : 0.0) << "%\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
