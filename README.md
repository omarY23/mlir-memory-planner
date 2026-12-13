# MLIR Memory Planner

A C++17 compiler pass that reuses temporary tensor storage in bufferized MLIR. The included two-layer neural network uses **two allocations instead of three** after rewriting. Both versions produce `[6, 9]` in the CPU regression test.

## How reuse works

The [example](examples/simple_mlp.mlir) computes `ReLU(X × W1) × W2`. Once ReLU reads the first product, the second matrix multiplication can overwrite its storage.

| Temporary | Computation | Live instructions | Slot |
|---|---|---|---|
| A | X × W1 | 1–5 | 0 |
| B | ReLU(A) | 4–8 | 1 |
| C | B × W2 | 6–9 | 0 |

Each temporary holds two 32-bit floats. Sharing slot 0 reduces the total requested temporary storage from **24 to 16 bytes (33.33%)**. This figure counts allocation sizes in the example and excludes inputs, weights, output, and allocator overhead. Runtime peak memory and speed remain unmeasured.

1. [Lifetime analysis](LifetimeAnalysis.cpp) numbers top-level operations and tracks each allocation through its last data access. Both endpoints count, so buffers used by the same instruction cannot share storage.
2. [First-fit planning](MemoryPlanner.cpp) chooses the first available slot with sufficient capacity and compatible alignment.
3. [The MLIR pass](MemoryPlanningPass.cpp) groups buffers by exact MemRef type, redirects uses to the slot owner, removes redundant allocations, and moves shared frees past the final use.

## Hybrid architecture

The current implementation uses deterministic first fit. The proposed extension below adds learned ranking. The compiler retains control of which assignments are legal.

```mermaid
flowchart LR
    IR[Bufferized MLIR] --> A[Compiler analysis]
    A --> F[Buffer features]
    IR -.-> P[Pretrained model]
    P -.-> E[IR embedding]
    F -.-> M[ML ranking model]
    E -.-> M
    M -.->|Ranked candidates| S[Safe planner]
    F -->|First fit| S
    A -->|Compiler safety constraints| S
    S --> O[Optimized MLIR]
```

**Solid arrows** show the working compiler path. **Dashed arrows** show planned components. The model would combine size, lifetime, and alignment features with an embedding of the surrounding program to rank candidate slots. The planner would reject unsafe suggestions and fall back to first fit. No model or training data is required today.

## Build and run

Tested on Windows x64 with Visual Studio 2022 C++ Build Tools, CMake, Python 3, and LLVM/MLIR 19.1.7. Run these commands in PowerShell from the repository root.

```powershell
.\setup-mlir.ps1
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The [setup script](setup-mlir.ps1) downloads Micromamba and installs the compiler toolchain under `build/`. Run it before configuring CMake. Without MLIR, CMake still builds the standalone planner demo and unit tests.

Print the plan, write optimized MLIR, and inspect the remaining allocations.

```powershell
.\build\Release\memory-opt.exe examples/simple_mlp.mlir
.\build\Release\memory-opt.exe examples/simple_mlp.mlir -o build/optimized.mlir
Select-String -Path build/optimized.mlir -Pattern 'memref.alloc\(|memref.dealloc'
```

## Verification and scope

With the full toolchain, CTest runs four tests covering the C++ planner, allocation report, MLIR lowering, and [rewrite correctness](tests/check_rewrite.py). The rewrite test checks allocation and free counts, executes both programs on the CPU, and tests early deallocation and incompatible shapes.

The pass targets one function with one top-level block and static, dense `f32` allocations in default memory. Supported direct uses include loads, stores, copies, fills, matrix multiplication, and Linalg generic operations. Dynamic shapes, aliases, control-flow-aware lifetimes, and GPU memory spaces are outside the current scope.
