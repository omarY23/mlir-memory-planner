# MLIR Memory Planner

A C++17 compiler pass that reuses temporary tensor storage in bufferized MLIR. The included two-layer neural network uses **two allocations instead of three** after rewriting. Both versions produce `[6, 9]` in the CPU regression test.

## How reuse works

The [example](examples/simple_mlp.mlir) computes `ReLU(X × W1) × W2`. Once ReLU reads the first product, the second matrix multiplication can overwrite its storage.

```text
Instruction     1   2   3   4   5   6   7   8   9
Slot 0          A   A   A   A   A   C   C   C   C
Slot 1                      B   B   B   B   B
```

At instruction 5, ReLU reads A and writes B, so they need separate slots. At instruction 6, C can take over A’s slot while B stays live.

Each temporary holds two 32-bit floats. Sharing slot 0 reduces the total requested temporary storage from **24 to 16 bytes (33.33%)**. This figure counts allocation sizes in the example and excludes inputs, weights, output, and allocator overhead. Runtime peak memory and speed remain unmeasured.

1. [Lifetime analysis](src/lifetime_analysis/LifetimeAnalysis.cpp) numbers top-level operations and tracks each allocation through its last data access. Both endpoints count, so buffers used by the same instruction cannot share storage.
2. [First-fit planning](src/memory_planning/MemoryPlanner.cpp) chooses the first available slot with sufficient capacity and compatible alignment.
3. [The MLIR pass](src/mlir_passes/MemoryPlanningPass.cpp) groups buffers by exact MemRef type, redirects uses to the slot owner, removes redundant allocations, and moves shared frees past the final use.

The [standalone demo](examples/main.cpp) calls the planner with hand-written lifetimes. The [command-line tool](tools/memory-opt.cpp) reads MLIR and runs the full pipeline. Each component under `src/` keeps its headers beside its implementation.

## Benchmarks

The [benchmark](benchmarks/benchmark.py) sums temporary allocation sizes in the original and rewritten MLIR for five small networks. Each uses a batch of one, 32-bit floats, and ReLU between layers.

<p align="center">
  <a href="docs/charts/memory.png"><img src="docs/charts/memory.png" width="47%" alt="Temporary allocation sizes for five MLPs before and after buffer reuse"></a>
  <a href="docs/charts/8x8x8x8.lifetimes.png"><img src="docs/charts/8x8x8x8.lifetimes.png" width="47%" alt="Five intermediate buffers sharing two slots across the three-layer MLP"></a>
</p>

The three-layer network with width 8 drops from **160 to 64 bytes (60%)**. The narrowing network stays at 40 bytes because the last buffer has a different shape from the available slot.

The lifetime chart shows why two slots suffice for the three-layer network. A, C, and E take turns in slot 0. B and D share slot 1. Bars of the same color never overlap.

After building `memory-opt`, regenerate the charts with Python and Matplotlib.

```powershell
python benchmarks/benchmark.py --out build/readme-charts
python benchmarks/visualize.py build/readme-charts/results.json
```

## Hybrid architecture (proposed)

```text
                         Bufferized MLIR
                                │
                ┌───────────────┴───────────────┐
                ▼                               ▼
        Compiler analysis                Pretrained encoder
          │           │                         │
          │     Buffer features            IR embedding
          │           │                         │
          │           └───────────┬─────────────┘
    Safety constraints            ▼
          │                   ML ranker
          │                       │
          │                 Ranked slots
          ▼                       │
    Memory planner ◄──────────────┘
          │
          ▼
    Optimized MLIR
```

The compiler decides which slots a buffer can safely use. Today the planner picks the first one that fits. A learned model could help when several slots qualify.

For example, suppose two free slots have the same type but only one guarantees 64-byte alignment. If the current buffer can use either slot, saving the aligned slot for a later buffer could avoid another allocation.

The proposed ranker would combine compiler data (size, alignment, and lifetime) with an embedding of the surrounding MLIR from a pretrained model. It would rank the eligible slots. The compiler would check the choice before rewriting the program and fall back to first fit if needed.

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
