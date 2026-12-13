"""Verify the allocation count and execute both versions of the example."""
from pathlib import Path
import subprocess
import sys
import tempfile

tool, opt, runner, source = sys.argv[1:]

# [-2, 3] * identity -> ReLU -> [0, 3] * [[1, 0], [2, 3]] = [6, 9].
driver = """
func.func @main() -> i32 {
  %x = memref.alloca() : memref<1x2xf32>
  %w = memref.alloca() : memref<2x2xf32>
  %v = memref.alloca() : memref<2x2xf32>
  %y = memref.alloca() : memref<1x2xf32>
  %i = arith.constant 0 : index
  %j = arith.constant 1 : index
  %neg = arith.constant -2.0 : f32
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %three = arith.constant 3.0 : f32
  memref.store %neg, %x[%i,%i] : memref<1x2xf32>
  memref.store %three, %x[%i,%j] : memref<1x2xf32>
  memref.store %one, %w[%i,%i] : memref<2x2xf32>
  memref.store %zero, %w[%i,%j] : memref<2x2xf32>
  memref.store %zero, %w[%j,%i] : memref<2x2xf32>
  memref.store %one, %w[%j,%j] : memref<2x2xf32>
  memref.store %one, %v[%i,%i] : memref<2x2xf32>
  memref.store %zero, %v[%i,%j] : memref<2x2xf32>
  memref.store %two, %v[%j,%i] : memref<2x2xf32>
  memref.store %three, %v[%j,%j] : memref<2x2xf32>
  func.call @mlp(%x,%w,%v,%y) : (memref<1x2xf32>,memref<2x2xf32>,memref<2x2xf32>,memref<1x2xf32>) -> ()
  %a = memref.load %y[%i,%i] : memref<1x2xf32>
  %b = memref.load %y[%i,%j] : memref<1x2xf32>
  %six = arith.constant 6.0 : f32
  %nine = arith.constant 9.0 : f32
  %ok1 = arith.cmpf oeq, %a, %six : f32
  %ok2 = arith.cmpf oeq, %b, %nine : f32
  %ok = arith.andi %ok1, %ok2 : i1
  %result = arith.extui %ok : i1 to i32
  return %result : i32
}
"""

with tempfile.TemporaryDirectory() as tmp:
    output = Path(tmp) / "optimized.mlir"
    subprocess.run([tool, source, "-o", output], check=True)
    for path, count in [(source, 3), (output, 2)]:
        ir = subprocess.check_output([opt, path], text=True)
        if ir.count("memref.alloc()") != count or ir.count("memref.dealloc ") != count:
            raise RuntimeError(f"Unexpected allocation or release count in {path}")
        program = ir[:ir.rindex("}")] + driver + "}"
        lowered = subprocess.check_output(
            [opt, "--convert-linalg-to-loops", "--convert-scf-to-cf",
             "--expand-strided-metadata", "--finalize-memref-to-llvm",
             "--convert-arith-to-llvm", "--convert-func-to-llvm",
             "--convert-cf-to-llvm", "--reconcile-unrealized-casts"],
            input=program, text=True)
        result = subprocess.check_output([runner, "-e", "main", "-entry-point-result=i32"],
                                         input=lowered, text=True)
        if result.strip() != "1":
            raise RuntimeError(f"Expected [6, 9] for {path}")
        print(f"{count} allocations and frees, output [6, 9]")

    # An early free must move past the second use. A different shape stays separate.
    early = Path(tmp) / "early.mlir"
    early.write_text("""
func.func @early(%out: memref<2xf32>) {
  %v = arith.constant 1.0 : f32
  %a = memref.alloc() : memref<2xf32>
  linalg.fill ins(%v : f32) outs(%a : memref<2xf32>)
  memref.dealloc %a : memref<2xf32>
  %b = memref.alloc() : memref<2xf32>
  linalg.fill ins(%v : f32) outs(%b : memref<2xf32>)
  memref.copy %b, %out : memref<2xf32> to memref<2xf32>
  memref.dealloc %b : memref<2xf32>
  %c = memref.alloc() : memref<1x2xf32>
  memref.dealloc %c : memref<1x2xf32>
  return
}
""")
    subprocess.run([tool, early, "-o", output], check=True)
    ir = subprocess.check_output([opt, output], text=True)
    if (ir.count("memref.alloc()") != 2 or ir.count("memref.dealloc ") != 2
            or ir.index("memref.dealloc") < ir.index("memref.copy")):
        raise RuntimeError("Incorrect release timing or shape reuse")
