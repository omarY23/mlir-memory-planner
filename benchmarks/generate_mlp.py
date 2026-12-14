"""Generate a bufferized, bias-free MLP. Each adjacent pair of widths is one layer."""
import argparse
from pathlib import Path


def generate(widths, batch=1):
    if len(widths) < 2 or min(batch, *widths) < 1:
        raise ValueError("Provide at least two widths and a positive batch size and widths")

    def matrix(rows, cols):
        return f"memref<{rows}x{cols}xf32>"

    src, src_type = "%x", matrix(batch, widths[0])
    weights = [matrix(a, b) for a, b in zip(widths, widths[1:])]
    args = [f"%x: {src_type}"] + [f"%w{i}: {t}" for i, t in enumerate(weights)]
    args.append(f"%out: {matrix(batch, widths[-1])}")
    lines = [f"func.func @mlp({', '.join(args)}) {{", "  %zero = arith.constant 0.0 : f32"]
    temps = []

    def allocate(t):
        name = f"%buf{len(temps)}"
        temps.append((name, t))
        lines.append(f"  {name} = memref.alloc() : {t}")
        return name

    for i, weight in enumerate(weights):
        t = matrix(batch, widths[i + 1])
        dest = allocate(t)
        lines.append(f"  linalg.fill ins(%zero : f32) outs({dest} : {t})")
        lines.append(f"  linalg.matmul ins({src}, %w{i} : {src_type}, {weight}) outs({dest} : {t})")
        src, src_type = dest, t
        if i + 1 < len(weights):
            src = allocate(t)
            lines.append(f"""  linalg.generic {{
    indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
    iterator_types = ["parallel", "parallel"]
  }} ins({dest} : {t}) outs({src} : {t}) {{
  ^bb0(%value: f32, %old: f32):
    %relu = arith.maximumf %value, %zero : f32
    linalg.yield %relu : f32
  }}""")

    lines.append(f"  memref.copy {src}, %out : {src_type} to {src_type}")
    lines.extend(f"  memref.dealloc {name} : {t}" for name, t in reversed(temps))
    return "\n".join(lines + ["  return", "}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 2, 2])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    ir = generate(args.widths, args.batch)
    if args.o:
        args.o.write_text(ir, encoding="utf-8")
    else:
        print(ir, end="")
