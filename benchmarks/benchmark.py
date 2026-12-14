"""Run from the project root with python benchmarks/benchmark.py."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from generate_mlp import generate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "benchmarks"
TOOL = ROOT / "build" / ("Release/memory-opt.exe" if sys.platform == "win32" else "memory-opt")
CASES = [[2, 2], [2, 2, 2], [8, 8, 8], [8, 8, 8, 8], [8, 4, 2]]


def allocations(path):
    # The generator emits only contiguous two-dimensional f32 allocations.
    ir = path.read_text()
    sizes = [4 * int(m) * int(n) for m, n in
             re.findall(r"memref\.alloc\(\)\s*:\s*memref<(\d+)x(\d+)xf32>", ir)]
    if not sizes or len(sizes) != ir.count("memref.alloc()") or len(sizes) != ir.count("memref.dealloc "):
        raise ValueError(f"Unexpected allocation or release count in {path}")
    return sizes


def measure(tool, folder, widths, batch):
    name = "x".join(map(str, widths))
    source = folder / f"{name}.mlir"
    output = folder / f"{name}.optimized.mlir"
    source.write_text(generate(widths, batch))
    report = subprocess.check_output([tool, source], text=True)
    subprocess.run([tool, source, "-o", output], check=True)
    before, after = allocations(source), allocations(output)
    if f"Planned memory: {sum(after)} bytes" not in report:
        raise ValueError("Rewritten allocation bytes disagree with the planner")

    intervals = []
    for line, size in zip(report.splitlines()[1:], before):
        # Remove the known byte count even when it fills the entire report column.
        match = re.fullmatch(rf"(\w+)\s+{size}\s*(\d+)-(\d+)\s+(\d+)", line)
        if not match:
            raise ValueError(f"Unexpected report row: {line}")
        label, start, end, slot = match.groups()
        intervals.append(dict(label=label, start=int(start), end=int(end), slot=int(slot)))
    if len(intervals) != len(before):
        raise ValueError("Missing lifetime rows")
    return dict(widths=widths, batch=batch, layers=len(widths)-1,
                allocations_before=len(before), allocations_after=len(after),
                before_bytes=sum(before), after_bytes=sum(after),
                saving_percent=round(100 * (1 - sum(after)/sum(before)), 2),
                lifetimes=intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, default=TOOL)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--widths", type=int, nargs="+", action="append")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for widths in args.widths or CASES:
        row = measure(args.tool, args.out, widths, args.batch)
        results.append(row)
        print(f"{widths}: {row['before_bytes']} -> {row['after_bytes']} bytes "
              f"({row['saving_percent']}% saved)")
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
