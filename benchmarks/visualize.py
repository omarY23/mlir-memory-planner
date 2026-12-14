"""Plot measured temporary allocation sizes and inclusive buffer lifetimes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", nargs="?", type=Path,
                    default=Path(__file__).resolve().parents[1] / "build/benchmarks/results.json")
args = parser.parse_args()
rows = json.loads(args.results.read_text())
folder = args.results.parent
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "text.color": "#17314a",
                     "axes.labelcolor": "#17314a", "font.size": 11})


def label(row):
    return " → ".join(map(str, row["widths"]))


fig, ax = plt.subplots(figsize=(10, 2 + len(rows)))
for offset, key, color, title in [(-.18, "before_bytes", "#9aaec4", "Original"),
                                  (.18, "after_bytes", "#007e76", "Rewritten")]:
    bars = ax.barh([i + offset for i in range(len(rows))], [r[key] for r in rows],
                   height=.32, color=color, label=title)
    ax.bar_label(bars, padding=5)
ax.set_yticks(range(len(rows)), [label(r) for r in rows])
ax.invert_yaxis()
ax.margins(x=.18)
ax.set_xlabel("Total temporary allocation size (bytes)")
ax.set_title(f"MLP storage by layer width   /   Batch {rows[0]['batch']}", loc="left", pad=18)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
fig.tight_layout()
fig.savefig(folder / "memory.png", dpi=160)
plt.close(fig)

for row in rows:
    spans = row["lifetimes"]
    fig, ax = plt.subplots(figsize=(10, 2 + .65 * len(spans)))
    for i, span in enumerate(spans):
        start, end, slot = span["start"], span["end"], span["slot"]
        ax.barh(i, end - start + 1, left=start - .5, height=.72,
                color=plt.get_cmap("tab10")(slot % 10))
        ax.text((start + end)/2, i, f"Slot {slot}", ha="center", va="center", color="white")
    ax.set_yticks(range(len(spans)), [s["label"] for s in spans])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Instruction index (both endpoints included)")
    ax.set_title("Buffer lifetimes   /   " + label(row), loc="left", pad=16)
    fig.tight_layout()
    name = "x".join(map(str, row["widths"]))
    fig.savefig(folder / f"{name}.lifetimes.png", dpi=160)
    plt.close(fig)
