"""Generate the crossed answer-size benchmark:
  python scripts/build_sizegrid.py [--seed 0] [--per-cell 5] [--out data/sizegrid_v1]
Run it like the main benchmark: scripts/run.py --bench data/sizegrid_v1 --out results/sizegrid_v1 ...
"""
import argparse
from pathlib import Path

from relcomplete.gen.sizegrid import build_sizegrid

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--per-cell", type=int, default=5)
ap.add_argument("--out", type=Path, default=Path("data/sizegrid_v1"))
args = ap.parse_args()

bench = build_sizegrid(args.seed, args.per_cell)
bench.save(args.out)
chars = sum(q.meta["context_chars"] for q in bench.questions)
print(f"{len(bench.questions)} questions -> {args.out}; total context ≈ {chars / 4 / 1e6:.1f}M tokens (chars/4)")
