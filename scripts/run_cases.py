"""Solve the five cases and save snapshots and animations in results/.

    python scripts/run_cases.py                       # all of them, about half a minute
    python scripts/run_cases.py four_walls --mp4      # needs ffmpeg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from heat2d import CASES  # noqa: E402
from heat2d.plotting import animate, plot_snapshots  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", help=", ".join(CASES))
    parser.add_argument("--nodes", type=int, default=201, help="grid points per side")
    parser.add_argument("--mp4", action="store_true", help="mp4 instead of gif")
    parser.add_argument("--no-animation", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    unknown = set(args.cases) - set(CASES)
    if unknown:
        parser.error(f"unknown case: {', '.join(sorted(unknown))}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.cases or CASES:
        fig = plot_snapshots(CASES[name], args.nodes)
        fig.savefig(args.out / f"{name}.png", dpi=130)
        plt.close(fig)
        if not args.no_animation:
            animate(CASES[name], args.out / f"{name}.{'mp4' if args.mp4 else 'gif'}")
        print(name, "done")


if __name__ == "__main__":
    main()
