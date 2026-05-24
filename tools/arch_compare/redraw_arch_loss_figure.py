#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
import pandas as pd

# Ensure project root is on PYTHONPATH when launched from scripts/containers.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.arch_compare.run_arch_loss_dz_scan import make_figure


def main():
    p = argparse.ArgumentParser(description="Redraw arch loss dz figure from existing summary CSV (no retraining).")
    p.add_argument("--summary", default="comparison/arch_loss_dz_scan/summary_by_case_dz.csv")
    p.add_argument("--out", default="comparison/arch_loss_dz_scan/arch_loss_dz_curves.png")
    p.add_argument("--copy-to-paper", action="store_true")
    args = p.parse_args()

    df = pd.read_csv(args.summary)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    make_figure(df, args.out)
    print(f"wrote: {args.out}")

    if args.copy_to_paper:
        paper_fig = "paper/fig/arch_loss_dz_curves.png"
        os.makedirs(os.path.dirname(paper_fig), exist_ok=True)
        with open(args.out, "rb") as src, open(paper_fig, "wb") as dst:
            dst.write(src.read())
        print(f"copied: {paper_fig}")


if __name__ == "__main__":
    main()
