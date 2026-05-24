#!/usr/bin/env python3
import argparse
from pathlib import Path
import re
import sys


def sort_key(p: Path):
    m = re.search(r"\.part(\d+)\.pdf$", p.name)
    return int(m.group(1)) if m else 10**9


def main():
    ap = argparse.ArgumentParser(description="Merge casewise report PDF shards into one PDF.")
    ap.add_argument("--indir", default="comparison/casewise_dz_phase_report")
    ap.add_argument("--pattern", default="casewise_dz_phase_report.part*.pdf")
    ap.add_argument("--out", default="comparison/casewise_dz_phase_report/casewise_dz_phase_report.pdf")
    args = ap.parse_args()

    indir = Path(args.indir)
    parts = sorted(indir.glob(args.pattern), key=sort_key)
    if not parts:
        raise RuntimeError(f"No shard PDFs found in {indir} with pattern {args.pattern}")

    merger = None
    try:
        from pypdf import PdfMerger  # type: ignore

        merger = PdfMerger()
    except Exception:
        try:
            from PyPDF2 import PdfMerger  # type: ignore

            merger = PdfMerger()
        except Exception as e:
            raise RuntimeError(
                "Neither pypdf nor PyPDF2 is available; cannot merge shard PDFs."
            ) from e

    for p in parts:
        merger.append(str(p))
        print(f"append: {p}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        merger.write(f)
    merger.close()
    print(f"wrote: {out}")


if __name__ == "__main__":
    main()

