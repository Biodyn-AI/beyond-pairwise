"""Registry and builder of the manuscript figures (``paper/sagmb/figures/``).

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets figures [NAME ...] [--out-dir DIR]

Each entry of :data:`REGISTRY` maps a figure name to a function ``builder(out_dir)`` that draws the figure
from ``data/sagmb/tables/*.csv`` (recording them in a ``style.Provenance``) and calls ``style.save_figure``,
which writes the PDF, TIF (LZW, 600 dpi, RGB), EPS and alt-text files and refuses a figure that fails the
size, font, title, alt-text or greyscale checks.  Builders return the dict of written paths.  Plotting code
may not import a random number generator (``tests/sagmb/test_paper_assets_style.py``).  No figure exists at
S0; the stages add theirs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

from . import style as S

REGISTRY: dict[str, Callable[[Path], dict]] = {}
REQUIRED = ("pdf", "tif", "eps", "alt")


def build(names=None, out_dir: Path | None = None) -> dict[str, dict]:
    names = list(REGISTRY) if not names else list(names)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"unknown figures {unknown}; known: {sorted(REGISTRY)}")
    out_dir = Path(out_dir) if out_dir is not None else S.fig_dir()
    out = {}
    for n in names:
        paths = REGISTRY[n](out_dir)
        missing = [k for k in REQUIRED if k not in paths or not Path(paths[k]).exists()]
        if missing:
            raise RuntimeError(f"figure {n}: builder did not write {missing} (use style.save_figure)")
        out[n] = paths
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.make_paper_assets figures")
    ap.add_argument("names", nargs="*", help="figures to build (default: all)")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    built = build(a.names, a.out_dir)
    print(f"[figures] wrote {len(built)} figures: {', '.join(built) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
