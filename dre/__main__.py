"""Command line entry point: python -m dre <stage|all>."""
from __future__ import annotations

import argparse
import sys

STAGES = ("logic", "rarewords", "experiment1", "experiment2", "rewrite", "solve", "score")


def _run(stage: str) -> None:
    if stage == "logic":
        from .logic import run
    elif stage == "rarewords":
        from .rarewords import run
    elif stage == "experiment1":
        from .experiment1 import run
    elif stage == "experiment2":
        from .experiment2 import run
    elif stage == "rewrite":
        from .rewrite import run
    elif stage == "solve":
        from .solve import run
    elif stage == "score":
        from .score import run
    else:
        raise ValueError(stage)
    run()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Distributionally Robust Evaluation on HMMT")
    parser.add_argument("stage", nargs="?", default="all", choices=(*STAGES, "all"))
    args = parser.parse_args()
    if args.stage == "all":
        for stage in STAGES:
            print(f"\n== {stage} ==", flush=True)
            _run(stage)
    else:
        _run(args.stage)


if __name__ == "__main__":
    main()
