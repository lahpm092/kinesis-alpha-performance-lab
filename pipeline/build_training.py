#!/usr/bin/env python3
"""Prescribe the blocks: store/players/*.json -> store/training.json."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab import training  # noqa: E402


def main() -> None:
    out = training.run()
    print(f"training: wrote {out['n_plans']} plans")


if __name__ == "__main__":
    main()
