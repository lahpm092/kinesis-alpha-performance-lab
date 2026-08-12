#!/usr/bin/env python3
"""Price the book: store/players/*.json -> store/valuation.json."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lab import finance  # noqa: E402


def main() -> None:
    out = finance.run()
    print(f"valuation: priced {out['n_priced']} of {out['n_players']} players, "
          f"book EUR {out['book_eur']:,}")
    for row in out["unpriced"]:
        print(f"  unpriced {row['player']} ({row.get('display')}): {row.get('why')}")


if __name__ == "__main__":
    main()
