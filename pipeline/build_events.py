"""Build store/build/events/<pid>.json from the Bepro event log.

Per-player technical counts from player_nodes.csv. The direction and length
tags (forward/backward, long/medium/short) exist in filtered_event_types, so
that column drives everything. These keys are dataset annotations, not
catalogue metrics, so each {v, u, p} leaf is built by hand rather than via
schema.value; every leaf is p "measured".
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lab import schema  # noqa: E402  (pipeline scripts run standalone)

RAW = Path(os.environ.get(
    "KINESIS_RAW", "/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092"))
OUT = REPO / "store" / "build" / "events"

NOTE = ("counts from the Bepro event annotations shipped with the dataset; "
        "nothing here is model-inferred")

# Named leaves and the filtered tags they fold in; the succeeded+failed pair
# of a direction or length is that category's attempt count.
PASS_SPLITS = {
    "forward": ("forwardPassSucceeded", "forwardPassFailed"),
    "backward": ("backwardPassSucceeded", "backwardPassFailed"),
    "long": ("longPassSucceeded", "longPassFailed"),
    "medium": ("mediumPassSucceeded", "mediumPassFailed"),
    "short": ("shortPassSucceeded", "shortPassFailed"),
}
CONSUMED = ({"passSucceeded", "passFailed", "passReceived", "intercept",
             "clearance", "shot"}
            | {t for pair in PASS_SPLITS.values() for t in pair})
assert not (CONSUMED | {"receives", "intercepts"}) & set(schema.CATALOGUE), \
    "event keys must not shadow catalogue metrics"


def count(v: float, u: str = "count") -> dict:
    return {"v": v, "u": u, "p": "measured"}


def player_events(pid: str, tags: Counter) -> dict:
    attempted = tags["passSucceeded"] + tags["passFailed"]
    passes = {"attempted": count(attempted), "completed": count(tags["passSucceeded"])}
    if attempted:
        passes["pct"] = count(round(100 * tags["passSucceeded"] / attempted, 1), "%")
    else:
        passes["pct"] = {"v": None, "u": "%", "p": "measured", "n": "no passes attempted"}
    for name, (ok, fail) in PASS_SPLITS.items():
        passes[name] = count(tags[ok] + tags[fail])
    out = {
        "pid": pid,
        "note": NOTE,
        "passes": passes,
        "receives": count(tags["passReceived"]),
        "intercepts": count(tags["intercept"]),
    }
    if tags["clearance"]:
        out["clearances"] = count(tags["clearance"])
    if tags["shot"]:
        out["shots"] = count(tags["shot"])
    out["other"] = {t: n for t, n in sorted(tags.items(), key=lambda kv: (-kv[1], kv[0]))
                    if t not in CONSUMED}
    return out


def write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    vocab: Counter = Counter()          # full event_types inventory, whole file
    per_player: dict[str, Counter] = {}  # pid -> filtered tag counts
    n_rows = 0
    with (RAW / "player_nodes.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            vocab.update(row["event_types"].split())
            if row["player_id"]:
                per_player.setdefault(row["player_id"], Counter()).update(
                    row["filtered_event_types"].split())

    print(f"event_types vocabulary ({len(vocab)} tags over {n_rows} rows):")
    for tag, n in vocab.most_common():
        print(f"{n:6d}  {tag}")

    for pid, tags in per_player.items():
        write(OUT / f"{pid}.json", player_events(pid, tags))
    write(OUT / "_summary.json", {
        "n_players": len(per_player),
        "total_rows": n_rows,
        "vocabulary": dict(vocab.most_common()),
    })
    print(f"\nwrote {len(per_player)} player files + _summary.json to {OUT}")


if __name__ == "__main__":
    main()
