"""Build store/roster.json and store/match.json for SoccerTrack match 117092.

roster.json merges the Bepro team sheet (players.json) with the Japanese
names the event log carries (player_nodes.csv); match.json records dataset,
teams, per-half video sources and tracker coverage. Names come only from the
dataset, per the store contract.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get(
    "KINESIS_RAW", "/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092"))

HALVES = [  # key, npz, Drive id, duration_s (None where not yet measured)
    ("1st", "tracker_pos_1st.npz", "1QMqmairWx_U8TCCPZ4ke56p_vkmLa1Ea", 2695.0),
    ("2nd", "tracker_pos_2nd.npz", "1UThd91AkBiQAogezNnJoOB4kKAz0p6IS", None),
]


def write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    players = json.loads((RAW / "players.json").read_text(encoding="utf-8"))
    sides = json.loads((RAW / "team_sides.json").read_text(encoding="utf-8"))

    # Japanese names and shirt numbers as the event log carries them.
    ja: dict[str, tuple[str, str, str]] = {}
    n_rows = 0
    event_pids: set[str] = set()
    with (RAW / "player_nodes.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            if not row["player_id"]:
                continue  # team-level row
            event_pids.add(row["player_id"])
            ja.setdefault(row["player_id"],
                          (row["player_last_name"], row["player_name"], row["back_number"]))

    roster: dict[str, dict] = {}
    for pid, p in players.items():
        if p.get("name") is None:
            print(f"dropping team-sheet entry {pid!r}: no name, no shirt — not a player")
            continue
        last, first, back = ja.get(pid, ("", "", ""))
        if back and p.get("shirt") and str(back) != str(p["shirt"]):
            print(f"SHIRT MISMATCH pid {pid} ({p['name']}): "
                  f"team sheet {p['shirt']} vs event log {back}")
        roster[pid] = {
            "name": p["name"],
            "name_ja": f"{last} {first}" if (last or first) else None,
            "shirt": p.get("shirt"),
            "position": p.get("position"),
            "team": p["team"],
            "side": sides[p["team"]],
        }

    halves = {}
    for key, npz, drive_id, duration_s in HALVES:
        z = np.load(RAW / npz)
        halves[key] = {
            "drive_id": drive_id,
            "duration_s": duration_s,
            "wh": [3840, 1906],
            "fps": 25.0,
            "tracker_frames": [int(z["frames"].min()), int(z["frames"].max())],
            "n_pids": int(np.unique(z["pid"]).size),
        }

    match = {
        "match_id": "117092",
        "dataset": "SoccerTrack v2 (Bepro) — full-match panoramas, tracker positions, event log",
        "license": "CC BY 4.0",
        "teams": {
            "9834": {"label": "Tsukuba B", "name_native": "筑波大学 B", "side": "home"},
            "30798": {"label": "Tsukuba C1", "name_native": "筑波大学 - C1", "side": "away"},
        },
        "halves": halves,
        "align": {
            "1st": {"delta_s": 10.9,
                    "method": "person-detector trajectory fit over two independent sprints",
                    "err_px": 131},
            "2nd": None,
        },
        "event_rows": n_rows,
        "pids_in_events": len(event_pids),
    }

    write(REPO / "store" / "roster.json", roster)
    write(REPO / "store" / "match.json", match)
    named = sum(1 for r in roster.values() if r["name_ja"])
    print(f"roster.json: {len(roster)} players ({named} with Japanese names); "
          f"match.json: {n_rows} event rows, {len(event_pids)} pids in events")


if __name__ == "__main__":
    main()
