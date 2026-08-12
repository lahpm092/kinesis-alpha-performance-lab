"""Smoke test for lab.finance and lab.training against a fixture profile.

Copies tests/fixtures/profile_smoke.json into a temporary store, points
lab.config.STORE at it (the real store/ is never touched — other stages may be
writing it concurrently), runs both modules, and checks the outputs.

Runs under pytest, or standalone:

    python tests/test_finance_training.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from lab import config, finance, training  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "profile_smoke.json"
PID = "9834_7"


@contextmanager
def temp_store(settings: dict | None = None):
    """A throwaway store/ with the fixture profile, patched into lab.config."""
    saved = config.STORE
    with tempfile.TemporaryDirectory(prefix="kinesis-test-store-") as td:
        store_dir = Path(td) / "store"
        players = store_dir / "players"
        players.mkdir(parents=True)
        shutil.copy(FIXTURE, players / f"{PID}.json")
        # index.json must be skipped by the profile listing.
        (players / "index.json").write_text(json.dumps([{"id": PID}]))
        if settings is not None:
            (store_dir / "settings.json").write_text(json.dumps(settings))
        config.STORE = store_dir
        try:
            yield store_dir
        finally:
            config.STORE = saved


def _default_owned() -> set[str]:
    lab = json.loads((config.KNOWLEDGE / "hpx_lab.json").read_text())
    return {e["id"] for e in lab["equipment"] if e.get("owned")}


def test_valuation():
    with temp_store() as store_dir:
        out = finance.run()
        assert out["n_players"] == 1, "index.json must not be read as a profile"
        assert out["n_priced"] >= 1
        row = out["players"][0]
        assert row["player"] == PID
        assert row["value_eur"] is not None and row["value_eur"] > 0
        assert row["provenance"] == "modelled"
        # CM resolves through POSITION_CODE to the midfielder bucket (x1.0).
        assert row["factors"]["position"]["factor"] == 1.0
        assert "midfielder" in row["factors"]["position"]["note"]
        # Tolerant getters: display and minutes came through the new field names.
        assert row["display"] == "#7 T. Sato"
        assert row["minutes"] == 88.0
        assert row["confidence"] == "medium"
        # All three risk terms in the fixture were measurable.
        assert row["risk"]["risk"] is not None
        on_disk = json.loads((store_dir / "valuation.json").read_text())
        assert on_disk["n_priced"] == out["n_priced"]
        assert on_disk["book_eur"] == out["book_eur"]
        assert on_disk["lab_capex"]["n_items"] > 0


def test_training_all_blocked_without_equipment():
    """No settings.json + catalogue defaults (nothing owned) => nothing runs."""
    with temp_store() as store_dir:
        out = training.run()
        assert out["n_plans"] == 1
        data = json.loads((store_dir / "training.json").read_text())
        plan = data["plans"][0]
        assert plan["player"] == PID
        owned_default = _default_owned()
        if not owned_default:
            assert plan["protocols"] == [], "nothing is owned, nothing should be selected"
        assert plan["blocked"], "expected blocked protocols with unlock capex"
        for proto in plan["blocked"]:
            assert proto["blocked_by"], "a blocked protocol must name its missing gear"
            assert not set(proto["blocked_by"]) & owned_default
            for eq in proto["equipment"]:
                if eq["id"] in proto["blocked_by"]:
                    assert eq["owned"] is False
        assert plan["cost"]["equipment_to_unlock"], "blocked gear must appear as capex"
        assert plan["cost"]["unlock_capex_usd"] > 0


def test_training_with_owned_equipment():
    settings = {"equipment_owned": {"freelap": True, "polar_team": True, "optojump": True}}
    with temp_store(settings) as store_dir:
        out = training.run()
        assert out["n_plans"] == 1
        data = json.loads((store_dir / "training.json").read_text())
        plan = data["plans"][0]
        assert len(plan["protocols"]) >= 1, "owned equipment must unlock protocols"
        selected = {p["id"] for p in plan["protocols"]}
        # max_velocity_flys needs only freelap and belongs to max_speed, which is
        # among this CM's top-3 deficits.
        assert "max_velocity_flys" in selected
        for proto in plan["protocols"]:
            assert proto["blocked_by"] == []
            assert all(eq["owned"] for eq in proto["equipment"])
        blocked = {p["id"] for p in plan["blocked"]}
        assert not selected & blocked
        # The rest of the plan hangs together.
        assert plan["targets"], "measurable drivers must produce targets"
        scheduled = {item["id"] for day in plan["week"] for item in day["items"]}
        assert scheduled == selected
        assert plan["uplift"]["uplift_eur"] is not None
        assert plan["uplift"]["value_after_eur"] >= plan["uplift"]["value_before_eur"]
        # Bias check: a CM leans on repeat_effort / midfielder weights.
        pri = {p["quality"]: p for p in plan["priorities"]}
        assert "repeat_effort" in pri and pri["repeat_effort"]["bias"] == 1.3


def main() -> None:
    for fn in (test_valuation,
               test_training_all_blocked_without_equipment,
               test_training_with_owned_equipment):
        fn()
        print(f"ok  {fn.__name__}")
    print("all smoke tests passed")


if __name__ == "__main__":
    main()
