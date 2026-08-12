"""Self checks: the store contract, with no network, GPU or footage needed.

Run: ./klab selftest   (or any python3 with the repo root on sys.path)
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lab import schema  # noqa: E402

STORE = ROOT / "store"
FAILS = []
CHECKS = [0]


def check(name, ok, detail=""):
    CHECKS[0] += 1
    if not ok:
        FAILS.append(f"{name}: {detail}")
        print(f"  FAIL {name} {detail}")


def no_nan(obj, path="$"):
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return path
    if isinstance(obj, dict):
        for k, v in obj.items():
            r = no_nan(v, f"{path}.{k}")
            if r:
                return r
    if isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            r = no_nan(v, f"{path}[{i}]")
            if r:
                return r
    return None


def main():
    match = json.load(open(STORE / "match.json"))
    check("match.teams", len(match["teams"]) == 2)
    check("match.license", "CC BY" in match["license"])
    check("match.align", match["align"]["1st"]["delta_s"] is not None)

    roster = json.load(open(STORE / "roster.json"))
    check("roster.size", len(roster) >= 40, str(len(roster)))
    for pid, r in roster.items():
        check(f"roster.{pid}.team", r.get("team") in match["teams"], str(r.get("team")))

    index = json.load(open(STORE / "players" / "index.json"))
    check("index.nonempty", len(index) >= 40, str(len(index)))
    cat = json.load(open(STORE / "catalogue.json"))
    catkeys = {m["key"] for m in cat["metrics"]}

    n_published = n_null = n_rejected = 0
    for row in index:
        pf = STORE / "players" / f"{row['id']}.json"
        check(f"profile.exists.{row['id']}", pf.exists())
        if not pf.exists():
            continue
        p = json.load(open(pf))
        bad = no_nan(p)
        check(f"profile.nonan.{p['id']}", bad is None, bad or "")
        check(f"profile.metrics.keys.{p['id']}",
              all(k in catkeys for k in p["metrics"]),
              str([k for k in p["metrics"] if k not in catkeys]))
        for k, m in p["metrics"].items():
            check(f"vup.{p['id']}.{k}", isinstance(m, dict) and "v" in m and "u" in m and "p" in m)
            if m["v"] is None:
                n_null += 1
                check(f"nullreason.{p['id']}.{k}", bool(m.get("n")), "null without a reason")
            else:
                n_published += 1
                lim = schema.CATALOGUE[k].limits
                if lim:
                    check(f"limits.{p['id']}.{k}", lim[0] <= m["v"] <= lim[1], f"{m['v']} outside {lim}")
            if "rejected" in m:
                n_rejected += 1
                check(f"rejected.null.{p['id']}.{k}", m["v"] is None, "rejected value still published")
        if p.get("portrait"):
            check(f"portrait.file.{p['id']}", (STORE / p["portrait"]).exists(), p["portrait"])
        else:
            check(f"portrait.why.{p['id']}", bool(p.get("portrait_why")), "no portrait and no reason")
        check(f"heat.shape.{p['id']}",
              len(p["heat"]) == 16 and all(len(r) == 24 for r in p["heat"]))
        ev = p.get("events")
        if ev and ev.get("passes", {}).get("attempted", {}).get("v"):
            a = ev["passes"]["attempted"]["v"]
            c = ev["passes"]["completed"]["v"]
            check(f"events.pct.{p['id']}", c <= a, f"{c}>{a}")
        pub = p.get("public")
        if pub and pub.get("found"):
            check(f"public.sources.{p['id']}", len(pub.get("sources", [])) > 0, "found without a source")

    ids = {r["id"] for r in index}
    val = json.load(open(STORE / "valuation.json"))
    check("valuation.players.known", all(v["player"] in ids for v in val["players"]))
    check("valuation.provenance", all(v.get("provenance") == "modelled" for v in val["players"]))
    tr = json.load(open(STORE / "training.json"))
    check("training.players.known", all(t["player"] in ids for t in tr["plans"]))
    for t in tr["plans"][:8]:
        for pr in t["protocols"]:
            check(f"training.cite.{t['player']}.{pr['id']}", bool(pr.get("citation")), "protocol without citation")

    bio = list((STORE / "build" / "biomech").glob("4*.json")) if (STORE / "build" / "biomech").exists() else []
    for bf in bio:
        b = json.load(open(bf))
        if b.get("strips"):
            check(f"biomech.window.{bf.stem}", b["windows"][0]["n_poses"] >= 40)

    print(f"\n{CHECKS[0]} checks, {len(FAILS)} failures "
          f"({n_published} published, {n_null} withheld-with-reason, {n_rejected} rejected)")
    if FAILS:
        sys.exit(1)


if __name__ == "__main__":
    main()
