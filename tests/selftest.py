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
NOTES = []


def check(name, ok, detail=""):
    CHECKS[0] += 1
    if not ok:
        FAILS.append(f"{name}: {detail}")
        print(f"  FAIL {name} {detail}")


def note(msg):
    NOTES.append(msg)
    print(f"  SKIP {msg}")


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
        ph = p.get("photo")
        if ph:
            check(f"photo.shape.{p['id']}",
                  str(ph.get("url", "")).startswith("https://web.archive.org/")
                  and bool(ph.get("page_url")) and bool(ph.get("matched_by")),
                  "photo without archived url / page / match basis")
        sc = p.get("identity", {}).get("shirt_check")
        if sc:
            check(f"shirtcheck.verdict.{p['id']}",
                  sc["verdict"] in ("confirmed", "illegible", "inconclusive", "mismatch"),
                  str(sc.get("verdict")))
            if sc["verdict"] == "confirmed":
                check(f"shirtcheck.evidence.{p['id']}", sc.get("sheet_reads", 0) >= 2,
                      "confirmed on fewer than 2 reads")
        api = p.get("analytics_api")
        if api and not api.get("not_found"):
            check(f"api.sources.{p['id']}", len(api.get("source_urls", [])) > 0,
                  "api record without a source URL")
        cmp3 = p.get("biomech_compare")
        if cmp3:
            for k, v in cmp3.items():
                check(f"compare2d.shape.{p['id']}.{k}",
                      isinstance(v, dict) and "sam3d" in v and "rtmpose_2d" in v)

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
    bio3dir = STORE / "build" / "biomech3d"
    for bf in (list(bio3dir.glob("4*.json")) if bio3dir.exists() else []):
        b = json.load(open(bf))
        if b.get("strips"):
            check(f"biomech3d.window.{bf.stem}", b["windows"][0]["n_poses"] >= 25)
        gp = b.get("ground_plane")
        if gp:
            check(f"biomech3d.ground.{bf.stem}",
                  0.35 <= gp["inlier_frac"] <= 1.0 and gp["tilt_vs_camera_deg"] <= 35)
    numdir = STORE / "build" / "numbers"
    for nf in (list(numdir.glob("4*.json")) if numdir.exists() else []):
        n = json.load(open(nf))
        check(f"numbers.verdict.{nf.stem}",
              n["verdict"] in ("confirmed", "illegible", "inconclusive", "mismatch"))
        if n["verdict"] == "mismatch":
            check(f"numbers.mismatch.flagged.{nf.stem}",
                  len(n.get("window_flags", [])) > 0 or n.get("rival") is not None,
                  "mismatch without evidence")

    # showcase artifacts (store/media/showcase, written by pipeline/build_showcase.py).
    # A fresh clone before `./klab media` has none of them — skip with a note, never fail.
    show = STORE / "media" / "showcase"
    windir = STORE / "build" / "windows"
    kit = json.load(open(STORE / "build" / "audit" / "kit_audit.json")) \
        if (STORE / "build" / "audit" / "kit_audit.json").exists() else {}
    kit_failed = set(kit.get("failed", {}))
    if not show.exists():
        note("showcase: store/media/showcase absent — ./klab media builds it")
    else:
        scf = show / "scenes.json"
        if not scf.exists():
            note("showcase: scenes.json absent")
        else:
            sc = json.load(open(scf))
            bad = no_nan(sc)
            check("showcase.scenes.nonan", bad is None, bad or "")
            check("showcase.scenes.nonempty", len(sc.get("scenes", [])) > 0)
            for s in sc.get("scenes", []):
                nm = s.get("name", "?")
                check(f"showcase.scene.fields.{nm}",
                      all(k in s for k in ("name", "half", "fps", "t0", "dur_s",
                                           "video", "wh", "players", "n_frames")),
                      str([k for k in ("name", "half", "fps", "t0", "dur_s", "video",
                                       "wh", "players", "n_frames") if k not in s]))
                check(f"showcase.scene.video.{nm}", (STORE / s.get("video", "")).exists(),
                      str(s.get("video")))
                for pl in s.get("players", []):
                    pid = pl.get("pid")
                    wf = windir / f"{pid}.json"
                    ok = False
                    if wf.exists():
                        w = json.load(open(wf))
                        ok = any(win.get("clip") == f"{nm}.mp4" and win.get("verified")
                                 for win in w.get("windows", []))
                    check(f"showcase.scene.verified.{nm}.{pid}", ok,
                          "pid not verified:true on this clip in store/build/windows")

        kindir = STORE / "build" / "kinematics"
        pos_sum = {}  # pid -> [sum_x_dm, sum_y_dm, n_samples] pooled over halves
        for half in ("1st", "2nd"):
            pf = show / f"positions_{half}.json"
            if not pf.exists():
                note(f"showcase: positions_{half}.json absent")
                continue
            pos = json.load(open(pf))
            bad = no_nan(pos)
            check(f"showcase.pos.{half}.nonan", bad is None, bad or "")
            n = pos.get("n", 0)
            check(f"showcase.pos.{half}.pitch", pos.get("pitch") == [105, 68],
                  str(pos.get("pitch")))
            check(f"showcase.pos.{half}.ball.len", len(pos.get("ball", [])) == n,
                  f"{len(pos.get('ball', []))} != {n}")
            for pid, arr in pos.get("players", {}).items():
                check(f"showcase.pos.{half}.len.{pid}", len(arr) == n,
                      f"{len(arr)} != {n}")
                xy = [s for s in arr if s is not None]
                check(f"showcase.pos.{half}.bounds.{pid}",
                      all(-60 <= s[0] <= 1110 and -60 <= s[1] <= 740 for s in xy),
                      "sample outside the pitch (dm, 60 dm tracker-overshoot margin)")
                acc = pos_sum.setdefault(pid, [0.0, 0.0, 0])
                for s in xy:
                    acc[0] += s[0]
                    acc[1] += s[1]
                    acc[2] += 1
        if pos_sum:
            near = tot = 0
            for pid, (sx, sy, m) in pos_sum.items():
                kf = kindir / f"{pid}.json"
                if not m or not kf.exists():
                    continue
                ap = json.load(open(kf)).get("avg_pos")
                if not ap:
                    continue
                ax, ay = ap
                tot += 1
                if math.hypot(sx / m / 10 - ax, sy / m / 10 - ay) <= 2.0:
                    near += 1
            check("showcase.pos.avgpos", tot > 0 and near >= 0.9 * tot,
                  f"only {near}/{tot} players within 2 m of kinematics avg_pos")

        skdir = show / "skel3d"
        skidx = skdir / "index.json"
        if not skidx.exists():
            note("showcase: skel3d/index.json absent")
        else:
            for e in json.load(open(skidx)):
                tag = f"{e.get('pid')}_{e.get('k')}"
                check(f"showcase.skel3d.index.{tag}",
                      all(k in e for k in ("pid", "k", "name", "shirt", "side",
                                           "half", "seconds", "v_peak", "file")))
                check(f"showcase.skel3d.audit.{tag}", e.get("pid") not in kit_failed,
                      "pid failed the kit audit yet ships in the showcase")
                cands = [skdir / str(e.get("file", "")), show / str(e.get("file", "")),
                         STORE / str(e.get("file", ""))]
                ff = next((c for c in cands if c.is_file()), None)
                check(f"showcase.skel3d.file.{tag}", ff is not None, str(e.get("file")))
                if ff is None:
                    continue
                d = json.load(open(ff))
                bad = no_nan(d)
                check(f"showcase.skel3d.nonan.{tag}", bad is None, bad or "")
                names, bones, frames = d.get("names", []), d.get("bones", []), d.get("frames", [])
                check(f"showcase.skel3d.bones.{tag}",
                      all(0 <= a < len(names) and 0 <= b < len(names) for a, b in bones),
                      "bone index outside names")
                check(f"showcase.skel3d.n.{tag}", len(frames) == d.get("n"),
                      f"{len(frames)} != {d.get('n')}")
                for fr in frames:
                    if fr is None:
                        continue
                    check(f"showcase.skel3d.frame.{tag}",
                          len(fr) == len(names)
                          and all(j is None or (len(j) == 3
                                  and all(isinstance(c, int) for c in j)) for j in fr),
                          "frame not J joints of int-mm triples (or null)")
                    break  # shape is uniform by construction; one frame per file
                gp = d.get("ground")
                if gp is not None:
                    check(f"showcase.skel3d.ground.{tag}",
                          0.0 <= gp.get("inlier_frac", -1) <= 1.0,
                          str(gp.get("inlier_frac")))
                check(f"showcase.skel3d.clean.{tag}",
                      isinstance(d.get("clean"), dict) and len(d["clean"]) > 0,
                      "no cleaning report")

    up = STORE / "uploads"
    if not up.exists():
        note("uploads: store/uploads absent — nothing processed yet")
    else:
        upidx = up / "index.json"
        check("uploads.index.exists", upidx.exists())
        for e in (json.load(open(upidx)) if upidx.exists() else []):
            uid = e.get("id", "?")
            check(f"uploads.index.fields.{uid}",
                  all(k in e for k in ("id", "processed_at", "n_tracks")))
            rf = up / uid / "result.json"
            check(f"uploads.result.exists.{uid}", rf.exists())
            if not rf.exists():
                continue
            r = json.load(open(rf))
            check(f"uploads.result.fields.{uid}",
                  all(k in r for k in ("id", "source", "n_tracks", "tracks", "notes")))
            check(f"uploads.source.fields.{uid}",
                  all(k in r.get("source", {}) for k in ("name", "bytes", "duration_s",
                                                         "wh", "fps")))
            check(f"uploads.ntracks.{uid}", r.get("n_tracks") == len(r.get("tracks", [])),
                  f"{r.get('n_tracks')} != {len(r.get('tracks', []))}")
            for t in r.get("tracks", []):
                k = t.get("k", "?")
                check(f"uploads.track.fields.{uid}.{k}",
                      all(x in t for x in ("k", "frames", "seconds", "skel3d", "clean")))
                check(f"uploads.track.skel3d.{uid}.{k}",
                      (STORE / str(t.get("skel3d", ""))).is_file(), str(t.get("skel3d")))

    print(f"\n{CHECKS[0]} checks, {len(FAILS)} failures "
          f"({n_published} published, {n_null} withheld-with-reason, {n_rejected} rejected)"
          + (f", {len(NOTES)} sections skipped" if NOTES else ""))
    if FAILS:
        sys.exit(1)


if __name__ == "__main__":
    main()
