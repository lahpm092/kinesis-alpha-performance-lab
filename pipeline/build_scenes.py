"""Scene-batched footage extraction: a few near-side band crops cover everyone.

Instead of streaming one window per player (ruinous against Drive throttling),
pick ~10 moments when many players stand in the near-camera band, fetch ONE
full-width band crop per moment, and recover every visible player's boxes from
it by the same projected-trajectory verification build_windows.py uses. Output
lands in the build_windows.py format (store/build/windows/<pid>.json), so
portraits and pose read one contract.

Usage: build_scenes.py [--half 1st|2nd] [--plan-only]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pipeline.build_windows as bw  # noqa: E402  (mappers, detector, fetch)

STORE = ROOT / "store"
OUTJ = STORE / "build" / "windows"
OUTS = STORE / "build" / "scenes"
OUTV = ROOT / "work" / "windows"
FPS = 25.0
SCENE_T = 18.0          # seconds per scene
BAND_Y = (930, 1830)    # feet rows that are big enough to segment and pose
BAND = (0, 880, 3840, 1024)  # x0, y0, w, h of the fetched crop
MAX_SCENES = 14
MIN_IN_S = 5.0          # a player needs this long inside the band to count


def plan_scenes(half):
    """greedy scene times maximising weighted coverage of uncovered players"""
    tracks = bw.half_tracks(half)
    pids = sorted(tracks)
    t_lo = min(t[0] for t, _ in tracks.values()) + SCENE_T
    t_hi = max(t[-1] for t, _ in tracks.values()) - SCENE_T
    cand_t = np.arange(t_lo, t_hi, 10.0)
    # presence[i, j]: seconds pid j spends in-band during scene starting cand_t[i],
    # weighted a little by how much they move (moving players pose better)
    presence = np.zeros((len(cand_t), len(pids)))
    motion = np.zeros((len(cand_t), len(pids)))
    for j, q in enumerate(pids):
        t, xy = tracks[q]
        px = bw.to_img(xy[::5])
        ts = t[::5]
        inb = (px[:, 1] > BAND_Y[0]) & (px[:, 1] < BAND_Y[1]) & (px[:, 0] > 120) & (px[:, 0] < 3720)
        v = np.linalg.norm(np.gradient(xy[::5], ts, axis=0), axis=1)
        for i, t0 in enumerate(cand_t):
            m = (ts >= t0) & (ts < t0 + SCENE_T)
            if m.sum():
                presence[i, j] = inb[m].mean() * SCENE_T
                motion[i, j] = np.nanmean(v[m & inb]) if (m & inb).sum() else 0
    covered = np.zeros(len(pids), bool)
    chosen = []
    for _ in range(MAX_SCENES):
        gain = ((presence >= MIN_IN_S) & ~covered[None, :]) * (1 + np.minimum(motion, 4) / 3)
        score = gain.sum(1)
        if chosen:
            # keep scenes apart so the half is sampled broadly
            for tsel in chosen:
                score[np.abs(cand_t - tsel) < 45] *= 0.25
        i = int(np.argmax(score))
        if score[i] < 1.0:
            break
        chosen.append(float(cand_t[i]))
        covered |= presence[i] >= MIN_IN_S
    return chosen, {str(int(q)): bool(c) for q, c in zip(pids, covered)}


def process_scene(half, t0):
    """fetch one band crop, detect, and mine every in-band player from it"""
    delta_p = bw.PRIORS[half]
    vt0 = max(0.0, t0 - delta_p)
    name = f"scene_{half}_{int(t0)}"
    dest = OUTV / f"{name}.mp4"
    if not dest.exists():
        if not bw.fetch(half, vt0, SCENE_T, BAND, dest):
            print(f"{name}: fetch failed", flush=True)
            return 0
    rows, nframes = bw.detect_clip(dest, BAND)
    tracks = bw.half_tracks(half)
    kept = 0
    scene_log = {"name": name, "t0": t0, "vt0": vt0, "players": {}}
    for q, (t, xy) in tracks.items():
        pid = str(int(q))
        m = (t >= t0 - 2) & (t <= t0 + SCENE_T + 2)
        if m.sum() < 50:
            continue
        geo = {"t": t[m], "px": bw.to_img(xy[m]), "rect": BAND}
        med_y = float(np.median(geo["px"][:, 1]))
        if not (BAND_Y[0] < med_y < BAND_Y[1]):
            continue
        best = bw.refine_and_verify(rows, vt0, geo, delta_p)
        if best is None:
            continue
        delta, (med, hitrate, n) = best
        verified = bool(med <= 55 and hitrate >= 0.6)
        boxes = bw.target_boxes(rows, vt0, geo, delta) if verified else []
        scene_log["players"][pid] = {"median_err_px": round(med, 1), "hit_rate": round(hitrate, 2),
                                     "verified": verified, "n_boxes": len(boxes)}
        if not verified or len(boxes) < 25:
            continue
        vs = [np.linalg.norm(g) for g in np.gradient(xy[m], t[m], axis=0)]
        w = {"half": half, "k": f"s{int(t0)}", "kind": "scene",
             "run": {"half": half, "t0": round(t0, 2), "t1": round(t0 + SCENE_T, 2),
                     "v_peak": round(float(np.max(np.linalg.norm(np.gradient(xy[m], t[m], axis=0), axis=1))), 2)},
             "clip": dest.name, "rect": list(BAND), "vt0": round(vt0, 2), "frames": nframes,
             "delta": round(delta, 2), "median_err_px": round(med, 1),
             "hit_rate": round(hitrate, 3), "n_checked": n, "verified": True, "boxes": boxes}
        outf = OUTJ / f"{pid}.json"
        prev = json.load(open(outf)) if outf.exists() else {"pid": pid, "windows": []}
        prev["windows"] = [x for x in prev["windows"] if x.get("k") != w["k"] or x.get("half") != half]
        prev["windows"].append(w)
        json.dump(prev, open(outf, "w"), indent=1)
        kept += 1
    OUTS.mkdir(parents=True, exist_ok=True)
    json.dump(scene_log, open(OUTS / f"{name}.json", "w"), indent=1)
    print(f"{name}: {kept} players verified", flush=True)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="1st")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    OUTJ.mkdir(parents=True, exist_ok=True)
    OUTV.mkdir(parents=True, exist_ok=True)
    times, covered = plan_scenes(args.half)
    print(f"{args.half}: {len(times)} scenes at", [round(t) for t in times],
          f"— covers {sum(covered.values())}/{len(covered)} pids", flush=True)
    if args.plan_only:
        return
    total = 0
    for t0 in times:
        total += process_scene(args.half, t0)
    print(f"done: {total} player-windows", flush=True)


if __name__ == "__main__":
    main()
