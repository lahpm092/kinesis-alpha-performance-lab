"""Targeted per-player windows cut from the FULL half panoramas on disk.

Same trajectory-verification contract as build_windows.py, but the source is
the complete local video of each half (full_1st.mp4 / full_2nd.mp4), so every
player can get windows without touching Drive. Three kinds per player:
  fast - the fastest in-band runs (biomech: large, moving, 25 fps)
  away - segments moving AWAY from the camera (the shirt number faces us)
  big  - the biggest-on-screen segment (portrait material)
Windows are appended to store/build/windows/<pid>.json under keys F/A/B so
they coexist with the streamed and local-scene windows already there.

Usage: build_windows_full.py [--pids 467324,...] [--halves 1st,2nd]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pipeline.build_windows as bw  # noqa: E402

MDIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092")
SRC = {"1st": MDIR / "full_1st.mp4", "2nd": MDIR / "full_2nd.mp4"}
SPAN = {"1st": 3.0, "2nd": 9.0}
PRIORS = {"1st": 10.9, "2nd": -86.0}
KIN = ROOT / "store" / "build" / "kinematics"
OUTJ = ROOT / "store" / "build" / "windows"
OUTV = ROOT / "work" / "windows"
PAD_T = 3.0


def fetch_local(half, vt0, dur, rect, dest):
    x0, y0, w, h = rect
    part = dest.with_name(dest.name + ".part.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
           "-ss", f"{vt0:.2f}", "-i", str(SRC[half]),
           "-t", f"{dur:.2f}", "-vf", f"crop={w}:{h}:{x0}:{y0}",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-y", str(part)]
    import os
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode == 0 and part.exists() and part.stat().st_size > 150_000:
        os.replace(part, dest)
        return True
    part.unlink(missing_ok=True)
    return False


def away_segments(half, pid, n=2, dur=5.0):
    """5s segments where the player moves away from the camera, big on screen"""
    tr = bw.half_tracks(half)
    if pid not in tr:
        return []
    t, xy = tr[pid]
    if len(t) < 300:
        return []
    px = bw.to_img(xy[::5])
    tt = t[::5]
    # world speed, filtered lightly (5 Hz series)
    v = np.linalg.norm(np.gradient(xy[::5], tt, axis=0), axis=1)
    k = max(1, int(1.0 * 5))
    v = np.convolve(v, np.ones(k) / k, "same")
    dy = np.gradient(px[:, 1], tt)
    dy = np.convolve(dy, np.ones(k) / k, "same")
    cands = []
    step = int(2.5 * 5)
    W = int(dur * 5)
    for i in range(0, len(tt) - W, step):
        seg_y = px[i:i + W, 1]
        seg_x = px[i:i + W, 0]
        if not (bw.FEET_Y[0] < np.median(seg_y) < bw.FEET_Y[1] - 30):
            continue
        if seg_y.min() < bw.FEET_Y[0] - 120 or seg_x.min() < bw.FEET_X[0] or seg_x.max() > bw.FEET_X[1]:
            continue
        mdy = float(np.mean(dy[i:i + W]))
        mv = float(np.mean(v[i:i + W]))
        if mdy > -6 or not (1.2 < mv < 7.5):
            continue
        score = float(np.median(seg_y)) + 25 * min(-mdy, 40) / 40 * 40
        cands.append((score, float(tt[i]), float(tt[i + W - 1])))
    cands.sort(reverse=True)
    picks = []
    for s, a, b in cands:
        if all(abs(a - p[0]) > 30 for p in picks):
            picks.append((a, b))
        if len(picks) >= n:
            break
    return picks


def big_segment(half, pid, dur=6.0):
    tr = bw.half_tracks(half)
    if pid not in tr:
        return None
    t, xy = tr[pid]
    if len(t) < 300:
        return None
    px = bw.to_img(xy[::5])
    tt = t[::5]
    best = None
    W = int(dur * 5)
    for i in range(0, len(tt) - W, int(4 * 5)):
        seg_y = px[i:i + W, 1]
        seg_x = px[i:i + W, 0]
        if seg_y.max() > bw.FEET_Y[1] or seg_y.min() < bw.FEET_Y[0] or \
           seg_x.min() < bw.FEET_X[0] or seg_x.max() > bw.FEET_X[1]:
            continue
        m = float(np.median(seg_y))
        if best is None or m > best[0]:
            best = (m, float(tt[i]), float(tt[i + W - 1]))
    return (best[1], best[2]) if best else None


def process_window(pid, half, key, kind, t0, t1, prev, stride):
    geo = bw.window_geometry(half, float(pid), t0, t1)
    if geo is None:
        return False
    delta_p = PRIORS[half]
    vt0 = max(0.0, t0 - PAD_T - delta_p)
    dur = (t1 + PAD_T) - (t0 - PAD_T)
    dest = OUTV / f"{pid}_{key}.mp4"
    if not dest.exists():
        if not fetch_local(half, vt0, dur, geo["rect"], dest):
            print(f"{pid}[{key}]: fetch failed", flush=True)
            return False
    old_stride = bw.DET_STRIDE
    bw.DET_STRIDE = stride
    rows, nframes = bw.detect_clip(dest, geo["rect"])
    bw.DET_STRIDE = old_stride
    best = bw.refine_and_verify(rows, vt0, geo, delta_p, span=SPAN[half])
    if best is None:
        print(f"{pid}[{key}]: too few detections", flush=True)
        return False
    delta, (med, hitrate, n) = best
    verified = bool(med <= 55 and hitrate >= 0.6)
    # window-mean filtered speed for provenance
    v_peak = None
    tr_t, tr_xy = bw.half_tracks(half)[float(pid)]
    m = (tr_t >= t0) & (tr_t <= t1)
    if m.sum() > 40:
        from scipy.signal import butter, filtfilt
        b_, a_ = butter(4, 1.5 / 12.5, "low")
        vf = np.linalg.norm(np.gradient(filtfilt(b_, a_, tr_xy[m], axis=0), tr_t[m], axis=0), axis=1)
        v_peak = round(float(np.nanmax(vf)), 2)
    w = {"half": half, "k": key, "kind": kind, "fps": 25.0,
         "run": {"half": half, "t0": round(t0, 2), "t1": round(t1, 2), "v_peak": v_peak},
         "clip": dest.name, "rect": list(geo["rect"]), "vt0": round(vt0, 2),
         "frames": nframes, "delta": round(delta, 2), "median_err_px": round(med, 1),
         "hit_rate": round(hitrate, 3), "n_checked": n, "verified": verified,
         "boxes": bw.target_boxes(rows, vt0, geo, delta) if verified else []}
    prev["windows"] = [x for x in prev["windows"] if x.get("k") != key]
    prev["windows"].append(w)
    print(f"{pid}[{key}] {kind} err={med:.0f}px hit={hitrate:.2f} "
          f"-> {'OK' if verified else 'REJECTED'}", flush=True)
    return verified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="")
    ap.add_argument("--halves", default="1st,2nd")
    args = ap.parse_args()
    OUTJ.mkdir(parents=True, exist_ok=True)
    OUTV.mkdir(parents=True, exist_ok=True)
    want = set(args.pids.split(",")) if args.pids else None
    halves = [h for h in args.halves.split(",") if SRC[h].exists()]
    if not halves:
        print("no full-half source videos on disk")
        return

    for kf in sorted(KIN.glob("4*.json")):
        pid = kf.stem
        if want and pid not in want:
            continue
        kin = json.load(open(kf))
        obs = [h for h in kin["halves_observed"] if h in halves]
        if not obs:
            continue
        outf = OUTJ / f"{pid}.json"
        prev = json.load(open(outf)) if outf.exists() else {"pid": pid, "windows": []}
        done = {x.get("k") for x in prev["windows"]}
        # primary half = the one with more tracked time
        def minutes(h):
            tr = bw.half_tracks(h)
            return len(tr[float(pid)][0]) if float(pid) in tr else 0
        obs.sort(key=minutes, reverse=True)
        prim = obs[0]
        jobs = []
        runs = [r for r in kin.get("top_runs", []) if r["half"] == prim][:4]
        for j, r in enumerate(runs[:2]):
            jobs.append((prim, f"F{prim}_{j}", "fast", r["t0"], r["t1"]))
        for j, (a, b) in enumerate(away_segments(prim, float(pid))):
            jobs.append((prim, f"A{prim}_{j}", "away", a, b))
        big = big_segment(prim, float(pid))
        if big:
            jobs.append((prim, f"B{prim}_0", "big", big[0], big[1]))
        if len(obs) > 1:
            for j, (a, b) in enumerate(away_segments(obs[1], float(pid), n=1)):
                jobs.append((obs[1], f"A{obs[1]}_{j}", "away", a, b))
        ran = False
        for half, key, kind, t0, t1 in jobs:
            if key in done:
                continue
            stride = 2 if kind == "fast" else 3
            process_window(pid, half, key, kind, t0, t1, prev, stride)
            ran = True
        if ran:
            json.dump(prev, open(outf, "w"), indent=1)
        nv = sum(1 for x in prev["windows"] if x.get("verified"))
        print(f"{pid}: {nv} verified windows total", flush=True)


if __name__ == "__main__":
    main()
