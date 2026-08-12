"""Fetch and verify one native-resolution crop window per player run.

For each player: take the best runs from the kinematics artifact, project the
tracker trajectory into panorama pixels through the pitch-keypoint TPS, stream
a native crop of that window from the source video, run a person detector, and
refine the tracker->video offset locally. A window is kept only when the
nearest detection FOLLOWS the projected trajectory - that per-clip trajectory
verification is what licenses putting a name from the team sheet on a body from
the footage.

Writes work/windows/<pid>_<k>.mp4 and store/build/windows/<pid>.json.
Usage: build_windows.py [--half 1st|2nd] [--pids 467324,...]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parent.parent
MDIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092")
KIN = ROOT / "store" / "build" / "kinematics"
OUTJ = ROOT / "store" / "build" / "windows"
OUTV = ROOT / "work" / "windows"
PITCH = np.array([105.0, 68.0])
FPS = 25.0
PAD_T = 3.0
DET_STRIDE = 2           # detect at 12.5 Hz
PRIORS = {"1st": 10.9, "2nd": -84.0}
DRIVE = {"1st": "1QMqmairWx_U8TCCPZ4ke56p_vkmLa1Ea", "2nd": "1UThd91AkBiQAogezNnJoOB4kKAz0p6IS"}
FEET_Y = (900, 1870)     # visible + big enough band, native px
FEET_X = (250, 3590)

kp = json.load(open(MDIR / "keypoints.json"))
_world = np.array([eval(k) for k in kp], float)
_img = np.array(list(kp.values()), float)
to_img = RBFInterpolator(_world, _img, kernel="thin_plate_spline")

_al2 = Path("/private/tmp/claude-501/-Users-hive-Claude-Code/38063c36-4b18-4ee7-9327-2807358adf5b/scratchpad/align_refined_2nd.json")
if _al2.exists():
    PRIORS["2nd"] = json.load(open(_al2))["delta"]

_tracks = {}

def half_tracks(half):
    if half not in _tracks:
        d = np.load(MDIR / f"tracker_pos_{half}.npz", allow_pickle=True)
        f, p, l = d["frames"], d["pid"], d["loc"]
        o = np.lexsort((f, p))
        f, p, l = f[o], p[o], l[o] * PITCH
        _tracks[half] = {q: (f[p == q] / FPS, l[p == q]) for q in np.unique(p)}
    return _tracks[half]


def window_geometry(half, pid, t0, t1):
    """crop rect + projected trajectory for [t0-PAD, t1+PAD]; None if off-band"""
    t, xy = half_tracks(half)[pid]
    m = (t >= t0 - PAD_T) & (t <= t1 + PAD_T)
    if m.sum() < 50:
        return None
    tt, px = t[m], to_img(xy[m])
    if not (FEET_Y[0] < np.median(px[:, 1]) and px[:, 1].min() > FEET_Y[0] - 150
            and px[:, 1].max() < FEET_Y[1] and px[:, 0].min() > FEET_X[0]
            and px[:, 0].max() < FEET_X[1]):
        return None
    x0 = max(0, int(px[:, 0].min() - 320)); x1 = min(3840, int(px[:, 0].max() + 320))
    y0 = max(0, int(px[:, 1].min() - 560)); y1 = min(1906, int(px[:, 1].max() + 190))
    return {"t": tt, "px": px, "rect": (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)}


def fetch(half, vt0, dur, rect, dest):
    x0, y0, w, h = rect
    part = dest.with_name(dest.name + ".part.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-seekable", "1",
           "-ss", f"{vt0:.2f}", "-i", f"http://127.0.0.1:8765/{DRIVE[half]}",
           "-t", f"{dur:.2f}", "-vf", f"crop={w}:{h}:{x0}:{y0}",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-y", str(part)]
    import os
    import time
    for _ in range(5):
        r = subprocess.run(cmd, capture_output=True)
        # a fetch only counts when ffmpeg exited clean AND the clip is whole
        if r.returncode == 0 and part.exists() and part.stat().st_size > 200_000:
            os.replace(part, dest)
            return True
        part.unlink(missing_ok=True)
        time.sleep(4)
    return False


_model = None

def detector():
    global _model
    if _model is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _model = (torchvision.models.detection.retinanet_resnet50_fpn_v2(weights="DEFAULT")
                  .eval().to(dev), dev)
    return _model


def detect_clip(path, rect):
    model, dev = detector()
    x0, y0 = rect[0], rect[1]
    cap = cv2.VideoCapture(str(path))
    rows = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % DET_STRIDE == 0:
            t_ = torch.from_numpy(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(dev)
            with torch.no_grad():
                out = model([t_])[0]
            b = out["boxes"].cpu().numpy(); l_ = out["labels"].cpu().numpy(); s = out["scores"].cpu().numpy()
            keep = (l_ == 1) & (s > 0.35)
            rows.append((i, b[keep] + np.array([x0, y0, x0, y0]), s[keep]))
        i += 1
    cap.release()
    return rows, i


def refine_and_verify(rows, vt0, geo, prior, fps=FPS, span=3.0):
    """best local delta and the identity-verification stats at it"""
    tt, px = geo["t"], geo["px"]
    def stats(delta):
        errs, hits = [], 0
        for i, boxes, _ in rows:
            mt = vt0 + i / fps + delta
            if mt < tt[0] or mt > tt[-1] or not len(boxes):
                continue
            feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
            p_ = np.array([np.interp(mt, tt, px[:, 0]), np.interp(mt, tt, px[:, 1])])
            e = np.min(np.linalg.norm(feet - p_, axis=1))
            errs.append(e)
            hits += e < 70
        if len(errs) < 20:
            return None
        return float(np.median(errs)), hits / len(errs), len(errs)
    best = None
    for delta in np.arange(prior - span, prior + span + 0.01, 0.1):
        s = stats(delta)
        if s and (best is None or s[0] < best[1][0]):
            best = (float(delta), s)
    return best


def target_boxes(rows, vt0, geo, delta, fps=FPS):
    """per detected frame, the box nearest the projected point (within 110 px)"""
    tt, px = geo["t"], geo["px"]
    out = []
    for i, boxes, scores in rows:
        mt = vt0 + i / fps + delta
        if mt < tt[0] or mt > tt[-1] or not len(boxes):
            continue
        feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
        p_ = np.array([np.interp(mt, tt, px[:, 0]), np.interp(mt, tt, px[:, 1])])
        d = np.linalg.norm(feet - p_, axis=1)
        j = int(np.argmin(d))
        if d[j] < 110:
            out.append({"i": i, "box": [round(float(v), 1) for v in boxes[j]],
                        "err": round(float(d[j]), 1), "score": round(float(scores[j]), 3)})
    return out


def pick_runs(kin, half_filter):
    """(biomech run, portrait run) - fastest valid and biggest-on-screen valid"""
    cands = []
    for r in kin["top_runs"]:
        if half_filter and r["half"] != half_filter:
            continue
        geo = window_geometry(r["half"], float(kin["pid"]), r["t0"], r["t1"])
        if geo is not None:
            ysz = float(np.median(geo["px"][:, 1]))
            cands.append((r, geo, ysz))
        if len(cands) >= 6:
            break
    if not cands:
        return []
    fastest = max(cands, key=lambda c: c[0]["v_peak"])
    biggest = max(cands, key=lambda c: c[2])
    picks = [fastest]
    if biggest[0] is not fastest[0]:
        picks.append(biggest)
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", default="1st")
    ap.add_argument("--pids", default="")
    args = ap.parse_args()
    OUTJ.mkdir(parents=True, exist_ok=True)
    OUTV.mkdir(parents=True, exist_ok=True)
    want = set(args.pids.split(",")) if args.pids else None

    for kf in sorted(KIN.glob("4*.json")):
        pid = kf.stem
        if want and pid not in want:
            continue
        kin = json.load(open(kf))
        if args.half not in kin["halves_observed"]:
            continue
        outf = OUTJ / f"{pid}.json"
        prev = json.load(open(outf)) if outf.exists() else {"pid": pid, "windows": []}
        if any(w["half"] == args.half and w["verified"] for w in prev["windows"]):
            continue
        picks = pick_runs(kin, args.half)
        if not picks:
            prev["windows"].append({"half": args.half, "verified": False,
                                    "why": "no run stays inside the near-camera band"})
            json.dump(prev, open(outf, "w"), indent=1)
            print(f"{pid}: no usable run in {args.half}", flush=True)
            continue
        for k, (run, geo, _) in enumerate(picks):
            delta_p = PRIORS[args.half]
            vt0 = max(0.0, run["t0"] - PAD_T - delta_p)
            dur = (run["t1"] + PAD_T) - (run["t0"] - PAD_T)
            dest = OUTV / f"{pid}_{args.half}_{k}.mp4"
            if not dest.exists():
                if not fetch(args.half, vt0, dur, geo["rect"], dest):
                    print(f"{pid}[{k}]: fetch failed", flush=True)
                    continue
            rows, nframes = detect_clip(dest, geo["rect"])
            best = refine_and_verify(rows, vt0, geo, delta_p)
            if best is None:
                print(f"{pid}[{k}]: too few detections", flush=True)
                continue
            delta, (med, hitrate, n) = best
            verified = bool(med <= 55 and hitrate >= 0.6)
            w = {"half": args.half, "k": k, "kind": "fastest" if k == 0 else "biggest",
                 "run": run, "clip": dest.name, "rect": list(geo["rect"]),
                 "vt0": round(vt0, 2), "frames": nframes,
                 "delta": round(delta, 2), "median_err_px": round(med, 1),
                 "hit_rate": round(hitrate, 3), "n_checked": n, "verified": verified,
                 "boxes": target_boxes(rows, vt0, geo, delta) if verified else []}
            prev["windows"] = [x for x in prev["windows"]
                               if not (x.get("half") == args.half and x.get("k") == k)]
            prev["windows"].append(w)
            json.dump(prev, open(outf, "w"), indent=1)
            print(f"{pid}[{k}] {args.half} v_peak={run['v_peak']} delta={delta:+.1f} "
                  f"err={med:.0f}px hit={hitrate:.2f} -> {'OK' if verified else 'REJECTED'}", flush=True)


if __name__ == "__main__":
    main()
