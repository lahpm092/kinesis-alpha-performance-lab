"""Scenes from footage already on disk - no Drive required.

Two local sources exist for match 117092:
  - biomech_alt.mkv: 28 s of NATIVE 1st-half panorama (video t 2616-2644)
  - master_2nd.mkv:  198 s of the 2nd half at 3200 px / 12.5 fps from video t 0
The band crop is upscaled to native coordinates, chunked into scene windows,
and pushed through the same detector + trajectory verification as streamed
scenes. 12.5 fps windows are tagged so biomech skips them (portraits only).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import torch  # noqa: E402
import pipeline.build_windows as bw  # noqa: E402

MDIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092")
OUTJ = ROOT / "store" / "build" / "windows"
OUTS = ROOT / "store" / "build" / "scenes"
OUTV = ROOT / "work" / "windows"
BAND = (0, 0, 3840, 1906)         # local sources keep the whole frame
Y_EVAL = (430, 1860)              # rows where a player is big enough to use


def detect_tiled(path, stride):
    """RetinaNet over 2x4 overlapping tiles of every stride-th native frame"""
    model, dev = bw.detector()
    cap = cv2.VideoCapture(str(path))
    rows = []
    rows_y = [(360, 1180), (1020, 1906)]
    xs = [0, 900, 1800, 2700, 3840]
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            dets = []
            for (ty0, ty1) in rows_y:
                for c in range(4):
                    tx0, tx1 = xs[c], min(xs[c + 1] + 180, 3840)
                    tile = fr[ty0:ty1, tx0:tx1]
                    t_ = torch.from_numpy(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                                          ).permute(2, 0, 1).float().div(255).to(dev)
                    with torch.no_grad():
                        out = model([t_])[0]
                    b = out["boxes"].cpu().numpy(); l_ = out["labels"].cpu().numpy()
                    s = out["scores"].cpu().numpy()
                    keep = (l_ == 1) & (s > 0.35)
                    for bb, sc in zip(b[keep], s[keep]):
                        dets.append((bb[0] + tx0, bb[1] + ty0, bb[2] + tx0, bb[3] + ty0, sc))
            # dedupe overlaps, best score wins
            dets.sort(key=lambda d: -d[4])
            kept = []
            for d in dets:
                cx, cy = (d[0] + d[2]) / 2, d[3]
                if all((cx - (k[0] + k[2]) / 2) ** 2 + (cy - k[3]) ** 2 > 34 ** 2 for k in kept):
                    kept.append(d)
            boxes = np.array([[k[0], k[1], k[2], k[3]] for k in kept]) if kept else np.zeros((0, 4))
            scores = np.array([k[4] for k in kept])
            rows.append((i, boxes, scores))
        i += 1
    cap.release()
    return rows, i

SOURCES = [
    {"name": "alt1", "half": "1st", "path": MDIR / "biomech_alt.mkv",
     "video_t0": 2616.0, "scale": 1.0, "fps": 25.0, "chunk_s": 28.0, "span": 3.0},
    {"name": "m2nd", "half": "2nd", "path": MDIR / "master_2nd.mkv",
     "video_t0": 0.0, "scale": 3200 / 3840, "fps": 12.5, "chunk_s": 22.0, "span": 8.0},
]


def band_clip(src, out):
    """bring the source to native 3840x1906 coordinates"""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src["path"]),
           "-vf", "scale=3840:1906", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-y", str(out)]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    OUTJ.mkdir(parents=True, exist_ok=True)
    OUTS.mkdir(parents=True, exist_ok=True)
    OUTV.mkdir(parents=True, exist_ok=True)
    for src in SOURCES:
        if not src["path"].exists():
            print(f"{src['name']}: source missing", flush=True)
            continue
        full = OUTV / f"local_{src['name']}_band.mp4"
        if not full.exists():
            if not band_clip(src, full):
                print(f"{src['name']}: band crop failed", flush=True)
                continue
        # duration from the file itself
        import cv2
        cap = cv2.VideoCapture(str(full))
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        dur = nfr / src["fps"]
        tracks = bw.half_tracks(src["half"])
        delta_p = bw.PRIORS[src["half"]]
        n_chunks = max(1, int(dur // src["chunk_s"]))
        for c in range(n_chunks):
            vt0 = src["video_t0"] + c * src["chunk_s"]
            cdur = min(src["chunk_s"], dur - c * src["chunk_s"])
            if cdur < 8:
                continue
            name = f"scene_{src['half']}_L{src['name']}_{c}"
            if (OUTS / f"{name}.json").exists():
                continue
            mt0_probe = vt0 + delta_p
            n_in_band = 0
            for q, (t, xy) in tracks.items():
                m = (t >= mt0_probe - 2) & (t <= mt0_probe + cdur + 2)
                if m.sum() < 40:
                    continue
                py = bw.to_img(xy[m][::10])
                if Y_EVAL[0] < float(np.median(py[:, 1])) < Y_EVAL[1]:
                    n_in_band += 1
            if n_in_band == 0:
                print(f"{name}: no tracked players in band, skipped", flush=True)
                continue
            dest = OUTV / f"{name}.mp4"
            if not dest.exists():
                i0 = int((vt0 - src["video_t0"]) * src["fps"])
                cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
                       "-i", str(full), "-vf", f"select=gte(n\\,{i0})",
                       "-frames:v", str(int(cdur * src["fps"])),
                       "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                       "-y", str(dest)]
                if subprocess.run(cmd, capture_output=True).returncode != 0:
                    print(f"{name}: chunk failed", flush=True)
                    continue
            rows, nframes = detect_tiled(dest, 2)
            mt0 = vt0 + delta_p
            kept = 0
            scene_log = {"name": name, "vt0": vt0, "fps": src["fps"], "players": {}}
            for q, (t, xy) in tracks.items():
                pid = str(int(q))
                m = (t >= mt0 - src["span"] - 2) & (t <= mt0 + cdur + src["span"] + 2)
                if m.sum() < 40:
                    continue
                geo = {"t": t[m], "px": bw.to_img(xy[m]), "rect": BAND}
                med_y = float(np.median(geo["px"][:, 1]))
                if not (Y_EVAL[0] < med_y < Y_EVAL[1]):
                    continue
                best = bw.refine_and_verify(rows, vt0, geo, delta_p, fps=src["fps"], span=src["span"])
                if best is None:
                    continue
                delta, (med, hitrate, n) = best
                verified = bool(med <= 55 and hitrate >= 0.6)
                boxes = bw.target_boxes(rows, vt0, geo, delta, fps=src["fps"]) if verified else []
                scene_log["players"][pid] = {"median_err_px": round(med, 1),
                                             "hit_rate": round(hitrate, 2),
                                             "verified": verified, "n_boxes": len(boxes)}
                if not verified or len(boxes) < (25 if src["fps"] >= 20 else 14):
                    continue
                sel = xy[m]
                tm = t[m]
                from scipy.signal import butter, filtfilt
                if len(tm) > 40:
                    b_, a_ = butter(4, 1.5 / 12.5, "low")
                    vf = np.linalg.norm(np.gradient(filtfilt(b_, a_, sel, axis=0), tm, axis=0), axis=1)
                else:
                    vf = np.zeros(1)
                w = {"half": src["half"], "k": f"L{src['name']}_{c}", "kind": "scene-local",
                     "fps": src["fps"],
                     "run": {"half": src["half"], "t0": round(mt0, 2), "t1": round(mt0 + cdur, 2),
                             "v_peak": round(float(np.nanmax(vf)), 2)},
                     "clip": dest.name, "rect": list(BAND), "vt0": round(vt0, 2),
                     "frames": nframes, "delta": round(delta, 2),
                     "median_err_px": round(med, 1), "hit_rate": round(hitrate, 3),
                     "n_checked": n, "verified": True, "boxes": boxes}
                outf = OUTJ / f"{pid}.json"
                prev = json.load(open(outf)) if outf.exists() else {"pid": pid, "windows": []}
                prev["windows"] = [x for x in prev["windows"]
                                   if not (x.get("k") == w["k"] and x.get("half") == w["half"])]
                prev["windows"].append(w)
                json.dump(prev, open(outf, "w"), indent=1)
                kept += 1
            json.dump(scene_log, open(OUTS / f"{name}.json", "w"), indent=1)
            print(f"{name}: {kept} players verified", flush=True)


if __name__ == "__main__":
    main()
