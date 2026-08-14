"""Bring-your-own-footage lane: video -> tracks -> SAM 3 masks -> SAM 3D Body.

The upload endpoint stages a video under work/uploads/<id>/; this stage turns
it into the artifacts the showcase ships for the bundled match, minus what a
bare video cannot support - and it says so: nobody here is identified (a
track is detector + IoU continuity, numbered in order of appearance), there
is no tracker ground truth to verify against, and SAM 3D Body's depth is
model-inferred. What a cleaning rule removes is absent, not guessed.

Stages, restartable per upload id (caches under work/process/<id>/):
  source   probe the video (cv2), apply --start/--dur, cap processing fps
  detect   person boxes (torchvision RetinaNet, the detector build_windows
           uses) tracked by greedy IoU >= 0.3 with a 12-processed-frame
           coast; tracks shorter than 2 s are dropped, the --max-players
           largest by median box height are kept, and box holes up to 12
           processed frames are bridged linearly (continuity on both sides)
  crops    per-track crop videos: fixed union size (pad 0.25), smoothed
           centre -> work/process/<id>/crops/track<k>.mp4
  pose3d   SAM 3D Body per frame (~1 s/frame) on <= 150 evenly subsampled
           frames per track -> cached K3/K2/CT/T/ok npz
  skel3d   skelclean.clean3d -> store/uploads/<id>/skel3d/track<k>.json in
           the showcase skel3d schema (root-centred mm ints, per-joint
           nulls), so the same web viewer renders both
  overlay  per-frame box-prompted SAM 3 masks (amber 0.35, white 1 px
           outline) + the cleaned skeleton's 2D projection -> overlay.mp4
  publish  result.json + store/uploads/index.json

Usage: process_upload.py <video-or-upload-dir> [--fps-cap 25]
       [--max-players 8] [--start S] [--dur S]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import skelclean  # noqa: E402
from pipeline import build_showcase as show  # noqa: E402  (SAM 3 helper, encoder pattern, skel3d constants)

UPLOADS = (ROOT / "work" / "uploads").resolve()
PROCROOT = ROOT / "work" / "process"
OUTROOT = ROOT / "store" / "uploads"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

DET_W = 1920          # detection runs on frames downscaled to this width
DET_CONF = 0.35       # same person threshold as build_windows
IOU_MIN = 0.30        # greedy track match
COAST = 12            # processed frames a track survives unmatched
MIN_TRACK_S = 2.0
PAD = 0.25            # crop expansion around the tight box
POSE_MAX = 150        # SAM 3D Body frames per track (~1 s each)
RENDER_W = 960
A_MASK = 0.35
A_EDGE = 0.9
C_WHITE = (255, 255, 255)


# ---------------------------------------------------------------- source

def resolve_source(arg):
    """(video path, upload id); a work/uploads/<id> dir or file keeps its id"""
    p = Path(arg)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if p.is_dir():
        vids = sorted((f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXT),
                      key=lambda f: -f.stat().st_size)
        if not vids:
            sys.exit(f"no video file in {p}")
        return vids[0], p.name
    if not p.is_file():
        sys.exit(f"{arg}: not found")
    uid = (p.parent.name if p.parent.parent == UPLOADS
           else re.sub(r"[^A-Za-z0-9._-]", "_", p.stem)[:40])
    return p, uid


def probe(src, args):
    import cv2
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        sys.exit(f"cannot open {src}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if src_fps <= 0 or W <= 0 or H <= 0 or n_total <= 0:
        sys.exit(f"{src.name}: cv2 cannot read fps/size/frames from this file")
    f0 = int(round(args.start * src_fps))
    f1 = n_total if args.dur <= 0 else min(n_total, f0 + int(round(args.dur * src_fps)))
    if f0 >= f1:
        sys.exit("--start/--dur select no frames")
    stride = max(1, int(np.ceil(src_fps / args.fps_cap)))
    meta = {"src_fps": src_fps, "wh": [W, H], "f0": f0, "f1": f1,
            "stride": stride, "proc_fps": src_fps / stride,
            "n_proc": (f1 - f0 + stride - 1) // stride}
    source = {"name": src.name, "bytes": src.stat().st_size,
              "duration_s": round(n_total / src_fps, 3), "wh": [W, H],
              "fps": round(src_fps, 3)}
    return meta, source


# ---------------------------------------------------------------- detect

_det = None


def detector():
    """the person detector the repo already uses (build_windows.detector)"""
    global _det
    if _det is None:
        import torch
        import torchvision
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _det = (torchvision.models.detection.retinanet_resnet50_fpn_v2(weights="DEFAULT")
                .eval().to(dev), dev)
    return _det


def detect_persons(fr):
    """person boxes in source pixels; detection at <= DET_W wide"""
    import cv2
    import torch
    model, dev = detector()
    h, w = fr.shape[:2]
    s = min(1.0, DET_W / w)
    im = (cv2.resize(fr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
          if s < 1.0 else fr)
    t_ = (torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
          .permute(2, 0, 1).float().div(255).to(dev))
    with torch.no_grad():
        out = model([t_])[0]
    b = out["boxes"].cpu().numpy()
    l_ = out["labels"].cpu().numpy()
    sc = out["scores"].cpu().numpy()
    keep = (l_ == 1) & (sc > DET_CONF)
    return b[keep] / s


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def stage_detect(src, meta, proc, max_players):
    """detect + greedy-IoU track; returns [ {src_frame: box} ] per kept track"""
    import cv2
    tf = proc / "tracks.json"
    key = {"f0": meta["f0"], "f1": meta["f1"], "stride": meta["stride"],
           "max_players": max_players}
    if tf.exists():
        d = json.load(open(tf))
        if d.get("key") == key:
            print(f"  tracks.json cached: {len(d['tracks'])} tracks", flush=True)
            return [{int(i): b for i, b in t.items()} for t in d["tracks"]]
    cap = cv2.VideoCapture(str(src))
    if meta["f0"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["f0"])
    active, done = [], []
    i, n_proc = meta["f0"], 0
    t0 = time.time()
    while i < meta["f1"]:
        ret, fr = cap.read()
        if not ret:
            break
        if (i - meta["f0"]) % meta["stride"] == 0:
            dets = detect_persons(fr)
            n_old = len(active)
            pairs = sorted(((iou(active[a]["last"], dets[b]), a, b)
                            for a in range(n_old) for b in range(len(dets))
                            if iou(active[a]["last"], dets[b]) >= IOU_MIN),
                           reverse=True)
            used_a, used_b = set(), set()
            for v, a, b in pairs:
                if a in used_a or b in used_b:
                    continue
                used_a.add(a)
                used_b.add(b)
                tr = active[a]
                tr["boxes"][i] = [float(x) for x in dets[b]]
                tr["last"] = dets[b]
                tr["miss"] = 0
            survivors = []
            for a in range(n_old):
                tr = active[a]
                if a in used_a:
                    survivors.append(tr)
                else:
                    tr["miss"] += 1
                    (survivors if tr["miss"] <= COAST else done).append(tr)
            for b in range(len(dets)):
                if b not in used_b:
                    survivors.append({"boxes": {i: [float(x) for x in dets[b]]},
                                      "last": dets[b], "miss": 0})
            active = survivors
            n_proc += 1
            if n_proc % 250 == 0:
                print(f"  detect {n_proc}/{meta['n_proc']} frames, "
                      f"{len(active)} active tracks", flush=True)
        i += 1
    cap.release()
    done += active
    kept = []
    for tr in done:
        idxs = sorted(tr["boxes"])
        if len(idxs) >= 3 and (idxs[-1] - idxs[0]) / meta["src_fps"] >= MIN_TRACK_S:
            hs = [tr["boxes"][q][3] - tr["boxes"][q][1] for q in idxs]
            kept.append((float(np.median(hs)), tr))
    kept.sort(key=lambda x: -x[0])
    kept = [tr for _, tr in kept[:max_players]]
    kept.sort(key=lambda tr: min(tr["boxes"]))  # k = order of appearance
    tracks = []
    for tr in kept:
        boxes = tr["boxes"]
        idxs = sorted(boxes)
        full = dict(boxes)
        for lo, hi in zip(idxs[:-1], idxs[1:]):
            gap_p = (hi - lo) // meta["stride"] - 1  # missing processed frames
            if 0 < gap_p <= COAST:                   # continuity on both sides
                for q in range(lo + meta["stride"], hi, meta["stride"]):
                    t = (q - lo) / (hi - lo)
                    full[q] = [a + (b - a) * t for a, b in zip(boxes[lo], boxes[hi])]
        tracks.append(full)
    json.dump({"key": key,
               "tracks": [{str(i): b for i, b in t.items()} for t in tracks]},
              open(tf, "w"))
    print(f"  {len(done)} raw tracks -> {len(tracks)} kept "
          f"(>= {MIN_TRACK_S:g} s, top {max_players} by median height) "
          f"in {time.time() - t0:.0f}s", flush=True)
    return tracks


# ----------------------------------------------------------------- crops

def crop_geometry(boxes, W, H):
    """fixed crop size = union of padded boxes; per-frame smoothed centre"""
    from scipy.ndimage import uniform_filter1d
    idxs = sorted(boxes)
    arr = np.array([boxes[i] for i in idxs], float)
    cw = int(min(np.ceil((arr[:, 2] - arr[:, 0]).max() * (1 + 2 * PAD) / 2) * 2, W // 2 * 2))
    ch = int(min(np.ceil((arr[:, 3] - arr[:, 1]).max() * (1 + 2 * PAD) / 2) * 2, H // 2 * 2))
    cx = (arr[:, 0] + arr[:, 2]) / 2
    cy = (arr[:, 1] + arr[:, 3]) / 2
    if len(idxs) >= 5:
        cx = uniform_filter1d(cx, size=min(9, len(idxs)), mode="nearest")
        cy = uniform_filter1d(cy, size=min(9, len(idxs)), mode="nearest")
    rects = {}
    for j, i in enumerate(idxs):
        x0 = int(np.clip(round(cx[j] - cw / 2), 0, W - cw))
        y0 = int(np.clip(round(cy[j] - ch / 2), 0, H - ch))
        rects[i] = (x0, y0)
    return cw, ch, rects


def stage_crops(src, meta, proc, tracks):
    import cv2
    cdir = proc / "crops"
    cdir.mkdir(parents=True, exist_ok=True)
    W, H = meta["wh"]
    geo, ffs, parts = {}, {}, {}
    for k, boxes in enumerate(tracks):
        dest = cdir / f"track{k}.mp4"
        if dest.exists():
            continue
        cw, ch, rects = crop_geometry(boxes, W, H)
        part = dest.with_suffix(".part.mp4")
        ffs[k] = subprocess.Popen(
            [show.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{cw}x{ch}", "-r", str(meta["proc_fps"]), "-i", "-", "-an",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
             "-preset", "veryfast", "-movflags", "+faststart", str(part)],
            stdin=subprocess.PIPE)
        geo[k] = (cw, ch, rects)
        parts[k] = (part, dest)
    if not ffs:
        print("  all crop videos cached, skipped", flush=True)
        return
    cap = cv2.VideoCapture(str(src))
    if meta["f0"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["f0"])
    i = meta["f0"]
    t0 = time.time()
    while i < meta["f1"]:
        ret, fr = cap.read()
        if not ret:
            break
        if (i - meta["f0"]) % meta["stride"] == 0:
            for k, (cw, ch, rects) in geo.items():
                if i in rects:
                    x0, y0 = rects[i]
                    ffs[k].stdin.write(fr[y0:y0 + ch, x0:x0 + cw].tobytes())
        i += 1
    cap.release()
    for k, ff in ffs.items():
        ff.stdin.close()
        if ff.wait() != 0:
            sys.exit(f"crops: ffmpeg failed on track{k}")
        os.replace(*parts[k])
    print(f"  {len(ffs)} crop videos written in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- pose3d

def stage_pose3d(src, meta, proc, tracks):
    """SAM 3D Body on <= POSE_MAX evenly subsampled frames per track;
    reuses the build_biomech3d estimator (MPS model + CPU MHR rig)"""
    import cv2
    cache = proc / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    out, need = {}, {}
    for k, boxes in enumerate(tracks):
        cf = cache / f"track{k}.npz"
        if cf.exists():
            z = np.load(cf)
            out[k] = {q: z[q] for q in ("F", "K3", "K2", "CT", "T", "ok")}
            continue
        sel = np.array(sorted(boxes))
        if len(sel) > POSE_MAX:
            sel = sel[np.unique(np.linspace(0, len(sel) - 1, POSE_MAX)
                                .round().astype(int))]
        for i in sel:
            need.setdefault(int(i), []).append(k)
    if not need:
        print("  all pose caches present, skipped", flush=True)
        return out
    from pipeline.build_biomech3d import estimator
    est = estimator()
    acc = {k: {"F": [], "K3": [], "K2": [], "CT": [], "T": [], "ok": []}
           for ks in need.values() for k in ks}
    cap = cv2.VideoCapture(str(src))
    if meta["f0"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["f0"])
    i = meta["f0"]
    last = max(need)
    t0 = time.time()
    n_done = 0
    while i <= last:
        ret, fr = cap.read()
        if not ret:
            break
        if i in need:
            ks = need[i]
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            bxs = np.array([tracks[k][i] for k in ks], np.float32)
            try:
                res = est.process_one_image(rgb, bboxes=bxs, inference_type="body")
            except Exception as e:
                print(f"  frame {i}: batched {type(e).__name__}; retrying per box",
                      flush=True)
                res = []
                for b in bxs:
                    try:
                        r1 = est.process_one_image(rgb, bboxes=b.reshape(1, 4),
                                                   inference_type="body")
                        res.append(r1[0] if r1 else None)
                    except Exception as e2:
                        print(f"  frame {i}: {type(e2).__name__} {e2}", flush=True)
                        res.append(None)
            for j, k in enumerate(ks):
                o = res[j] if j < len(res) else None
                a = acc[k]
                a["F"].append(i)
                a["T"].append(i / meta["src_fps"])
                if o is not None:
                    a["K3"].append(o["pred_keypoints_3d"][:70].astype(np.float32))
                    a["K2"].append(o["pred_keypoints_2d"][:70].astype(np.float32))
                    a["CT"].append(o["pred_cam_t"].astype(np.float32))
                    a["ok"].append(True)
                    n_done += 1
                else:
                    a["K3"].append(np.zeros((70, 3), np.float32))
                    a["K2"].append(np.zeros((70, 2), np.float32))
                    a["CT"].append(np.zeros(3, np.float32))
                    a["ok"].append(False)
        i += 1
    cap.release()
    dt = time.time() - t0
    print(f"  {n_done} reconstructions in {dt:.0f}s "
          f"({dt / max(n_done, 1):.2f}s/frame)", flush=True)
    for k, a in acc.items():
        z = {"F": np.array(a["F"], np.int32), "K3": np.array(a["K3"]),
             "K2": np.array(a["K2"]), "CT": np.array(a["CT"]),
             "T": np.array(a["T"]), "ok": np.array(a["ok"], bool)}
        np.savez_compressed(cache / f"track{k}.npz", **z)
        out[k] = z
    return out


# ---------------------------------------------------------------- skel3d

def stage_skel3d(uid, out_dir, pose, meta):
    """clean3d -> skel3d/track<k>.json in the showcase schema; no pid, ever"""
    from pipeline.build_biomech3d import fit_ground
    sdir = out_dir / "skel3d"
    sdir.mkdir(parents=True, exist_ok=True)
    cleaned = {}
    for k in sorted(pose):
        z = pose[k]
        F = z["F"]
        K3 = z["K3"].astype(float)
        K2 = z["K2"]
        CT = z["CT"].astype(float)
        T = z["T"]
        okm = z["ok"].astype(bool)
        n = len(T)
        fps3 = (float((n - 1) / (T[-1] - T[0])) if n > 1 and T[-1] > T[0]
                else meta["proc_fps"])
        K3o, oko, rep = skelclean.clean3d(K3, okm, fps3)
        # ground plane: RANSAC on the heel/toe cloud in camera space (the
        # build_biomech3d fit), re-referenced to the root-centred frame
        foot = [K3[i][j] + CT[i] for i in range(n) if okm[i]
                for j in (skelclean.J70["l_heel"], skelclean.J70["r_heel"],
                          skelclean.J70["l_toe"], skelclean.J70["r_toe"])]
        gp = fit_ground(foot) if len(foot) >= 60 else None
        ground = None
        if gp:
            gn, gp0 = np.array(gp["n"]), np.array(gp["p0"])
            ds = []
            for i in range(n):
                hips = K3o[i, [show.L_HIP, show.R_HIP]]
                if oko[i] and np.isfinite(hips).all():
                    ds.append(float(gn @ (gp0 - CT[i] - hips.mean(axis=0))))
            if ds:
                ground = {"n": [round(float(v), 4) for v in gn],
                          "p0": [round(float(v), 3) for v in gn * np.median(ds)],
                          "inlier_frac": gp["inlier_frac"]}
        frames = []
        broken = 0
        present = np.zeros((n, len(show.MHR_IDX)), bool)
        for i in range(n):
            hips = K3o[i, [show.L_HIP, show.R_HIP]]
            if not oko[i] or not np.isfinite(hips).all():
                frames.append(None)
                continue
            root = hips.mean(axis=0)
            row = []
            for jj, j in enumerate(show.MHR_IDX):
                v = K3o[i, j]
                if np.isfinite(v).all():
                    mm = np.round((v - root) * 1000).astype(int)
                    if np.abs(mm).max() >= 3000:
                        broken += 1        # a root-centred joint beyond 3 m is
                        row.append(None)   # broken, not a body - withheld
                        continue
                    row.append([int(mm[0]), int(mm[1]), int(mm[2])])
                    present[i, jj] = True
                else:
                    row.append(None)  # removed by the cleaning rules; not guessed
            frames.append(row)
        rep = show.jnum(rep)
        if broken:
            rep["joints_dropped_range"] = int(broken)
        obj = {"track": k, "pid": None, "half": None, "fps": round(fps3, 3),
               "t0_clip": round(float(T[0]), 2), "n": n,
               "names": show.MHR_NAMES, "bones": [list(b) for b in show.MHR_BONES],
               "frames": frames, "ground": ground, "clean": rep,
               "source": ("SAM 3D Body (MHR rig) monocular 3D on an uploaded "
                          "video; depth is model-inferred; identity unverified "
                          "(track index only)")}
        json.dump(obj, open(sdir / f"track{k}.json", "w"), separators=(",", ":"))
        n_present = sum(1 for fr in frames if fr is not None)
        cleaned[k] = {"present": present, "F": F, "K2": K2, "rep": rep}
        print(f"  track{k}: {n_present}/{n} frames, "
              f"{rep['pct_joints_dropped']}% joint obs dropped", flush=True)
    return cleaned


# --------------------------------------------------------------- overlay

def stage_overlay(src, meta, proc, out_dir, tracks, cleaned):
    """SAM 3 masks (per-frame box prompts) + cleaned 2D skeleton -> overlay.mp4"""
    import cv2
    out_mp4 = out_dir / "overlay.mp4"
    stat_f = proc / "mask_px.json"
    if out_mp4.exists() and stat_f.exists():
        print("  overlay.mp4 cached, skipped", flush=True)
        return json.load(open(stat_f))
    W, H = meta["wh"]
    rw = min(RENDER_W, W // 2 * 2)
    rh = int(round(H * rw / W / 2)) * 2
    sx, sy = rw / W, rh / H
    # per-track 2D skeleton, only where a cleaned 3D pose exists for the frame
    skel = {k: {} for k in cleaned}
    for k, c in cleaned.items():
        for row, i in enumerate(c["F"]):
            if c["present"][row].any():
                skel[k][int(i)] = (c["K2"][row], c["present"][row])
    part = out_mp4.with_suffix(".part.mp4")
    ff = subprocess.Popen(
        [show.FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{rw}x{rh}", "-r", str(meta["proc_fps"]), "-i", "-", "-an",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
         "-preset", "slow", "-movflags", "+faststart", str(part)],
        stdin=subprocess.PIPE)
    kern = np.ones((3, 3), np.uint8)
    px_sum = {k: 0 for k in range(len(tracks))}
    px_n = {k: 0 for k in range(len(tracks))}
    cap = cv2.VideoCapture(str(src))
    if meta["f0"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, meta["f0"])
    i, nfr = meta["f0"], 0
    t0 = time.time()
    while i < meta["f1"]:
        ret, fr = cap.read()
        if not ret:
            break
        if (i - meta["f0"]) % meta["stride"] == 0:
            small = cv2.resize(fr, (rw, rh), interpolation=cv2.INTER_AREA)
            ks = [k for k in range(len(tracks)) if i in tracks[k]]
            if ks:
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                bxs = [[tracks[k][i][0] * sx, tracks[k][i][1] * sy,
                        tracks[k][i][2] * sx, tracks[k][i][3] * sy] for k in ks]
                masks = show.masks_for_boxes(rgb, bxs)
                un = np.zeros((rh, rw), bool)
                for j, k in enumerate(ks):
                    un |= masks[j]
                    px_sum[k] += int(masks[j].sum())
                    px_n[k] += 1
                if un.any():
                    lay = small[un].astype(np.float32)
                    small[un] = (lay * (1 - A_MASK)
                                 + np.array(show.C_AMBER) * A_MASK).astype(np.uint8)
                    edge = (cv2.dilate(un.astype(np.uint8), kern)
                            - un.astype(np.uint8)).astype(bool)
                    le = small[edge].astype(np.float32)
                    small[edge] = (le * (1 - A_EDGE)
                                   + np.array(C_WHITE) * A_EDGE).astype(np.uint8)
            for k in range(len(tracks)):
                s_ = skel.get(k, {}).get(i)
                if s_ is None:
                    continue
                K2, pres = s_
                pts = {}
                for jj, j in enumerate(show.MHR_IDX):
                    if pres[jj] and np.isfinite(K2[j]).all():
                        pts[jj] = (int(round(K2[j][0] * sx)),
                                   int(round(K2[j][1] * sy)))
                for a, b in show.MHR_BONES:
                    if a in pts and b in pts:
                        cv2.line(small, pts[a], pts[b], show.C_BONE, 2, cv2.LINE_AA)
                for q in pts:
                    cv2.circle(small, pts[q], 2, show.C_BONE, -1, cv2.LINE_AA)
            ff.stdin.write(small.tobytes())
            nfr += 1
            if nfr % 100 == 0:
                print(f"  overlay {nfr}/{meta['n_proc']} frames", flush=True)
        i += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("overlay: ffmpeg failed")
    os.replace(part, out_mp4)
    stats = {str(k): (round(px_sum[k] / px_n[k], 1) if px_n[k] else None)
             for k in px_sum}
    json.dump(stats, open(stat_f, "w"))
    print(f"  overlay.mp4: {nfr} frames at {meta['proc_fps']:g} fps "
          f"in {time.time() - t0:.0f}s", flush=True)
    return stats


# --------------------------------------------------------------- publish

def stage_publish(uid, source, out_dir, tracks, cleaned, stats, meta):
    rows = []
    for k, boxes in enumerate(tracks):
        idxs = sorted(boxes)
        rows.append({"k": k, "frames": len(idxs),
                     "seconds": round((idxs[-1] - idxs[0]) / meta["src_fps"], 2),
                     "mask_px_mean": stats.get(str(k)),
                     "skel3d": f"uploads/{uid}/skel3d/track{k}.json",
                     "crop": f"work/process/{uid}/crops/track{k}.mp4",
                     "clean": cleaned[k]["rep"]})
    notes = [
        "no identity: a track is detector + IoU continuity, numbered in order "
        "of appearance; nobody is named and nothing verifies who is who",
        "no tracker ground truth: unlike the shipped match there is no "
        "trajectory to verify boxes against",
        "monocular depth is model-inferred (SAM 3D Body); 3D positions are "
        "model output, not measurement",
        f"masks are per-frame box-prompted SAM 3; a box hole longer than "
        f"{COAST} processed frames gets no mask or skeleton - absent, not guessed",
        f"3D poses are subsampled to <= {POSE_MAX} frames per track; overlay "
        "frames without a reconstruction show masks only",
        f"mask_px_mean is measured at the overlay render size ({RENDER_W} px wide)",
    ]
    obj = {"id": uid, "source": source, "n_tracks": len(tracks),
           "tracks": rows, "notes": notes}
    json.dump(show.jnum(obj), open(out_dir / "result.json", "w"), indent=1)
    OUTROOT.mkdir(parents=True, exist_ok=True)
    idxf = OUTROOT / "index.json"
    idx = json.load(open(idxf)) if idxf.exists() else []
    idx = [e for e in idx if e.get("id") != uid]
    idx.append({"id": uid,
                "processed_at": datetime.now().isoformat(timespec="seconds"),
                "n_tracks": len(tracks)})
    json.dump(idx, open(idxf, "w"), indent=1)
    print(f"  result.json: {len(rows)} tracks; index.json: {len(idx)} uploads",
          flush=True)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(
        description="process an uploaded video: person tracks -> SAM 3 masks "
                    "+ crops -> SAM 3D Body -> cleaned skeletons")
    ap.add_argument("src", help="video file or work/uploads/<id> directory")
    ap.add_argument("--fps-cap", type=float, default=25.0,
                    help="max processing fps; higher sources are strided down")
    ap.add_argument("--max-players", type=int, default=8,
                    help="keep this many tracks, largest by median box height")
    ap.add_argument("--start", type=float, default=0.0, help="trim start, s")
    ap.add_argument("--dur", type=float, default=0.0, help="trim length, s (0 = all)")
    args = ap.parse_args()

    print("== source", flush=True)
    src, uid = resolve_source(args.src)
    meta, source = probe(src, args)
    out_dir = OUTROOT / uid
    proc = PROCROOT / uid
    if (out_dir / "result.json").exists() and (out_dir / "overlay.mp4").exists():
        print(f"  {uid}: already processed "
              f"(delete store/uploads/{uid} to redo)", flush=True)
        return
    proc.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  {src.name}: {source['wh'][0]}x{source['wh'][1]} @ "
          f"{source['fps']:g} fps, {source['duration_s']}s; processing "
          f"{meta['n_proc']} frames at {meta['proc_fps']:g} fps", flush=True)

    print("== detect", flush=True)
    tracks = stage_detect(src, meta, proc, args.max_players)
    if not tracks:
        sys.exit(f"no track lasted {MIN_TRACK_S:g} s - nothing to process")
    print("== crops", flush=True)
    stage_crops(src, meta, proc, tracks)
    print("== pose3d", flush=True)
    pose = stage_pose3d(src, meta, proc, tracks)
    print("== skel3d", flush=True)
    cleaned = stage_skel3d(uid, out_dir, pose, meta)
    print("== overlay", flush=True)
    stats = stage_overlay(src, meta, proc, out_dir, tracks, cleaned)
    print("== publish", flush=True)
    stage_publish(uid, source, out_dir, tracks, cleaned, stats, meta)


if __name__ == "__main__":
    main()
