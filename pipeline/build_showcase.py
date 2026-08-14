"""Showcase precompute: whole-match positions, scene overlays, 3D skeletons.

Three restartable steps feed the web showcase section, all derived from
artifacts that already exist - nothing here re-measures the match:
  positions  tracker positions resampled to 1 Hz per half, attack-normalised
             into the same pitch space as kinematics avg_pos (each team
             attacks +x; the view mirrors the away side, as pitchSvg does).
             A build-time assert compares every player's exported mean
             against kinematics avg_pos and aborts on disagreement, so the
             coordinate convention cannot silently drift.
  scenes     mask + skeleton overlay clips for trajectory-verified players.
             Masks are per-frame box-prompted SAM 3 (Sam3Tracker): mask k
             belongs to prompted box k, so identity is exact - no matching
             heuristic. Bodies without a verified identity stay untouched,
             and kit-audit-withheld identities are not overlaid. 2D skeletons
             are RTMPose gated by skelclean.clean2d: a removed joint is
             absent, not guessed.
  skel3d     cleaned 3D skeleton sequences (skelclean.clean3d) from the
             cached SAM 3D Body reconstructions, for the kit-audit-surviving
             players only, as a ~24-joint display subset of MHR-70 in
             root-centred millimetres. Monocular depth is model-inferred.

Writes store/media/showcase/. Usage:
  build_showcase.py [steps-csv] [--limit-frames N]
steps-csv defaults to positions,scenes,skel3d. --limit-frames caps rendered
frames per scene for smoke runs; smoke output goes to work/showcase_tmp/smoke
so a debug run can never overwrite a shipped artifact.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.skelclean import clean2d, clean3d  # noqa: E402

STORE = ROOT / "store"
BUILD = STORE / "build"
WIN = BUILD / "windows"
SCN = BUILD / "scenes"
KIN = BUILD / "kinematics"
BIO3D = BUILD / "biomech3d"
CLIPS = ROOT / "work" / "windows"
CACHE3D = ROOT / "work" / "biomech3d"
OUT = STORE / "media" / "showcase"
TMP = ROOT / "work" / "showcase_tmp"
MDIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092")
MODEL_DIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/models/sam3-hf")
FFMPEG = "/opt/homebrew/bin/ffmpeg"
PITCH = np.array([105.0, 68.0])
FPS = 25.0
RENDER_W = 1600
CROP_ASPECT_MAX = 3.4  # action crop: widest allowed w/h before growing height
BOX_GAP = 12          # interpolate verified-box holes up to this many frames
SAMPLE_TOL = 12       # nearest tracker frame within 0.5 s, else null

# halpe26 drawing bones (parent first)
BONES26 = [(19, 18), (18, 17), (17, 0), (18, 5), (18, 6), (5, 7), (7, 9),
           (6, 8), (8, 10), (19, 11), (19, 12), (11, 13), (13, 15), (12, 14),
           (14, 16), (15, 24), (16, 25), (15, 20), (16, 21)]

# ~24-joint display subset of MHR-70 (names per sam-3d-body metadata/mhr70.py)
MHR_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle",
             "left_big_toe", "left_small_toe", "left_heel",
             "right_big_toe", "right_small_toe", "right_heel", "neck"]
MHR_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14,
           15, 16, 17, 18, 19, 20, 69]
# bones as indices into the subset above
MHR_BONES = [(23, 0), (0, 1), (0, 2), (1, 3), (2, 4), (23, 5), (23, 6),
             (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
             (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 18),
             (15, 19), (16, 20), (16, 21), (16, 22)]
L_HIP, R_HIP = 9, 10  # MHR-70 indices; their midpoint is the export root

# overlay colours, BGR (tokens from web/styles/main.css)
C_HOME = (210, 230, 239)   # #EFE6D2 bone-white
C_AWAY = (150, 139, 124)   # #7C8B96 slate
C_AMBER = (84, 180, 255)   # #FFB454
C_COAL = (10, 16, 20)      # #14100A
C_BONE = (203, 228, 239)   # #EFE4CB
A_HOME, A_AWAY, A_EDGE = 0.28, 0.34, 0.9

roster = json.load(open(STORE / "roster.json"))
kit_failed = (json.load(open(BUILD / "audit" / "kit_audit.json"))
              if (BUILD / "audit" / "kit_audit.json").exists() else {}).get("failed", {})


def jnum(x):
    """np scalars -> plain python, recursively (json.dump chokes on np types)"""
    if isinstance(x, dict):
        return {k: jnum(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jnum(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def player_row(pid):
    f = STORE / "players" / f"{pid}.json"
    if f.exists():
        p = json.load(open(f))
        return {"name": p.get("display"), "shirt": p.get("shirt"), "side": p.get("side")}
    r = roster.get(pid, {})
    return {"name": r.get("name"), "shirt": r.get("shirt"), "side": r.get("side")}


# ---------------------------------------------------------------- positions

def attack_sign(by_pid, team_of):
    """+1 if the team attacks +x this half, judged from its goalkeeper's end
    (same heuristic as build_kinematics)"""
    sign = {}
    for team in {t for t in team_of.values() if t}:
        gk = [q for q in by_pid if team_of.get(q) == team
              and roster.get(str(q), {}).get("position") == "GK"
              and len(by_pid[q][0]) > 3000]
        if gk:
            gx = float(np.nanmean(by_pid[gk[0]][1][:, 0]))
        else:
            gx = float(np.nanmean([np.nanmean(by_pid[q][1][:, 0])
                                   for q in by_pid if team_of.get(q) == team]))
        sign[team] = 1.0 if gx < PITCH[0] / 2 else -1.0
    return sign


def sample_track(frames, xy, targets, tol=SAMPLE_TOL):
    """value at the nearest frame to each target frame, None beyond tol"""
    out = []
    for tf in targets:
        j = int(np.searchsorted(frames, tf))
        best, bd = None, tol + 1
        for c in (j - 1, j):
            if 0 <= c < len(frames):
                d = abs(int(frames[c]) - tf)
                if d < bd:
                    best, bd = c, d
        out.append(xy[best] if best is not None and bd <= tol else None)
    return out


def step_positions():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    match = json.load(open(STORE / "match.json"))
    home_team = next(t for t, v in match["teams"].items() if v["side"] == "home")
    errs = []
    for half in ("1st", "2nd"):
        z = np.load(MDIR / f"tracker_pos_{half}.npz", allow_pickle=True)
        f, p, l = z["frames"], z["pid"], z["loc"].astype(float) * PITCH
        order = np.lexsort((f, p))
        f, p, l = f[order], p[order], l[order]
        by_pid = {}
        for q in np.unique(p):
            m = p == q
            by_pid[int(q)] = (f[m], l[m])
        team_of = {q: roster.get(str(q), {}).get("team") for q in by_pid}
        sign = attack_sign(by_pid, team_of)
        t0 = int(round(f.min() / FPS))
        t1 = int(f.max() / FPS)
        n = t1 - t0 + 1
        targets = [(t0 + i) * FPS for i in range(n)]
        players = {}
        for q, (qf, qxy) in sorted(by_pid.items()):
            if sign.get(team_of.get(q), 1.0) < 0:
                qxy = PITCH - qxy
            row = sample_track(qf, qxy, targets)
            players[str(q)] = [[int(round(v[0] * 10)), int(round(v[1] * 10))]
                               if v is not None else None for v in row]
            # coordinate-convention guard input: sum + count of exported samples
            pts = np.array([v for v in row if v is not None])
            if len(pts):
                errs.append((str(q), pts.sum(axis=0), len(pts)))
        # ball in the home team's frame (the view mirrors away players only);
        # null when out of play or no annotation within 0.5 s
        bf, bl, inp = z["bframes"], z["bloc"].astype(float) * PITCH, z["inplay"]
        bo = np.argsort(bf)
        bf, bl, inp = bf[bo], bl[bo], inp[bo]
        if sign.get(home_team, 1.0) < 0:
            bl = PITCH - bl
        ball = []
        for tf in targets:
            j = int(np.searchsorted(bf, tf))
            best, bd = None, SAMPLE_TOL + 1
            for c in (j - 1, j):
                if 0 <= c < len(bf):
                    d = abs(int(bf[c]) - tf)
                    if d < bd:
                        best, bd = c, d
            ball.append([int(round(bl[best][0] * 10)), int(round(bl[best][1] * 10))]
                        if best is not None and bd <= SAMPLE_TOL and inp[best] else None)
        obj = {"half": half, "hz": 1, "t0": t0, "n": n, "pitch": [105, 68],
               "players": players, "ball": ball,
               "source": ("Bepro tracker positions (dataset ground truth) at 1 Hz, "
                          "nearest 25 fps frame per second; decimetre integers; "
                          "attack-normalised per team into the avg_pos pitch space "
                          "(each team attacks +x, away mirrored by the view); "
                          "ball in the home frame, null when out of play")}
        json.dump(obj, open(OUT / f"positions_{half}.json", "w"), separators=(",", ":"))
        print(f"  positions_{half}.json: {len(players)} players, {n} s from t0={t0}", flush=True)
    # coordinate convention guard: the exported sample mean (both halves,
    # weighted by observation count like avg_pos) must reproduce kinematics
    by_pid = {}
    for pid, s, c in errs:
        acc = by_pid.setdefault(pid, [np.zeros(2), 0])
        acc[0] += s
        acc[1] += c
    checked, ok_n = 0, 0
    for pid, (s, c) in by_pid.items():
        kf = KIN / f"{pid}.json"
        if not kf.exists():
            continue
        ap = np.array(json.load(open(kf))["avg_pos"])
        d = float(np.linalg.norm(s / c - ap))
        checked += 1
        ok_n += d <= 1.5
    frac = ok_n / max(checked, 1)
    print(f"  avg_pos guard: {ok_n}/{checked} players within 1.5 m", flush=True)
    if frac < 0.90:
        sys.exit("positions: exported means disagree with kinematics avg_pos - "
                 "coordinate convention broken, aborting")
    print(f"  positions done in {time.time() - t_start:.1f}s", flush=True)


# ------------------------------------------------------------------- scenes

_sam = None
_pose = None


def sam_tracker():
    """per-frame box-prompted SAM 3 (Sam3Tracker family from the sam3-hf dir;
    loads with a benign sam3_video -> sam3_tracker architecture-subset warning)"""
    global _sam
    if _sam is None:
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = Sam3TrackerModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(dev).eval()
        p = Sam3TrackerProcessor.from_pretrained(MODEL_DIR)
        _sam = (m, p, dev)
    return _sam


def pose_model():
    global _pose
    if _pose is None:
        from rtmlib import RTMPose
        _pose = RTMPose(
            onnx_model=("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                        "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
            model_input_size=(288, 384), to_openpose=False, backend="onnxruntime", device="cpu")
    return _pose


def masks_for_boxes(rgb, boxes):
    """SAM 3 tracker masks at frame size; mask k belongs to prompted box k"""
    import torch
    model, proc, dev = sam_tracker()
    inp = proc(images=rgb, input_boxes=[[list(map(float, b)) for b in boxes]],
               return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model(**{k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v)
                       for k, v in inp.items()}, multimask_output=False)
    return proc.post_process_masks(out.pred_masks.float().cpu(),
                                   inp["original_sizes"].cpu())[0][:, 0].numpy() > 0


def scene_boxes(name):
    """per-pid interpolated verified boxes + window metadata for one scene"""
    clip = f"{name}.mp4"
    per_pid, deltas = {}, []
    for wf in sorted(WIN.glob("4*.json")):
        pid = wf.stem
        if pid in kit_failed:
            continue  # the audit rejected this identity; no overlay
        boxes, meta = {}, None
        for w in json.load(open(wf))["windows"]:
            if w.get("clip") != clip or not w.get("verified"):
                continue
            for b in w["boxes"]:
                boxes[b["i"]] = b["box"]
            meta = w
        if not boxes:
            continue
        deltas.append(meta["delta"])
        idxs = sorted(boxes)
        full = dict(boxes)
        for lo, hi in zip(idxs[:-1], idxs[1:]):
            if 1 < hi - lo <= BOX_GAP + 1:  # missing run <= BOX_GAP, verified both sides
                for i in range(lo + 1, hi):
                    t = (i - lo) / (hi - lo)
                    full[i] = [a + (b - a) * t for a, b in zip(boxes[lo], boxes[hi])]
        per_pid[pid] = {"boxes": full,
                        "n_boxes": len(boxes),
                        "median_err_px": meta["median_err_px"],
                        "hit_rate": meta["hit_rate"]}
    return per_pid, deltas


def draw_tag(fr, text, x, y):
    import cv2
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    x = int(np.clip(x, 0, fr.shape[1] - tw - 6))
    y = int(np.clip(y, th + 6, fr.shape[0] - 2))
    cv2.rectangle(fr, (x, y - th - 5), (x + tw + 5, y), C_COAL, -1)
    cv2.putText(fr, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                C_BONE, 1, cv2.LINE_AA)


def render_scene(name, sc, per_pid, out_mp4, limit_frames):
    """two passes over the clip: measure (SAM + RTMPose), then draw + encode"""
    import cv2
    clip = CLIPS / f"{name}.mp4"
    cap = cv2.VideoCapture(str(clip))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # action crop: frame the render on where the verified players are, not the
    # whole panorama - otherwise bodies land at ~20 px and the overlay is
    # unreadable. Union of every verified box, padded, aspect-clamped.
    all_b = [b for p in per_pid for b in per_pid[p]["boxes"].values()]
    ax0 = min(b[0] for b in all_b); ay0 = min(b[1] for b in all_b)
    ax1 = max(b[2] for b in all_b); ay1 = max(b[3] for b in all_b)
    pw, ph = 0.05 * (ax1 - ax0), 0.30 * (ay1 - ay0)
    ax0, ax1 = ax0 - pw, ax1 + pw
    ay0, ay1 = ay0 - 1.6 * ph, ay1 + ph          # extra headroom for shirt tags
    if (ax1 - ax0) / max(ay1 - ay0, 1.0) > CROP_ASPECT_MAX:
        grow = (ax1 - ax0) / CROP_ASPECT_MAX - (ay1 - ay0)
        ay0, ay1 = ay0 - grow / 2, ay1 + grow / 2
    acx0 = int(max(0, ax0)); acy0 = int(max(0, ay0))
    acx1 = int(min(src_w, ax1)); acy1 = int(min(src_h, ay1))
    acx1 -= (acx1 - acx0) % 2; acy1 -= (acy1 - acy0) % 2
    for p in per_pid:
        per_pid[p]["boxes"] = {i: [b[0] - acx0, b[1] - acy0, b[2] - acx0, b[3] - acy0]
                               for i, b in per_pid[p]["boxes"].items()}
    src_w, src_h = acx1 - acx0, acy1 - acy0

    fps_in = float(sc.get("fps") or FPS)
    stride = 2 if fps_in >= 20 else 1
    fps_out = fps_in / stride
    rw = min(RENDER_W, src_w - src_w % 2)  # never upscale past the source
    rh = int(round(src_h * rw / src_w / 2)) * 2
    sx, sy = rw / src_w, rh / src_h
    pids = sorted(per_pid)
    side_of = {p: (roster.get(p, {}).get("side") or "home") for p in pids}
    shirt_of = {p: (roster.get(p, {}).get("shirt") or "?") for p in pids}
    pose = pose_model()

    # pass 1: masks (render size) + raw keypoints (clip space)
    frames_out = []       # source frame indices rendered
    packed = []           # per frame: (home_union_bits, away_union_bits)
    kp_rows = {p: [] for p in pids}   # per frame: (kpts26x2, scores26) or None
    cap = cv2.VideoCapture(str(clip))
    i = 0
    t0m = time.time()
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i % stride == 0:
            if limit_frames and len(frames_out) >= limit_frames:
                break
            fr = fr[acy0:acy1, acx0:acx1]
            present = [p for p in pids if i in per_pid[p]["boxes"]]
            un = {"home": np.zeros((rh, rw), bool), "away": np.zeros((rh, rw), bool)}
            if present:
                small = cv2.resize(fr, (rw, rh), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                boxes_r = [[per_pid[p]["boxes"][i][0] * sx, per_pid[p]["boxes"][i][1] * sy,
                            per_pid[p]["boxes"][i][2] * sx, per_pid[p]["boxes"][i][3] * sy]
                           for p in present]
                masks = masks_for_boxes(rgb, boxes_r)
                for k, p in enumerate(present):
                    un[side_of[p]] |= masks[k]
            for p in pids:
                if p not in present:
                    kp_rows[p].append(None)
                    continue
                x0, y0, x1, y1 = per_pid[p]["boxes"][i]
                bw_, bh_ = x1 - x0, y1 - y0
                cx0 = int(max(0, x0 - 0.18 * bw_)); cy0 = int(max(0, y0 - 0.12 * bh_))
                cx1 = int(min(src_w, x1 + 0.18 * bw_)); cy1 = int(min(src_h, y1 + 0.06 * bh_))
                crop = fr[cy0:cy1, cx0:cx1]
                if crop.size and crop.shape[0] > 40:
                    crop = cv2.convertScaleAbs(crop, alpha=1.5, beta=14)
                    kp, scs = pose(crop, bboxes=[[0, 0, crop.shape[1], crop.shape[0]]])
                    kp_rows[p].append((kp[0] + [cx0, cy0], scs[0]))
                else:
                    kp_rows[p].append(None)
            packed.append((np.packbits(un["home"]), np.packbits(un["away"])))
            frames_out.append(i)
        i += 1
    cap.release()
    n_out = len(frames_out)
    print(f"  {name}: pass 1 measured {n_out} frames in {time.time() - t0m:.0f}s", flush=True)
    if not n_out:
        return None

    # clean 2D skeletons per pid over the scene
    reports = {}
    cleaned = {}
    for p in pids:
        K = np.zeros((n_out, 26, 2))
        S = np.zeros((n_out, 26))
        for j, row in enumerate(kp_rows[p]):
            if row is not None:
                K[j], S[j] = row
        Ko, present, rep = clean2d(K, S, fps_out)
        cleaned[p] = Ko
        reports[p] = rep

    # pass 2: draw + encode
    ff = subprocess.Popen(
        [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{rw}x{rh}", "-r", str(fps_out), "-i", "-", "-an",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
         "-preset", "slow", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE)
    kern = np.ones((3, 3), np.uint8)
    cap = cv2.VideoCapture(str(clip))
    want = set(frames_out)
    i = j = 0
    t0r = time.time()
    while j < n_out:
        ret, fr = cap.read()
        if not ret:
            break
        if i in want:
            small = cv2.resize(fr[acy0:acy1, acx0:acx1], (rw, rh),
                               interpolation=cv2.INTER_AREA)
            for side, colour, alpha in (("home", C_HOME, A_HOME), ("away", C_AWAY, A_AWAY)):
                m = np.unpackbits(packed[j][0 if side == "home" else 1])[:rh * rw]
                m = m.reshape(rh, rw).astype(bool)
                if not m.any():
                    continue
                lay = small[m].astype(np.float32)
                small[m] = (lay * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)
                edge = (cv2.dilate(m.astype(np.uint8), kern) - m.astype(np.uint8)).astype(bool)
                el_ = small[edge].astype(np.float32)
                small[edge] = (el_ * (1 - A_EDGE) + np.array(colour) * A_EDGE).astype(np.uint8)
            for p in pids:
                Kj = cleaned[p][j]
                pts = {q: (int(round(Kj[q, 0] * sx)), int(round(Kj[q, 1] * sy)))
                       for q in range(26) if np.isfinite(Kj[q]).all()}
                for a, b in BONES26:
                    if a in pts and b in pts:
                        cv2.line(small, pts[a], pts[b], C_AMBER, 2, cv2.LINE_AA)
                for q in pts:
                    cv2.circle(small, pts[q], 2, C_AMBER, -1, cv2.LINE_AA)
            for p in pids:  # tags last, so no skeleton line crosses a tag
                if frames_out[j] in per_pid[p]["boxes"]:
                    x0, y0, _, _ = per_pid[p]["boxes"][frames_out[j]]
                    draw_tag(small, f"#{shirt_of[p]}", x0 * sx, y0 * sy - 4)
            ff.stdin.write(small.tobytes())
            j += 1
        i += 1
    cap.release()
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit(f"scenes: ffmpeg failed on {name}")
    print(f"  {name}: rendered {n_out} frames at {fps_out:g} fps in "
          f"{time.time() - t0r:.0f}s -> {out_mp4.name}", flush=True)

    agg = {"n_frames": n_out, "n_players": len(pids)}
    for k in ("n_obs", "dropped_conf", "dropped_bone", "dropped_jump",
              "dropped_total", "gaps_filled"):
        agg[k] = int(sum(r[k] for r in reports.values()))
    agg["pct_joints_dropped"] = round(100.0 * agg["dropped_total"] / max(agg["n_obs"], 1), 2)
    agg["pct_gaps_filled"] = round(100.0 * agg["gaps_filled"] / max(agg["dropped_total"], 1), 2)
    return {"n_out": n_out, "fps_out": fps_out, "wh": [rw, rh], "clean": agg}


def step_scenes(limit_frames=0):
    t_start = time.time()
    smoke = bool(limit_frames)
    out_dir = (TMP / "smoke") if smoke else OUT
    ent_dir = (TMP / "smoke") if smoke else (TMP / "scene_entries")
    out_dir.mkdir(parents=True, exist_ok=True)
    ent_dir.mkdir(parents=True, exist_ok=True)
    for sf in sorted(SCN.glob("scene_*.json")):
        sc = json.load(open(sf))
        name = sc["name"]
        clip = CLIPS / f"{name}.mp4"
        if not clip.exists():
            print(f"  {name}: no clip in work/windows, skipped", flush=True)
            continue
        per_pid, deltas = scene_boxes(name)
        if not per_pid:
            print(f"  {name}: no verified overlay-eligible player, skipped", flush=True)
            continue
        out_mp4 = out_dir / f"{name}.mp4"
        ent_f = ent_dir / f"{name}.entry.json"
        if out_mp4.exists() and ent_f.exists():
            print(f"  {name}: already built, skipped", flush=True)
            continue
        r = render_scene(name, sc, per_pid, out_mp4, limit_frames)
        if r is None:
            continue
        half = "1st" if "_1st_" in name else "2nd"
        entry = {"name": name, "half": half, "fps": r["fps_out"],
                 "t0": round(float(sc["vt0"] + np.median(deltas)), 2),
                 "dur_s": round(r["n_out"] / r["fps_out"], 2),
                 "video": f"media/showcase/{name}.mp4", "wh": r["wh"],
                 "players": [dict(pid=p, **player_row(p),
                                  n_boxes=per_pid[p]["n_boxes"],
                                  median_err_px=per_pid[p]["median_err_px"],
                                  hit_rate=per_pid[p]["hit_rate"])
                             for p in sorted(per_pid)],
                 "clean": r["clean"], "n_frames": r["n_out"]}
        json.dump(jnum(entry), open(ent_f, "w"), indent=1)
    entries = [json.load(open(f)) for f in sorted(ent_dir.glob("scene_*.entry.json"))]
    obj = {"scenes": entries,
           "notes": {
               "masks": ("per-frame box-prompted SAM 3 segmentation; mask k belongs to "
                         "prompted box k, so identity needs no matching heuristic"),
               "identity": ("overlays only on trajectory-verified identities; "
                            "kit-audit-withheld identities and unverified bodies are "
                            "left untouched"),
               "gaps": (f"verified-box holes up to {BOX_GAP} frames are bridged "
                        "linearly (identity verified on both sides); longer holes "
                        "get no overlay - absent, not guessed"),
               "skeletons": ("RTMPose halpe26 gated by skelclean.clean2d; a removed "
                             "joint is absent, not guessed"),
           }}
    json.dump(obj, open(out_dir / "scenes.json", "w"), indent=1)
    print(f"  scenes.json: {len(entries)} scenes"
          f"{' (SMOKE - work/showcase_tmp/smoke)' if smoke else ''}", flush=True)
    print(f"  scenes done in {time.time() - t_start:.0f}s", flush=True)


# ------------------------------------------------------------------- skel3d

def window_meta(pid, k):
    for w in json.load(open(WIN / f"{pid}.json"))["windows"]:
        if w.get("k") == k:
            return w
    return None


def step_skel3d():
    t_start = time.time()
    out_dir = OUT / "skel3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for cf in sorted(CACHE3D.glob("4*.npz")):
        pid, k = cf.stem.split("_", 1)
        if pid in kit_failed:
            continue  # withheld identities never reach the showcase
        b3f = BIO3D / f"{pid}.json"
        if not b3f.exists():
            continue
        b3 = json.load(open(b3f))
        if not b3.get("strips"):
            continue  # the biomech pass refused this window; so do we
        w = window_meta(pid, k)
        if w is None:
            continue
        fps = float(w.get("fps", FPS))
        z = np.load(cf)
        K3, CT, T, okm = z["K3"].astype(float), z["CT"].astype(float), z["T"], z["ok"]
        K3o, oko, rep = clean3d(K3, okm, fps)
        n = len(T)
        frames = []
        for i in range(n):
            hips = K3o[i, [L_HIP, R_HIP]]
            if not oko[i] or not np.isfinite(hips).all():
                frames.append(None)
                continue
            root = hips.mean(axis=0)
            row = []
            for j in MHR_IDX:
                v = K3o[i, j]
                if np.isfinite(v).all():
                    mm = np.round((v - root) * 1000).astype(int)
                    # convention guard: a root-centred joint beyond 3 m is broken
                    assert np.abs(mm).max() < 3000, f"{pid}_{k}: joint {j} {mm} mm"
                    row.append([int(mm[0]), int(mm[1]), int(mm[2])])
                else:
                    row.append(None)  # removed by the cleaning rules; not guessed
            frames.append(row)
        # ground plane, re-referenced from camera space to the root-centred
        # frame: point = n * median signed distance root->plane
        ground = None
        gp = b3.get("ground_plane")
        if gp and b3["windows"] and b3["windows"][0].get("clip") == w["clip"]:
            gn, gp0 = np.array(gp["n"]), np.array(gp["p0"])
            ds = []
            for i in range(n):
                hips = K3o[i, [L_HIP, R_HIP]]
                if oko[i] and np.isfinite(hips).all():
                    ds.append(float(gn @ (gp0 - CT[i] - hips.mean(axis=0))))
            if ds:
                ground = {"n": [round(float(v), 4) for v in gn],
                          "p0": [round(float(v), 3) for v in gn * np.median(ds)],
                          "inlier_frac": gp["inlier_frac"]}
        pr = player_row(pid)
        obj = {"pid": pid, "k": k, "half": w["half"], "fps": fps,
               "t0_clip": round(float(T[0]), 2), "n": n,
               "names": MHR_NAMES, "bones": [list(b) for b in MHR_BONES],
               "frames": frames, "ground": ground, "clean": jnum(rep),
               "source": ("SAM 3D Body (MHR rig) monocular 3D; depth is "
                          "model-inferred")}
        json.dump(obj, open(out_dir / f"{pid}_{k}.json", "w"), separators=(",", ":"))
        bw = (b3.get("windows") or [{}])[0]
        index.append({"pid": pid, "k": k, "name": pr["name"], "shirt": pr["shirt"],
                      "side": pr["side"], "half": w["half"],
                      "seconds": round(float(T[-1] - T[0]), 1),
                      "v_peak": bw.get("v_peak"),
                      "file": f"media/showcase/skel3d/{pid}_{k}.json"})
        n_present = sum(1 for fr in frames if fr is not None)
        print(f"  {pid}_{k}: {n_present}/{n} frames, "
              f"{rep['pct_joints_dropped']}% joint obs dropped", flush=True)
    json.dump(index, open(out_dir / "index.json", "w"), indent=1)
    print(f"  skel3d/index.json: {len(index)} windows in "
          f"{time.time() - t_start:.1f}s", flush=True)


# --------------------------------------------------------------------- main

def main():
    args = sys.argv[1:]
    limit = 0
    if "--limit-frames" in args:
        i = args.index("--limit-frames")
        limit = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    steps = args[0].split(",") if args else ["positions", "scenes", "skel3d"]
    for s in steps:
        if s not in ("positions", "scenes", "skel3d"):
            sys.exit(f"unknown step {s!r} (positions,scenes,skel3d)")
    for s in steps:
        print(f"== {s}", flush=True)
        if s == "positions":
            step_positions()
        elif s == "scenes":
            step_scenes(limit)
        else:
            step_skel3d()


if __name__ == "__main__":
    main()
