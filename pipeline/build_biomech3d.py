"""SAM 3D Body biomechanics on trajectory-verified windows.

Upgrades build_biomech.py: instead of 2D keypoints projected on the image
plane, SAM 3D Body (Meta, 2025) regresses a full metric 3D skeleton (MHR rig)
per frame, so joint angles are measured in 3D and stop depending on the
camera's viewing angle. The ground plane is fitted (RANSAC) to the cloud of
heel/toe points across the window; when the fit is credible, trunk lean is
referenced to the actual pitch normal instead of the uncalibrated camera
vertical. Angular velocities remain floor estimates at 25 fps. Monocular depth
is model-inferred - metrics carry that caveat rather than pretending it away.

Writes store/build/biomech3d/<pid>.json (2D results are kept for comparison).
Usage: build_biomech3d.py [pids-csv]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/Users/hive/Claude Code/PerformanceLabVideo/sam-3d-body-src")
from lab import schema  # noqa: E402

WIN = ROOT / "store" / "build" / "windows"
KIN = ROOT / "store" / "build" / "kinematics"
BIO2D = ROOT / "store" / "build" / "biomech"
CLIPS = ROOT / "work" / "windows"
OUT = ROOT / "store" / "build" / "biomech3d"
CACHE = ROOT / "work" / "biomech3d"
MDL = "/Users/hive/Claude Code/PerformanceLabVideo/models/sam-3d-body"
FPS = 25.0

# MHR-70 indices
J = {"l_sho": 5, "r_sho": 6, "l_hip": 9, "r_hip": 10, "l_knee": 11, "r_knee": 12,
     "l_ank": 13, "r_ank": 14, "l_toe": 15, "l_heel": 17, "r_toe": 18, "r_heel": 20,
     "neck": 69}

_est = None

def estimator():
    global _est
    if _est is None:
        from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
        import sam_3d_body.sam_3d_body_estimator as est_mod
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model, cfg = load_sam_3d_body(f"{MDL}/model.ckpt", device=dev,
                                      mhr_path=f"{MDL}/assets/mhr_model.pt")
        orig = est_mod.recursive_to
        est_mod.recursive_to = lambda x, d: orig(x, dev if d == "cuda" else d)
        _est = SAM3DBodyEstimator(model, cfg)
    return _est


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def smooth(x, w=9):
    x = np.array([np.nan if v is None else v for v in x], float)
    ok = ~np.isnan(x)
    if ok.sum() < w + 2:
        return x
    xi = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
    return savgol_filter(xi, w, 2)


def omega(x, fps, w=9):
    return np.gradient(smooth(x, w), 1.0 / fps)


def fit_ground(foot_pts):
    """RANSAC plane through heel/toe camera-space points; None if not credible"""
    P = np.array(foot_pts)
    if len(P) < 60:
        return None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(300):
        idx = rng.choice(len(P), 3, replace=False)
        p0, p1, p2 = P[idx]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = np.abs((P - p0) @ n)
        inl = (d < 0.06).sum()
        if best is None or inl > best[0]:
            best = (inl, n, p0)
    if best is None or best[0] < 0.35 * len(P):
        return None
    inl, n, p0 = best
    # orient the normal against camera +y (image down); ground normal points up
    if n[1] > 0:
        n = -n
    # sanity: within 35 degrees of camera vertical
    tilt = np.degrees(np.arccos(np.clip(-n[1], -1, 1)))
    if tilt > 35:
        return None
    return {"n": n, "p0": p0, "inlier_frac": round(float(inl) / len(P), 2),
            "tilt_vs_camera_deg": round(float(tilt), 1)}


def flagged_clips(pid):
    """windows the shirt-number check found identity-suspect"""
    f = ROOT / "store" / "build" / "numbers" / f"{pid}.json"
    if not f.exists():
        return set()
    return {x["clip"] for x in json.load(open(f)).get("window_flags", [])}


def best_window(wins, banned=()):
    """prefer 25 fps (full angular-velocity ceiling); accept 12.5 fps for
    angles/ROM/cadence with the velocity metrics withheld"""
    ver = [w for w in wins if w.get("verified") and w.get("clip") not in banned
           and len(w.get("boxes", [])) >= (40 if w.get("fps", 25) >= 20 else 25)]
    if not ver:
        return None
    return max(ver, key=lambda w: (w.get("fps", 25) >= 20,
                                   (w["run"].get("v_peak") or 0), len(w["boxes"])))


def run_window(pid, w, fps=FPS):
    """SAM3D over every frame of the window; returns dict with K3 (camera-space
    root-relative keypoints), CT (cam translations), T (times), valid mask"""
    cache = CACHE / f"{pid}_{w['k'] if isinstance(w.get('k'), str) else w.get('kind','w')}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {"K3": z["K3"], "CT": z["CT"], "T": z["T"], "ok": z["ok"]}
    clip = CLIPS / w["clip"]
    rx, ry = w["rect"][0], w["rect"][1]
    boxes = {b["i"]: b["box"] for b in w["boxes"]}
    idxs = sorted(boxes)
    full = {}
    for i in range(idxs[0], idxs[-1] + 1):
        if i in boxes:
            full[i] = boxes[i]
        else:
            lo = max(j for j in idxs if j < i)
            hi = min(j for j in idxs if j > i)
            t = (i - lo) / (hi - lo)
            full[i] = [a + (b - a) * t for a, b in zip(boxes[lo], boxes[hi])]
    # long scene windows: keep only the best ~10 s slice (largest boxes =
    # nearest camera = best skeletons); a run analysis never needs the full
    # 25 s chunk and reconstruction is ~1 s a frame
    max_f = int(10 * fps) + 1
    if len(full) > max_f:
        keys = sorted(full)
        heights = np.array([full[i][3] - full[i][1] for i in keys])
        best_s, best_h = 0, -1
        for s in range(0, len(keys) - max_f, max(1, int(fps // 2))):
            h = float(heights[s:s + max_f].mean())
            if h > best_h:
                best_s, best_h = s, h
        keep = set(keys[best_s:best_s + max_f])
        full = {i: b for i, b in full.items() if i in keep}
    est = estimator()
    cap = cv2.VideoCapture(str(clip))
    K3, CT, T, okm = [], [], [], []
    i = 0
    t_start = time.time()
    n_done = 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i in full:
            x0, y0, x1, y1 = full[i]
            bw_, bh = x1 - x0, y1 - y0
            cx0 = int(max(0, x0 - rx - 0.9 * bw_)); cy0 = int(max(0, y0 - ry - 0.45 * bh))
            cx1 = int(min(fr.shape[1], x1 - rx + 0.9 * bw_)); cy1 = int(min(fr.shape[0], y1 - ry + 0.35 * bh))
            crop = fr[cy0:cy1, cx0:cx1]
            got = False
            if crop.size and crop.shape[0] > 70:
                crop = cv2.convertScaleAbs(crop, alpha=1.5, beta=14)
                bic = np.array([x0 - rx - cx0, y0 - ry - cy0,
                                x1 - rx - cx0, y1 - ry - cy0], dtype=np.float32)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                try:
                    out = est.process_one_image(rgb, bboxes=bic.reshape(1, 4),
                                                inference_type="body")
                except Exception as e:
                    out = []
                    print(f"  frame {i}: {type(e).__name__} {e}", flush=True)
                if out:
                    o = out[0]
                    K3.append(o["pred_keypoints_3d"][:70].astype(np.float32))
                    CT.append(o["pred_cam_t"].astype(np.float32))
                    T.append(i / fps)
                    okm.append(True)
                    got = True
                    n_done += 1
            if not got:
                K3.append(np.zeros((70, 3), np.float32))
                CT.append(np.zeros(3, np.float32))
                T.append(i / fps)
                okm.append(False)
        i += 1
    cap.release()
    dt = time.time() - t_start
    print(f"  {pid}: {n_done} frames reconstructed in {dt:.0f}s "
          f"({dt / max(n_done, 1):.2f}s/frame)", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {"K3": np.array(K3), "CT": np.array(CT), "T": np.array(T), "ok": np.array(okm)}
    np.savez_compressed(cache, **out)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for wf in sorted(WIN.glob("4*.json")):
        pid = wf.stem
        if only and pid not in only:
            continue
        outf = OUT / f"{pid}.json"
        if outf.exists():
            continue
        w = best_window(json.load(open(wf))["windows"], banned=flagged_clips(pid))
        if w is None or not (CLIPS / w["clip"]).exists():
            continue
        fps = float(w.get("fps", 25))
        r = run_window(pid, w, fps)
        K3, CT, T, okm = r["K3"], r["CT"], r["T"], r["ok"]
        n_ok = int(okm.sum())

        M = {}
        why_fps = "25 fps cannot resolve ground contact"
        why_cod = "needs a change-of-direction plant inside a verified window; the biomech window is a linear run"
        M["contact_ratio"] = schema.value("contact_ratio", None, note=why_fps)
        M["knee_valgus_cod"] = schema.value("knee_valgus_cod", None, note=why_cod)

        if n_ok < 40:
            why = f"only {n_ok} usable 3D reconstructions in the best window; 40 needed"
            for k in ("stride_freq", "stride_len", "trunk_lean_accel", "trunk_lean_max",
                      "knee_flex_swing", "knee_ext_vel", "hip_ext_vel", "hip_rom",
                      "gait_asymmetry", "plant_shin_angle"):
                M[k] = schema.value(k, None, note=why)
            json.dump({"pid": pid, "windows": [], "metrics": M, "strips": None,
                       "note": "sam-3d-body attempted and refused: " + why},
                      open(outf, "w"), indent=1)
            print(f"{pid}: refused ({n_ok} usable)", flush=True)
            continue

        def series(ia, ib, ic):
            return [angle(K3[i][ia], K3[i][ib], K3[i][ic]) if okm[i] else None
                    for i in range(len(T))]

        kneeL = series(J["l_hip"], J["l_knee"], J["l_ank"])
        kneeR = series(J["r_hip"], J["r_knee"], J["r_ank"])
        hipL = series(J["l_sho"], J["l_hip"], J["l_knee"])
        hipR = series(J["r_sho"], J["r_hip"], J["r_knee"])

        # ground plane from heel/toe cloud in camera space
        foot_pts = []
        for i in range(len(T)):
            if okm[i]:
                for j in (J["l_heel"], J["r_heel"], J["l_toe"], J["r_toe"]):
                    foot_pts.append(K3[i][j] + CT[i])
        ground = fit_ground(foot_pts)

        trunk = []
        up = ground["n"] if ground else np.array([0.0, -1.0, 0.0])
        for i in range(len(T)):
            if not okm[i]:
                trunk.append(None)
                continue
            hip = (K3[i][J["l_hip"]] + K3[i][J["r_hip"]]) / 2
            sho = (K3[i][J["l_sho"]] + K3[i][J["r_sho"]]) / 2
            v = sho - hip
            cos = np.dot(v, up) / (np.linalg.norm(v) + 1e-9)
            trunk.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))

        sKL, sKR = smooth(kneeL), smooth(kneeR)
        sHL, sHR = smooth(hipL), smooth(hipR)
        sTr = smooth(trunk)
        oKL, oKR = omega(kneeL, fps), omega(kneeR, fps)
        oHL, oHR = omega(hipL, fps), omega(hipR, fps)

        note3d = "3D joint angle from SAM 3D Body monocular reconstruction; depth is model-inferred"
        flexL = 180 - np.nanmin(sKL)
        flexR = 180 - np.nanmin(sKR)
        M["knee_flex_swing"] = schema.value("knee_flex_swing", float(max(flexL, flexR)),
                                            note="flexion: 180 minus the 3D interior hip-knee-ankle angle. " + note3d)
        if fps >= 20:
            note_floor = "25 fps sampling suppresses the true peak; read as a floor estimate. " + note3d
            M["knee_ext_vel"] = schema.value("knee_ext_vel",
                                             float(np.nanpercentile(np.maximum(oKL, oKR), 98)), note=note_floor)
            M["hip_ext_vel"] = schema.value("hip_ext_vel",
                                            float(np.nanpercentile(np.maximum(np.abs(oHL), np.abs(oHR)), 98)), note=note_floor)
        else:
            why125 = "this player's only verified window is a 12.5 fps proxy; an angular-velocity floor at half the sampling rate would mislead"
            M["knee_ext_vel"] = schema.value("knee_ext_vel", None, note=why125)
            M["hip_ext_vel"] = schema.value("hip_ext_vel", None, note=why125)
        romL = float(np.nanmax(sHL) - np.nanmin(sHL))
        romR = float(np.nanmax(sHR) - np.nanmin(sHR))
        M["hip_rom"] = schema.value("hip_rom", max(romL, romR), note=note3d)
        if ground:
            M["trunk_lean_max"] = schema.value(
                "trunk_lean_max", float(np.nanpercentile(sTr, 85)),
                note=f"85th percentile of 3D trunk angle vs the RANSAC-fitted ground normal "
                     f"(inliers {ground['inlier_frac']}, tilt vs camera {ground['tilt_vs_camera_deg']} deg)")
        else:
            M["trunk_lean_max"] = schema.value(
                "trunk_lean_max", float(np.nanpercentile(sTr, 85)),
                note="85th percentile of 3D trunk angle vs the camera vertical; "
                     "ground-plane fit was not credible in this window")
        M["trunk_lean_accel"] = schema.value("trunk_lean_accel", None,
                                             note="the verified window rides the run, not its first strides")
        # shin angle at foot-plant: shin vs ground plane at local ankle-height minima
        if ground:
            plant_angles = []
            for side in ("l", "r"):
                ankle_h = np.array([np.dot(K3[i][J[f"{side}_ank"]] + CT[i] - ground["p0"], ground["n"])
                                    if okm[i] else np.nan for i in range(len(T))])
                ah = smooth(ankle_h, 5)
                for i in range(2, len(T) - 2):
                    if not okm[i] or np.isnan(ah[i]):
                        continue
                    if ah[i] <= ah[i - 2] and ah[i] <= ah[i + 2] and ah[i] < np.nanpercentile(ah, 30):
                        shin = K3[i][J[f"{side}_knee"]] - K3[i][J[f"{side}_ank"]]
                        cos = np.dot(shin, ground["n"]) / (np.linalg.norm(shin) + 1e-9)
                        plant_angles.append(90.0 - float(np.degrees(np.arcsin(np.clip(cos, -1, 1)))))
            if len(plant_angles) >= 4:
                M["plant_shin_angle"] = schema.value(
                    "plant_shin_angle", float(np.percentile(plant_angles, 85)),
                    note="85th pct shin-vs-ground angle at detected foot plants during the run "
                         "(linear-run plants, not COD plants). " + note3d)
            else:
                M["plant_shin_angle"] = schema.value("plant_shin_angle", None,
                                                     note="too few detectable foot plants in the window")
        else:
            M["plant_shin_angle"] = schema.value("plant_shin_angle", None,
                                                 note="no credible ground-plane fit in this window")

        # stride frequency from 3D ankle separation (full vector, not one axis)
        sep = [float(np.linalg.norm(K3[i][J["l_ank"]] - K3[i][J["r_ank"]])) if okm[i] else None
               for i in range(len(T))]
        sepS = smooth(sep, 5)
        sepS = sepS - np.nanmean(sepS)
        W4 = int(4 * fps)
        f_step = 0.0
        for s0 in range(0, max(len(sepS) - W4, 1), W4 // 2):
            seg = np.nan_to_num(sepS[s0:s0 + W4])
            if len(seg) < W4 // 2:
                continue
            f = np.fft.rfftfreq(len(seg), 1 / fps)
            P = np.abs(np.fft.rfft(seg)) ** 2
            band = (f >= 1.0) & (f <= 2.8)
            if band.sum():
                f_step = max(f_step, float(f[band][np.argmax(P[band])]) * 2)
        if f_step > 0:
            M["stride_freq"] = schema.value("stride_freq", f_step,
                                            note="peak 4 s cadence from the 3D ankle-separation signal, both feet counted")
            kin = json.load(open(KIN / f"{pid}.json"))
            vp = kin["metrics"]["v_max"]["v"]
            if vp:
                M["stride_len"] = schema.value("stride_len", vp / f_step,
                                               note="v_max over stride frequency, per the catalogue formula")
            else:
                M["stride_len"] = schema.value("stride_len", None, note="no measured v_max for this player")
        else:
            M["stride_freq"] = schema.value("stride_freq", None, note="window too short for a frequency estimate")
            M["stride_len"] = schema.value("stride_len", None, note="follows stride_freq")

        asym = []
        for l_, r_ in ((romL, romR), (180 - np.nanmin(sKL), 180 - np.nanmin(sKR))):
            if max(l_, r_) > 1e-6:
                asym.append(abs(l_ - r_) / max(l_, r_) * 100)
        M["gait_asymmetry"] = schema.value("gait_asymmetry", float(np.mean(asym)) if asym else None,
                                           note="mean |L-R|/max over 3D hip ROM and knee flexion; "
                                                "3D reconstruction removes the projection bias a single "
                                                "camera axis added, though depth is still model-inferred")

        # 2D comparison, when the RTMPose pass measured the same player
        compare = None
        f2d = BIO2D / f"{pid}.json"
        if f2d.exists():
            m2 = json.load(open(f2d)).get("metrics", {})
            compare = {}
            for k in ("knee_flex_swing", "hip_rom", "stride_freq", "trunk_lean_max"):
                v2 = (m2.get(k) or {}).get("v")
                v3 = (M.get(k) or {}).get("v")
                if v2 is not None and v3 is not None:
                    compare[k] = {"rtmpose_2d": round(v2, 1), "sam3d": round(v3, 1)}

        ds = 2
        strips = {
            "t": [round(float(x), 2) for x in T[::ds]],
            "kneeL": [round(float(x), 1) for x in sKL[::ds]],
            "kneeR": [round(float(x), 1) for x in sKR[::ds]],
            "hipL": [round(float(x), 1) for x in sHL[::ds]],
            "hipR": [round(float(x), 1) for x in sHR[::ds]],
            "trunk": [round(float(x), 1) for x in sTr[::ds]],
            "omega_kneeL": [round(float(x), 0) for x in oKL[::ds]],
            "omega_kneeR": [round(float(x), 0) for x in oKR[::ds]],
        }
        obj = {"pid": pid,
               "windows": [{"half": w["half"], "t0": w["run"]["t0"], "t1": w["run"]["t1"],
                            "n_poses": n_ok, "clip": w["clip"], "v_peak": w["run"].get("v_peak")}],
               "metrics": M, "strips": strips,
               "ground_plane": ({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                 for k, v in ground.items()} if ground else None),
               "compare_2d": compare,
               "source": "SAM 3D Body (MHR rig) monocular 3D over a trajectory-verified window"}
        json.dump(obj, open(outf, "w"), indent=1)
        pub = sum(1 for m in M.values() if m.get("v") is not None)
        print(f"{pid}: {n_ok} reconstructions, {pub} biomech metrics"
              f"{' + ground plane' if ground else ''}", flush=True)


if __name__ == "__main__":
    main()
