"""RTMPose-x biomechanics on trajectory-verified windows.

Runs the halpe26 pose model over each player's best verified window, converts
keypoints to joint angles and angular velocities, and publishes only what
25 fps single-camera footage can honestly support: knee/hip kinematics, trunk
posture, stride frequency (with the tracker supplying speed), and left-right
asymmetry. Ground-contact ratio and frontal-plane angles stay null with their
reasons. Flexion is reported as flexion: 180 minus the interior angle, so a
straight leg is 0 and the old always-rejected-at-180 failure cannot recur.

Writes store/build/biomech/<pid>.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lab import schema  # noqa: E402

WIN = ROOT / "store" / "build" / "windows"
KIN = ROOT / "store" / "build" / "kinematics"
CLIPS = ROOT / "work" / "windows"
OUT = ROOT / "store" / "build" / "biomech"
FPS = 25.0

# halpe26 indices
KP = {"nose": 0, "l_sho": 5, "r_sho": 6, "l_hip": 11, "r_hip": 12,
      "l_knee": 13, "r_knee": 14, "l_ank": 15, "r_ank": 16}

_pose = None

def pose_model():
    global _pose
    if _pose is None:
        from rtmlib import RTMPose
        _pose = RTMPose(
            onnx_model=("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                        "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"),
            model_input_size=(288, 384), to_openpose=False, backend="onnxruntime", device="cpu")
    return _pose


def angle(a, b, c):
    """interior angle at b, degrees"""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def series_angle(K, S, ia, ib, ic, min_sc=0.35):
    out = []
    for k, s in zip(K, S):
        if k is None or min(s[ia], s[ib], s[ic]) < min_sc:
            out.append(None)
        else:
            out.append(angle(k[ia], k[ib], k[ic]))
    return out


def trunk_angle(K, S, min_sc=0.35):
    out = []
    for k, s in zip(K, S):
        if k is None or min(s[KP["l_sho"]], s[KP["r_sho"]], s[KP["l_hip"]], s[KP["r_hip"]]) < min_sc:
            out.append(None)
            continue
        sho = (k[KP["l_sho"]] + k[KP["r_sho"]]) / 2
        hip = (k[KP["l_hip"]] + k[KP["r_hip"]]) / 2
        v = sho - hip
        out.append(float(np.degrees(np.arctan2(abs(v[0]), -v[1] + 1e-9))))
    return out


def smooth(x, w=9):
    x = np.array([np.nan if v is None else v for v in x], float)
    ok = ~np.isnan(x)
    if ok.sum() < w + 2:
        return x
    xi = np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])
    return savgol_filter(xi, w, 2)


def omega(x, w=9):
    s = smooth(x, w)
    return np.gradient(s, 1.0 / FPS)


def best_window(wins):
    # 12.5 fps sources are portrait-grade only: half the temporal resolution
    # would halve every angular velocity's ceiling
    ver = [w for w in wins if w.get("verified") and len(w.get("boxes", [])) >= 40
           and w.get("fps", 25) == 25]
    if not ver:
        return None
    return max(ver, key=lambda w: (w["run"].get("v_peak", 0), len(w["boxes"])))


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
        w = best_window(json.load(open(wf))["windows"])
        if w is None:
            continue
        clip = CLIPS / w["clip"]
        if not clip.exists():
            continue
        rx, ry = w["rect"][0], w["rect"][1]
        boxes = {b["i"]: b["box"] for b in w["boxes"]}
        idxs = sorted(boxes)
        # interpolate boxes to every frame between first and last detection
        full = {}
        for i in range(idxs[0], idxs[-1] + 1):
            if i in boxes:
                full[i] = boxes[i]
            else:
                lo = max(j for j in idxs if j < i)
                hi = min(j for j in idxs if j > i)
                t = (i - lo) / (hi - lo)
                full[i] = [a + (b - a) * t for a, b in zip(boxes[lo], boxes[hi])]
        model = pose_model()
        cap = cv2.VideoCapture(str(clip))
        K, S, T = [], [], []
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in full:
                x0, y0, x1, y1 = full[i]
                bw, bh = x1 - x0, y1 - y0
                cx0 = int(max(0, x0 - rx - 0.18 * bw)); cy0 = int(max(0, y0 - ry - 0.12 * bh))
                cx1 = int(min(fr.shape[1], x1 - rx + 0.18 * bw)); cy1 = int(min(fr.shape[0], y1 - ry + 0.06 * bh))
                crop = fr[cy0:cy1, cx0:cx1]
                if crop.size and crop.shape[0] > 60:
                    crop = cv2.convertScaleAbs(crop, alpha=1.5, beta=14)
                    kpts, scores = model(crop, bboxes=[[0, 0, crop.shape[1], crop.shape[0]]])
                    K.append(kpts[0]); S.append(scores[0]); T.append(i / FPS)
                else:
                    K.append(None); S.append(np.zeros(26)); T.append(i / FPS)
            i += 1
        cap.release()
        n_ok = sum(1 for k, s in zip(K, S) if k is not None and np.mean(s) > 0.4)
        mean_sc = float(np.mean([np.mean(s) for k, s in zip(K, S) if k is not None])) if K else 0

        M = {}
        why_fps = "25 fps cannot resolve ground contact"
        why_cam = "frontal-plane angles need a second camera axis"
        M["contact_ratio"] = schema.value("contact_ratio", None, note=why_fps)
        M["knee_valgus_cod"] = schema.value("knee_valgus_cod", None, note=why_cam)
        M["plant_shin_angle"] = schema.value("plant_shin_angle", None, note=why_cam)

        if n_ok < 40:
            why = f"only {n_ok} usable skeletons in the best window; 40 needed"
            for k in ("stride_freq", "stride_len", "trunk_lean_accel", "trunk_lean_max",
                      "knee_flex_swing", "knee_ext_vel", "hip_ext_vel", "hip_rom", "gait_asymmetry"):
                M[k] = schema.value(k, None, note=why)
            obj = {"pid": pid, "windows": [], "metrics": M, "strips": None,
                   "note": "pose attempted and refused: " + why}
            json.dump(obj, open(outf, "w"), indent=1)
            print(f"{pid}: pose refused ({n_ok} usable)", flush=True)
            continue

        kneeL = series_angle(K, S, KP["l_hip"], KP["l_knee"], KP["l_ank"])
        kneeR = series_angle(K, S, KP["r_hip"], KP["r_knee"], KP["r_ank"])
        hipL = series_angle(K, S, KP["l_sho"], KP["l_hip"], KP["l_knee"])
        hipR = series_angle(K, S, KP["r_sho"], KP["r_hip"], KP["r_knee"])
        trunk = trunk_angle(K, S)

        sKL, sKR = smooth(kneeL), smooth(kneeR)
        sHL, sHR = smooth(hipL), smooth(hipR)
        sTr = smooth(trunk)
        oKL, oKR = omega(kneeL), omega(kneeR)
        oHL, oHR = omega(hipL), omega(hipR)

        # flexion = 180 - interior angle; a straight leg reads 0
        flexL = 180 - np.nanmin(sKL)
        flexR = 180 - np.nanmin(sKR)
        M["knee_flex_swing"] = schema.value("knee_flex_swing", float(max(flexL, flexR)),
                                            note="reported as flexion: 180 minus the interior hip-knee-ankle angle")
        note_floor = "25 fps sampling suppresses the true peak; read as a floor estimate"
        M["knee_ext_vel"] = schema.value("knee_ext_vel", float(np.nanpercentile(np.maximum(oKL, oKR), 98)), note=note_floor)
        M["hip_ext_vel"] = schema.value("hip_ext_vel", float(np.nanpercentile(np.maximum(np.abs(oHL), np.abs(oHR)), 98)), note=note_floor)
        romL = float(np.nanmax(sHL) - np.nanmin(sHL))
        romR = float(np.nanmax(sHR) - np.nanmin(sHR))
        M["hip_rom"] = schema.value("hip_rom", max(romL, romR))
        M["trunk_lean_max"] = schema.value("trunk_lean_max", float(np.nanpercentile(sTr, 85)),
                                           note="85th percentile of trunk angle through the window")
        M["trunk_lean_accel"] = schema.value("trunk_lean_accel", None,
                                             note="the verified window rides the run, not its first strides")
        # stride frequency from ankle horizontal separation oscillation
        sep = []
        for k, s in zip(K, S):
            if k is None or min(s[KP["l_ank"]], s[KP["r_ank"]]) < 0.35:
                sep.append(None)
            else:
                sep.append(float(k[KP["l_ank"]][0] - k[KP["r_ank"]][0]))
        sepS = smooth(sep, 5)
        sepS = sepS - np.nanmean(sepS)
        # the catalogue metric is cadence AT TOP SPEED: take the highest
        # dominant frequency over sliding 4 s pieces, not the window mean
        W4 = int(4 * FPS)
        f_step = 0.0
        for s0 in range(0, max(len(sepS) - W4, 1), W4 // 2):
            seg = np.nan_to_num(sepS[s0:s0 + W4])
            if len(seg) < W4 // 2:
                continue
            f = np.fft.rfftfreq(len(seg), 1 / FPS)
            P = np.abs(np.fft.rfft(seg)) ** 2
            band = (f >= 1.0) & (f <= 2.8)  # ankle separation cycles once per L+R stride
            if band.sum():
                f_step = max(f_step, float(f[band][np.argmax(P[band])]) * 2)
        if f_step > 0:
            M["stride_freq"] = schema.value("stride_freq", f_step,
                                            note="peak 4 s cadence from the ankle-separation signal, both feet counted")
            kin = json.load(open(KIN / f"{pid}.json"))
            vp = kin["metrics"]["v_max"]["v"]
            if vp and f_step > 0:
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
                                           note="mean |L-R|/max over hip ROM and knee flexion; a single "
                                                "camera axis inflates apparent asymmetry")

        ds = 2  # strips at 12.5 Hz
        strips = {
            "t": [round(x, 2) for x in T[::ds]],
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
                            "n_poses": n_ok, "mean_score": round(mean_sc, 3),
                            "clip": w["clip"], "v_peak": w["run"].get("v_peak")}],
               "metrics": M, "strips": strips,
               "source": "RTMPose-x halpe26 over a trajectory-verified window"}
        json.dump(obj, open(outf, "w"), indent=1)
        pub = sum(1 for m in M.values() if m.get("v") is not None)
        print(f"{pid}: {n_ok} skeletons, {pub} biomech metrics", flush=True)


if __name__ == "__main__":
    main()
