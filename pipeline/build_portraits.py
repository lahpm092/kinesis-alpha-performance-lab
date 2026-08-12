"""SAM 3 portrait cutouts from trajectory-verified windows.

For each player with a verified window, take their sharpest large frames, run
SAM 3 (text prompt "person") on a portrait crop, keep the masklet that owns the
detector box, and composite a transparent-background cutout. The portrait is
the match footage itself - no stock photo, no lookup image, and a player who
never entered a verified window keeps a null with the reason.

Writes store/media/portraits/<pid>.png (+ _report.json).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
WIN = ROOT / "store" / "build" / "windows"
CLIPS = ROOT / "work" / "windows"
OUT = ROOT / "store" / "media" / "portraits"
MODEL_DIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/models/sam3-hf")
N_FRAMES = 4          # candidate frames per player
CROP_PAD = 0.30
OUT_H = 560

_model = None

def sam():
    global _model
    if _model is None:
        from transformers import Sam3VideoModel, Sam3VideoProcessor
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = Sam3VideoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to(dev).eval()
        p = Sam3VideoProcessor.from_pretrained(MODEL_DIR)
        _model = (m, p, dev)
    return _model


def read_frames(clip, idxs):
    cap = cv2.VideoCapture(str(clip))
    want = sorted(set(idxs))
    out, i = {}, 0
    while want:
        ok, fr = cap.read()
        if not ok:
            break
        if i == want[0]:
            out[i] = fr
            want.pop(0)
        i += 1
    cap.release()
    return out


def cutout_from_crop(crop_bgr, box_in_crop):
    """run SAM3 on one crop; return (rgba cutout, mask fraction) or None"""
    model, proc, dev = sam()
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    state = proc.init_video_session(
        video=[rgb], inference_device=dev, inference_state_device="cpu",
        processing_device="cpu", video_storage_device="cpu", dtype=torch.bfloat16)
    proc.add_text_prompt(state, "person")
    best = None
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(state):
            res = proc.postprocess_outputs(state, out)
            masks = res.get("masks")
            if masks is None:
                continue
            masks = masks.cpu().numpy()
            x0, y0, x1, y1 = [int(v) for v in box_in_crop]
            tgt = np.zeros(masks.shape[-2:], bool)
            tgt[max(y0, 0):y1, max(x0, 0):x1] = True
            for k in range(masks.shape[0]):
                m = masks[k]
                if m.ndim == 3:
                    m = m[0]
                m = m > 0.5
                inter = (m & tgt).sum()
                union = (m | tgt).sum()
                iou = inter / max(union, 1)
                if best is None or iou > best[1]:
                    best = (m, float(iou))
    if best is None or best[1] < 0.15:
        return None
    m = best[0].astype(np.uint8)
    # keep the largest connected component only
    n, lab = cv2.connectedComponents(m)
    if n > 2:
        sizes = [(lab == i).sum() for i in range(1, n)]
        m = (lab == 1 + int(np.argmax(sizes))).astype(np.uint8)
    ys, xs = np.where(m)
    if len(ys) < 400:
        return None
    y0m, y1m = ys.min(), ys.max()
    x0m, x1m = xs.min(), xs.max()
    # a mask much wider than the detector's box is two players fused - skip it
    if (x1m - x0m) > 1.35 * max(box_in_crop[2] - box_in_crop[0], 1):
        return None
    pad = 6
    y0m = max(0, y0m - pad); x0m = max(0, x0m - pad)
    y1m = min(m.shape[0], y1m + pad); x1m = min(m.shape[1], x1m + pad)
    alpha = cv2.GaussianBlur(m[y0m:y1m, x0m:x1m] * 255, (3, 3), 0)
    rgba = np.dstack([crop_bgr[y0m:y1m, x0m:x1m], alpha])
    frac = float(m.sum()) / m.size
    return rgba, frac


def sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    roster = json.load(open(ROOT / "store" / "roster.json"))
    shirts = {str(e.get("shirt")) for e in roster.values() if e.get("shirt")}
    for wf in sorted(WIN.glob("4*.json")):
        pid = wf.stem
        if only and pid not in only:
            continue
        if (OUT / f"{pid}.png").exists():
            continue
        sheet = str(roster.get(pid, {}).get("shirt"))
        nf = ROOT / "store" / "build" / "numbers" / f"{pid}.json"
        banned, reads_map = set(), {}
        if nf.exists():
            num = json.load(open(nf))
            banned = {x["clip"] for x in num.get("window_flags", [])}
            for r in num.get("reads", []):
                reads_map[(r["clip"], r["i"])] = r["s"]
        wins = [w for w in json.load(open(wf))["windows"]
                if w.get("verified") and w.get("boxes") and w["clip"] not in banned]
        if not wins:
            continue
        # every candidate frame from every verified window; a frame within 12
        # frames of an OCR read of a DIFFERENT rostered number is identity-
        # suspect - drop it; a frame that read the sheet number is identity-
        # certain - put it first
        rival_at = [(c, i) for (c, i), s in reads_map.items()
                    if s != sheet and s in shirts]
        cands = []
        for w in wins:
            for b in w["boxes"]:
                if any(c == w["clip"] and abs(i - b["i"]) <= 12 for c, i in rival_at):
                    continue
                tag = reads_map.get((w["clip"], b["i"]))
                x0, y0, x1, y1 = b["box"]
                score = (y1 - y0) * b["score"] * (40.0 if tag == sheet else 1.0)
                cands.append((w, b, score))
        cands.sort(key=lambda c: -c[2])
        picked = []
        seen_i = set()
        for w, b, _ in cands:
            key = (w["clip"], b["i"] // 12)
            if key in seen_i:
                continue
            seen_i.add(key)
            picked.append((w, b, reads_map.get((w["clip"], b["i"])) == sheet))
            if len(picked) >= N_FRAMES:
                break
        best_out = None
        by_clip = {}
        for w, b, certain in picked:
            by_clip.setdefault(w["clip"], []).append((w, b, certain))
        for clip, items in by_clip.items():
            frames = read_frames(CLIPS / clip, [b["i"] for _, b, _ in items])
            for w, b, certain in items:
                fr = frames.get(b["i"])
                if fr is None:
                    continue
                rx, ry = w["rect"][0], w["rect"][1]
                x0, y0, x1, y1 = b["box"]
                bw, bh = x1 - x0, y1 - y0
                cx0 = int(max(0, x0 - rx - CROP_PAD * bw)); cy0 = int(max(0, y0 - ry - CROP_PAD * bh))
                cx1 = int(min(fr.shape[1], x1 - rx + CROP_PAD * bw)); cy1 = int(min(fr.shape[0], y1 - ry + CROP_PAD * bh))
                crop = fr[cy0:cy1, cx0:cx1]
                if crop.size == 0 or crop.shape[0] < 90:
                    continue
                # night footage: lift the shadows before matting
                crop = cv2.convertScaleAbs(crop, alpha=1.5, beta=14)
                res = cutout_from_crop(crop, (x0 - rx - cx0, y0 - ry - cy0, x1 - rx - cx0, y1 - ry - cy0))
                if res is None:
                    continue
                rgba, frac = res
                # an OCR-confirmed frame outranks any merely-bigger frame
                score = rgba.shape[0] * np.sqrt(sharpness(crop)) * (40.0 if certain else 1.0)
                if best_out is None or score > best_out[1]:
                    best_out = (rgba, score, w["clip"], b["i"])
        if best_out is None:
            report[pid] = {"ok": False, "why": "sam found no clean person mask in the candidate frames"}
            print(f"{pid}: no cutout", flush=True)
            continue
        rgba = best_out[0]
        scale = OUT_H / rgba.shape[0]
        rgba = cv2.resize(rgba, (int(rgba.shape[1] * scale), OUT_H), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(OUT / f"{pid}.png"), rgba)
        report[pid] = {"ok": True, "clip": best_out[2], "frame": int(best_out[3]), "h_px": int(OUT_H)}
        print(f"{pid}: portrait from {best_out[2]} frame {best_out[3]}", flush=True)
    json.dump(report, open(OUT / "_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
