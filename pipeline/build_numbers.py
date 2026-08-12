"""Read shirt numbers off the players' backs and check them against the sheet.

For every player with trajectory-verified windows, OCR the torso region of
every verified box (EasyOCR scene-text CRNN, digits only, geometry-gated so a
neighbour's number in the same crop is not counted; Apple Vision was tried
first and read nothing on this footage). The read is evidence FOR or AGAINST
the team-sheet identity - it never renames anyone. Verdicts:
  confirmed  - the team-sheet number is read repeatedly and dominates
  illegible  - no confident digit was ever read (small/blurred/facing away)
  mismatch   - a different number dominates (flagged, never auto-renamed)

Writes store/build/numbers/<pid>.json.
Usage: build_numbers.py [--pids ...]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WIN = ROOT / "store" / "build" / "windows"
CLIPS = ROOT / "work" / "windows"
OUT = ROOT / "store" / "build" / "numbers"
MAX_BOXES = 130
MIN_CONF = 0.25

_reader = None

def reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def ocr_digits(img_bgr):
    """digit strings with normalized observation geometry (x, y, h fractions)"""
    h, w = img_bgr.shape[:2]
    out = []
    for pts, s, conf in reader().readtext(img_bgr, allowlist="0123456789"):
        s = str(s).strip()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx = (min(xs) + max(xs)) / 2 / w
        cy = (min(ys) + max(ys)) / 2 / h
        bh = (max(ys) - min(ys)) / h
        out.append((s, float(conf), cx, cy, bh))
    return out


def torso_crop(fr, box, rect):
    rx, ry = rect[0], rect[1]
    x0, y0, x1, y1 = box
    bw_, bh = x1 - x0, y1 - y0
    tx0 = int(max(0, x0 - rx + 0.06 * bw_)); tx1 = int(min(fr.shape[1], x1 - rx - 0.06 * bw_))
    ty0 = int(max(0, y0 - ry + 0.10 * bh)); ty1 = int(min(fr.shape[0], y0 - ry + 0.58 * bh))
    c = fr[ty0:ty1, tx0:tx1]
    if c.size == 0 or c.shape[0] < 18 or c.shape[1] < 12:
        return None
    c = cv2.convertScaleAbs(c, alpha=1.6, beta=16)
    c = cv2.resize(c, (c.shape[1] * 4, c.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def roster_shirts(roster):
    return {str(e.get("shirt")) for e in roster.values() if e.get("shirt")}


def judge(reads, sheet, shirts):
    """verdict from digit reads. Rules learned on this footage:
    - a rival must be a shirt number someone actually wears (a lone '0' is a
      partial read of 40/20/etc, not a player);
    - a single digit contained in a two-digit sheet number is a partial read
      of it (46 half-hidden reads as 4 or 6), counted as weak agreement."""
    exact_w = exact_n = partial_n = 0.0
    count = defaultdict(int)
    weight = defaultdict(float)
    for r in reads:
        s = r["s"]
        if s == sheet:
            exact_n += 1
            exact_w += r["conf"]
        elif len(s) == 1 and len(sheet) == 2 and s in sheet and s != "0":
            partial_n += 1
        elif s in shirts:
            count[s] += 1
            weight[s] += r["conf"]
    rival = max(count, key=lambda k: weight[k], default=None)
    by_win = defaultdict(lambda: defaultdict(int))
    for r in reads:
        if r["s"] in shirts and r["s"] != sheet:
            by_win[r["clip"]][r["s"]] += 1
    window_flags = []
    for clip, cnt in by_win.items():
        sheet_here = sum(1 for r in reads if r["clip"] == clip and r["s"] == sheet)
        riv = max(cnt, key=lambda k: cnt[k], default=None)
        if riv and cnt[riv] >= 3 and sheet_here == 0:
            window_flags.append({"clip": clip, "rival": riv, "n": cnt[riv]})
    exact_n = int(exact_n)
    partial_n = int(partial_n)
    if exact_n >= 2 and exact_w >= 1.2 and exact_n >= 0.5 * (exact_n + sum(count.values())):
        verdict = "confirmed"
    elif rival and count[rival] >= 3 and weight[rival] >= 1.5 and exact_n == 0:
        verdict = "mismatch"
    elif exact_n + partial_n + sum(count.values()) == 0:
        verdict = "illegible"
    else:
        verdict = "inconclusive"
    return verdict, exact_n, exact_w, partial_n, rival, count, weight, window_flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", default="")
    args = ap.parse_args()
    want = set(args.pids.split(",")) if args.pids else None
    OUT.mkdir(parents=True, exist_ok=True)
    roster = json.load(open(ROOT / "store" / "roster.json"))

    for wf in sorted(WIN.glob("4*.json")):
        pid = wf.stem
        if want and pid not in want:
            continue
        outf = OUT / f"{pid}.json"
        sheet = roster.get(pid, {}).get("shirt")
        wins = [w for w in json.load(open(wf))["windows"] if w.get("verified") and w.get("boxes")]
        if not wins or sheet is None:
            continue
        # away-kind windows first (back faces the camera there), then the rest
        wins.sort(key=lambda w: (w.get("kind") != "away", ))
        cands = []
        for w in wins:
            for b in w["boxes"]:
                cands.append((w, b, b["box"][3] - b["box"][1]))
        cands.sort(key=lambda c: (c[0].get("kind") != "away", -c[2]))
        cands = cands[:MAX_BOXES]
        by_clip = defaultdict(list)
        for w, b, _ in cands:
            by_clip[w["clip"]].append((w, b))
        reads = []
        n_checked = 0
        for clip, items in by_clip.items():
            path = CLIPS / clip
            if not path.exists():
                continue
            cap = cv2.VideoCapture(str(path))
            for w, b in sorted(items, key=lambda x: x[1]["i"]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, b["i"])
                ok, fr = cap.read()
                if not ok:
                    continue
                t = torso_crop(fr, b["box"], w["rect"])
                if t is None:
                    continue
                n_checked += 1
                for s, conf, cx, cy, h in ocr_digits(t):
                    if not (s.isdigit() and 1 <= len(s) <= 2):
                        continue
                    if conf < MIN_CONF or h < 0.16 or not (0.18 < cx < 0.82):
                        continue
                    reads.append({"s": s, "conf": round(conf, 2),
                                  "clip": clip, "i": b["i"]})
            cap.release()
        verdict, agree_n, agree_w, partial_n, rival, count, weight, window_flags = \
            judge(reads, str(sheet), roster_shirts(roster))
        total_n = sum(count.values())
        json.dump({"pid": pid, "team_sheet": str(sheet), "verdict": verdict,
                   "frames_checked": n_checked, "n_digit_reads": total_n,
                   "sheet_reads": agree_n, "sheet_weight": round(agree_w, 2),
                   "partial_reads": partial_n,
                   "rival": ({"s": rival, "n": count[rival], "w": round(weight[rival], 2)}
                             if rival else None),
                   "window_flags": window_flags,
                   "reads": reads[:60]},
                  open(outf, "w"), indent=1)
        print(f"{pid}: sheet={sheet} {verdict} ({agree_n}/{total_n} reads, "
              f"{n_checked} frames)", flush=True)


if __name__ == "__main__":
    main()
