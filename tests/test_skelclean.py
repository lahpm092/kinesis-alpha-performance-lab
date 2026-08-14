"""Unit tests for pipeline.skelclean against a synthetic walking skeleton.

A sine-driven halpe26 / MHR-70 sequence stands in for real footage; each test
injects one specific defect (a low-confidence joint, a fused-player bone
stretch, a teleporting joint, a corrupted 3D frame) and checks that the right
gate removes exactly it - and that the report counts say so.

Runs under pytest, or standalone:

    python tests/test_skelclean.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline import skelclean  # noqa: E402

FPS = 25.0


def skel2d_seq(n=120):
    """walking-ish halpe26 sequence: ~170 px body, 3 px/frame drift,
    12 px limb swing at 1.5 Hz; scores 0.9 everywhere"""
    base = np.array([
        [100, 18],              # 0 nose
        [96, 15], [104, 15],    # 1/2 eyes
        [92, 18], [108, 18],    # 3/4 ears
        [82, 42], [118, 42],    # 5/6 shoulders
        [78, 70], [122, 70],    # 7/8 elbows
        [76, 96], [124, 96],    # 9/10 wrists
        [90, 100], [110, 100],  # 11/12 hips
        [88, 140], [112, 140],  # 13/14 knees
        [88, 178], [112, 178],  # 15/16 ankles
        [100, 8],               # 17 head
        [100, 40],              # 18 neck
        [100, 100],             # 19 hip root
        [84, 186], [116, 186],  # 20/21 big toes
        [82, 184], [118, 184],  # 22/23 small toes
        [92, 182], [108, 182],  # 24/25 heels
    ], float)
    t = np.arange(n) / FPS
    K = np.repeat(base[None], n, 0)
    K[:, :, 0] += (3.0 * np.arange(n))[:, None]
    swing = 12.0 * np.sin(2 * np.pi * 1.5 * t)
    for j, s in ((9, 1), (10, -1), (13, 1), (14, -1),
                 (15, -1), (16, 1), (20, -1), (21, 1),
                 (22, -1), (23, 1), (24, -1), (25, 1)):
        K[:, j, 0] += s * swing
    S = np.full((n, 26), 0.9)
    return K, S


def skel3d_seq(n=120):
    """MHR-70 stand-in: named joints (skelclean.J70) at anatomical spots
    (shoulder-hip scale ~0.617 m), the rest on a deterministic grid;
    legs swing 0.20 m at 1.5 Hz in z"""
    base = np.zeros((70, 3))
    for j in range(70):
        base[j] = [0.12 * np.sin(0.7 * j), -0.8 + 0.024 * j,
                   0.08 * np.cos(1.3 * j)]
    named = {5: (-0.18, 0.55, 0.0), 6: (0.18, 0.55, 0.0),
             9: (-0.10, 0.0, 0.0), 10: (0.10, 0.0, 0.0),
             11: (-0.10, -0.45, 0.0), 12: (0.10, -0.45, 0.0),
             13: (-0.10, -0.90, 0.0), 14: (0.10, -0.90, 0.0),
             15: (-0.10, -0.98, 0.12), 17: (-0.10, -0.98, -0.08),
             18: (0.10, -0.98, 0.12), 20: (0.10, -0.98, -0.08),
             69: (0.0, 0.62, 0.0)}
    for j, p in named.items():
        base[j] = p
    t = np.arange(n) / FPS
    K = np.repeat(base[None], n, 0)
    sw = 0.20 * np.sin(2 * np.pi * 1.5 * t)
    for j, s in ((11, 1), (12, -1), (13, 1), (14, -1),
                 (15, 1), (17, 1), (18, -1), (20, -1)):
        K[:, j, 2] += s * sw
    return K, np.ones(n, bool)


def test_clean_input_untouched():
    """a defect-free walking sequence passes every gate whole"""
    K, S = skel2d_seq()
    out, present, rep = skelclean.clean2d(K, S, FPS)
    assert present.all(), "no gate may fire on clean input"
    assert rep["dropped_total"] == 0 and rep["gaps_filled"] == 0
    assert np.isfinite(out).all()
    assert json.dumps(rep)  # report must be JSON-serialisable


def test_conf_gate():
    K, S = skel2d_seq()
    S[30:40, 8] = 0.1  # 10 frames of low-confidence right elbow
    out, present, rep = skelclean.clean2d(K, S, FPS)
    assert rep["dropped_conf"] == 10
    assert rep["dropped_bone"] == 0 and rep["dropped_jump"] == 0
    assert rep["gaps_filled"] == 0, "a 10-frame gap must NOT be bridged"
    assert not present[30:40, 8].any()
    assert np.isnan(out[30:40, 8]).all()
    assert present.sum() == 120 * 26 - 10
    assert json.dumps(rep)


def test_bone_gate_fused_player():
    """a wrist landing on another body stretches bone (7,9); the child (9)
    is dropped exactly on the corrupted frames"""
    K, S = skel2d_seq()
    K[60:66, 9, 0] += 250.0
    out, present, rep = skelclean.clean2d(K, S, FPS)
    assert rep["dropped_bone"] == 6
    assert rep["dropped_conf"] == 0 and rep["dropped_jump"] == 0
    assert rep["dropped_total"] == 6
    assert not present[60:66, 9].any()
    assert np.isnan(out[60:66, 9]).all()
    assert present[:, 7].all(), "the parent joint (elbow) stays"
    assert rep["pct_joints_dropped"] == round(100.0 * 6 / (120 * 26), 2)


def test_jump_gate_teleport():
    """a jointless-in-the-bone-tree keypoint (22, small toe) teleporting
    200 px is caught by temporal consistency alone"""
    K, S = skel2d_seq()
    K[50:56, 22, 1] += 200.0
    out, present, rep = skelclean.clean2d(K, S, FPS)
    assert rep["dropped_jump"] == 6
    assert rep["dropped_conf"] == 0 and rep["dropped_bone"] == 0
    assert not present[50:56, 22].any()
    assert np.isnan(out[50:56, 22]).all()
    assert present[56:, 22].all(), "the joint is re-accepted once it returns"
    assert rep["gaps_filled"] == 0


def test_gap_fill_2d():
    """a 2-frame hole (<= max_gap) is bridged linearly; present says so"""
    K, S = skel2d_seq()
    S[50:52, 5] = 0.1
    out, present, rep = skelclean.clean2d(K, S, FPS)
    assert rep["dropped_conf"] == 2 and rep["gaps_filled"] == 2
    assert rep["pct_gaps_filled"] == 100.0
    assert present[50:52, 5].all()
    exp50 = K[49, 5] + (K[52, 5] - K[49, 5]) * (1 / 3)
    exp51 = K[49, 5] + (K[52, 5] - K[49, 5]) * (2 / 3)
    assert np.allclose(out[50, 5], exp50)
    assert np.allclose(out[51, 5], exp51)


def test_clean3d_frame_gate():
    """5 whole-body corrupted frames stay NaN; a single one is bridged"""
    K, ok = skel3d_seq()
    K[40:45] += np.array([1.0, 0.0, 0.0])  # 5-frame corruption: > max_gap
    K[80] += np.array([1.0, 0.0, 0.0])     # 1-frame corruption: bridgeable
    out, ok_out, rep = skelclean.clean3d(K, ok, FPS, smooth_win=0)
    assert rep["frames_dropped"] == 6
    assert rep["joints_dropped_jump"] == 0
    assert not ok_out[40:45].any()
    assert np.isnan(out[40:45]).all()
    assert ok_out[80], "a 1-frame hole is bridged"
    assert rep["gaps_filled"] == 70
    assert np.allclose(out[80], (out[79] + out[81]) / 2)
    assert rep["n_ok_out"] == 120 - 5
    assert abs(rep["body_scale_m"] - 0.617) < 0.01
    assert json.dumps(rep)


def test_clean3d_joint_gate():
    """one non-named joint teleporting 1.5 m is dropped per-joint; the
    frames themselves survive"""
    K, ok = skel3d_seq()
    K[60:66, 30, 0] += 1.5
    out, ok_out, rep = skelclean.clean3d(K, ok, FPS)
    assert rep["frames_dropped"] == 0
    assert rep["joints_dropped_jump"] == 6
    assert rep["gaps_filled"] == 0
    assert np.isnan(out[60:66, 30]).all()
    assert np.isfinite(out[:60, 30]).all() and np.isfinite(out[66:, 30]).all()
    assert ok_out.all()


def test_clean3d_smoothing_never_fills():
    """savgol touches only continuously present runs: the NaN pattern with
    and without smoothing is identical"""
    K, ok = skel3d_seq()
    K[40:45] += np.array([1.0, 0.0, 0.0])
    raw, _, _ = skelclean.clean3d(K, ok, FPS, smooth_win=0)
    smo, _, rep = skelclean.clean3d(K, ok, FPS, smooth_win=7)
    assert rep["smoothed_runs"] > 0
    assert np.array_equal(np.isnan(raw), np.isnan(smo))


def test_determinism():
    K, S = skel2d_seq()
    S[30:40, 8] = 0.1
    K[60:66, 9, 0] += 250.0
    a = skelclean.clean2d(K, S, FPS)
    b = skelclean.clean2d(K, S, FPS)
    assert np.array_equal(a[0], b[0], equal_nan=True)
    assert np.array_equal(a[1], b[1])
    assert a[2] == b[2]
    K3, ok = skel3d_seq()
    K3[40:45] += np.array([1.0, 0.0, 0.0])
    c = skelclean.clean3d(K3, ok, FPS)
    d = skelclean.clean3d(K3, ok, FPS)
    assert np.array_equal(c[0], d[0], equal_nan=True)
    assert np.array_equal(c[1], d[1])
    assert c[2] == d[2]


def main() -> None:
    for fn in (test_clean_input_untouched,
               test_conf_gate,
               test_bone_gate_fused_player,
               test_jump_gate_teleport,
               test_gap_fill_2d,
               test_clean3d_frame_gate,
               test_clean3d_joint_gate,
               test_clean3d_smoothing_never_fills,
               test_determinism):
        fn()
        print(f"ok  {fn.__name__}")
    print("all skelclean tests passed")


if __name__ == "__main__":
    main()
