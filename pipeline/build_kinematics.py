"""Per-player physical metrics from the dataset tracker (25 fps, pitch metres).

Positions are the Bepro tracker annotations shipped with SoccerTrack v2 —
absolute pitch coordinates, so speed and acceleration carry no stature-scale
error. Derivatives are never taken across a tracking gap (> 0.5 s); every
published number passes through schema.value(), which withholds anything
outside human plausibility limits, and the observation gates of the catalogue
apply (v_max 120 s, per-90 rates 300 s, braking slope 5 efforts, COD 8 turns).

Writes store/build/kinematics/<pid>.json per docs/STORE.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lab import schema  # noqa: E402

MDIR = Path("/Users/hive/Claude Code/PerformanceLabVideo/data/match/117092")
OUT = ROOT / "store" / "build" / "kinematics"
PITCH = np.array([105.0, 68.0])
FPS = 25.0
GAP_S = 0.5          # never differentiate across a longer hole
EDGE_S = 0.4         # trim filter edge artifacts per segment
HSR, SPRINT = 5.5, 7.0
ACC_EV, DEC_EV, HOLD_S = 2.0, -2.5, 0.4
ZONES = [("walk", 0, 2), ("jog", 2, 4), ("run", 4, HSR), ("hsr", HSR, SPRINT), ("sprint", SPRINT, 99)]
HEAT_NX, HEAT_NY = 24, 16

b_pos, a_pos = butter(4, 1.5 / (FPS / 2), "low")     # positions -> speed
b_acc, a_acc = butter(2, 2.0 / (FPS / 2), "low")     # speed -> acceleration

roster = json.load(open(ROOT / "store" / "roster.json"))


def segments(t):
    """index slices of continuous 25 fps runs (gap > GAP_S splits)"""
    cuts = np.where(np.diff(t) > GAP_S)[0]
    starts = np.r_[0, cuts + 1]
    ends = np.r_[cuts + 1, len(t)]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= int(2.0 * FPS)]


class Track:
    """One player-half: filtered kinematics per continuous segment."""

    def __init__(self, t, xy):
        self.t, self.xy = t, xy
        self.seg = segments(t)
        self.v = np.full(len(t), np.nan)
        self.a = np.full(len(t), np.nan)
        self.dist = 0.0
        edge = int(EDGE_S * FPS)
        for s, e in self.seg:
            p = filtfilt(b_pos, a_pos, xy[s:e], axis=0)
            vel = np.gradient(p, t[s:e], axis=0)
            spd = np.linalg.norm(vel, axis=1)
            acc = np.gradient(filtfilt(b_acc, a_acc, spd), t[s:e])
            spd[:edge] = np.nan; spd[-edge:] = np.nan
            acc[:edge] = np.nan; acc[-edge:] = np.nan
            self.v[s:e] = spd
            self.a[s:e] = acc
            self.dist += float(np.nansum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        self.minutes = sum(t[e - 1] - t[s] for s, e in self.seg) / 60.0


def efforts(t, x, thr, above, hold=HOLD_S, v=None, min_dv=0.0):
    """[(i0,i1)] where signal stays past thr for >= hold seconds.

    With v and min_dv set, an effort must also actually change speed by
    min_dv - a threshold crossing that accumulates no speed is the tracker's
    noise, not a movement.
    """
    ok = (x > thr) if above else (x < thr)
    ok &= ~np.isnan(x)
    out, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            if t[j - 1] - t[i] >= hold:
                if v is None or min_dv <= 0:
                    out.append((i, j))
                else:
                    dv = v[j - 1] - v[i]
                    if (above and dv >= min_dv) or (not above and dv <= -min_dv):
                        out.append((i, j))
            i = j
        else:
            i += 1
    return out


def best_sprint_fit(tr):
    """tau from v(t) = v_max (1 - exp(-t/tau)) on the best standing sprint."""
    best = None
    for s, e in tr.seg:
        t, v = tr.t[s:e], tr.v[s:e]
        for i0, i1 in efforts(t, v, HSR, True, hold=0.8):
            k = i0
            while k > 0 and not np.isnan(v[k - 1]) and v[k - 1] > 1.5:
                k -= 1
            if np.isnan(v[k]) or v[k] > 1.5 or t[i1 - 1] - t[k] < 1.5:
                continue
            tt, vv = t[k:i1] - t[k], v[k:i1]
            m = ~np.isnan(vv)
            if m.sum() < 20:
                continue
            tt, vv = tt[m], vv[m]
            vmax = np.nanmax(vv)
            # linearised fit: ln(1 - v/vmax') over vmax' slightly above peak
            vm = vmax * 1.02
            y = 1 - vv / vm
            good = y > 0.02
            if good.sum() < 12:
                continue
            slope = np.polyfit(tt[good], np.log(y[good]), 1)[0]
            if slope >= -1e-3:
                continue
            tau = -1.0 / slope
            pred = vm * (1 - np.exp(-tt / tau))
            ss_res = np.sum((vv - pred) ** 2)
            ss_tot = np.sum((vv - vv.mean()) ** 2)
            r2 = 1 - ss_res / max(ss_tot, 1e-9)
            if r2 >= 0.90 and (best is None or vmax > best[1]):
                best = (tau, vmax, r2)
    return best


def turns(tr):
    """change-of-direction events.

    Heading is taken from the low-pass filtered velocity, and the turn angle is
    measured between the MEAN velocity vector 0.2-0.6 s before the candidate
    instant and the mean 0.2-0.6 s after it - a jittery heading sample cannot
    fire this on its own. Entry >= 3 m/s, both windows moving >= 2 m/s.
    """
    out = []
    Wo, Wi = int(0.6 * FPS), int(0.2 * FPS)
    step = int(0.2 * FPS)
    for s, e in tr.seg:
        t, xy, v = tr.t[s:e], tr.xy[s:e], tr.v[s:e]
        if e - s < 4 * Wo:
            continue
        p = filtfilt(b_pos, a_pos, xy, axis=0)
        vel = np.gradient(p, t, axis=0)
        for i in range(Wo, len(t) - Wo, step):
            va = vel[i - Wo:i - Wi].mean(axis=0)
            vb = vel[i + Wi:i + Wo].mean(axis=0)
            sa, sb = np.linalg.norm(va), np.linalg.norm(vb)
            if sa < 3.0 or sb < 2.0:
                continue
            cosang = np.clip(np.dot(va, vb) / (sa * sb), -1, 1)
            dh = float(np.degrees(np.arccos(cosang)))
            if dh < 45:
                continue
            # integrative check quantisation cannot fake: one second on, the
            # player must sit >= 1.5 m off the straight-line continuation
            j = min(i + int(1.0 * FPS), len(t) - 1)
            dev = np.linalg.norm(p[j] - (p[i] + va * (t[j] - t[i])))
            if dev < 1.5:
                continue
            path = float(np.nansum(np.linalg.norm(np.diff(xy[i - Wo:i + Wo], axis=0), axis=1)))
            sign = float(np.sign(va[0] * vb[1] - va[1] * vb[0]))
            out.append({"t": float(t[i]), "deg": dh, "entry": float(sa),
                        "exit": float(sb), "path": path, "dt": float(t[i + Wo - 1] - t[i - Wo]),
                        "side": "L" if sign > 0 else "R"})
    # de-duplicate overlapping windows: keep the sharpest inside 1.5 s
    out.sort(key=lambda r: r["t"])
    dedup = []
    for r in out:
        if dedup and r["t"] - dedup[-1]["t"] < 1.5:
            if r["deg"] > dedup[-1]["deg"]:
                dedup[-1] = r
        else:
            dedup.append(r)
    return dedup


def load_half(path):
    d = np.load(path, allow_pickle=True)
    f, p, l = d["frames"], d["pid"], d["loc"]
    o = np.lexsort((f, p))
    return f[o], p[o], l[o] * PITCH


def attack_sign(pids_half, xy_by_pid, team_of):
    """+1 if the team attacks +x this half, judged from its goalkeeper's end."""
    sign = {}
    for team in set(team_of.values()):
        gk = [p for p in pids_half
              if team_of.get(p) == team and roster.get(str(int(p)), {}).get("position") == "GK"
              and len(xy_by_pid[p][1]) > 3000]
        if gk:
            gx = np.nanmean(xy_by_pid[gk[0]][1][:, 0])
        else:
            xs = [np.nanmean(xy_by_pid[p][1][:, 0]) for p in pids_half if team_of.get(p) == team]
            gx = float(np.nanmean(xs))  # crude fallback: squad centroid
        sign[team] = +1.0 if gx < PITCH[0] / 2 else -1.0
    return sign


def spatial_block(halves, pid_):
    """nearest-opponent terms at 5 Hz, vectorised over each half."""
    nn_all, nn_rate_all, spread_all = [], [], []
    obs_s = 0.0
    for H in halves.values():
        if pid_ not in H["by_pid"]:
            continue
        grid_t, pos, cols, team_arr = H["grid_t"], H["grid_pos"], H["cols"], H["team_arr"]
        j = cols[pid_]
        me = pos[:, j]
        mine = team_arr[j]
        opp = pos[:, team_arr != mine]
        mates = pos[:, (team_arr == mine) & (np.arange(pos.shape[1]) != j)]
        dd = np.linalg.norm(opp - me[:, None], axis=2)
        nn = np.nanmin(dd, axis=1)
        ok = ~np.isnan(nn) & ~np.isnan(me[:, 0])
        if ok.sum() < 50:
            continue
        nn_all.append(nn[ok])
        rate = np.diff(nn) / np.diff(grid_t)
        rok = ok[1:] & ok[:-1] & (np.abs(rate) < 20)
        nn_rate_all.append(rate[rok])
        md = np.linalg.norm(mates - me[:, None], axis=2)
        md = np.sort(md, axis=1)[:, :3]
        spread_all.append(np.nanmean(md[ok], axis=1))
        obs_s += ok.sum() / 5.0
    if not nn_all:
        return None
    nn = np.concatenate(nn_all)
    rate = np.concatenate(nn_rate_all) if nn_rate_all else np.array([])
    spread = np.concatenate(spread_all)
    closing = -rate[rate < 0]
    gain = rate[rate > 0]
    return {
        "nn_dist_mean": float(np.mean(nn)),
        "approach_speed_p95": float(np.percentile(closing, 95)) if len(closing) > 50 else None,
        "space_gain_m": float(np.sum(gain) * 0.2),   # per-90 scaling happens with the load block
        "teammate_spread": float(np.mean(spread)),
        "obs_s": obs_s,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    halves = {}
    for name, path in (("1st", MDIR / "tracker_pos_1st.npz"), ("2nd", MDIR / "tracker_pos_2nd.npz")):
        f, p, xy = load_half(path)
        by_pid = {}
        for q in np.unique(p):
            m = p == q
            by_pid[q] = (f[m] / FPS, xy[m])
        team_of = {q: roster.get(str(int(q)), {}).get("team") for q in by_pid}
        # 5 Hz shared grid for spatial terms. Pids missing from the team sheet
        # (officials or unlisted substitutes) stay out of the team geometry.
        t0, t1 = f.min() / FPS, f.max() / FPS
        grid_t = np.arange(t0, t1, 0.2)
        pids_sorted = sorted(q for q in by_pid if team_of.get(q))
        cols = {q: i for i, q in enumerate(pids_sorted)}
        grid_pos = np.full((len(grid_t), len(pids_sorted), 2), np.nan)
        for q, i in cols.items():
            tq, xq = by_pid[q]
            for k in range(2):
                gp = np.interp(grid_t, tq, xq[:, k], left=np.nan, right=np.nan)
                # blank out interpolation across real gaps
                near = np.interp(grid_t, tq, np.arange(len(tq)))
                gap = np.interp(grid_t, tq[:-1], np.diff(tq)) > GAP_S
                gp[gap] = np.nan
                grid_pos[:, i, k] = gp
        team_arr = np.array([1 if team_of[q] == "9834" else 0 for q in pids_sorted])
        halves[name] = {"by_pid": by_pid, "team_of": team_of, "grid_t": grid_t,
                        "grid_pos": grid_pos, "cols": cols, "team_arr": team_arr,
                        "attack": attack_sign(list(by_pid), by_pid, team_of)}

    all_pids = sorted(set().union(*[set(H["by_pid"]) for H in halves.values()]))
    log = {}
    for q in all_pids:
        pid_s = str(int(q))
        info = roster.get(pid_s, {})
        tracks, minutes_by_half, halves_obs = {}, {}, []
        for name, H in halves.items():
            if q in H["by_pid"]:
                t, xy = H["by_pid"][q]
                tr = Track(t, xy)
                if tr.minutes > 0.5:
                    tracks[name] = tr
                    minutes_by_half[name] = round(tr.minutes, 2)
                    halves_obs.append(name)
        if not tracks:
            continue
        minutes = sum(minutes_by_half.values())
        obs_s = minutes * 60.0
        M = {}
        M["obs_minutes"] = schema.value("obs_minutes", minutes)

        v_all = np.concatenate([tr.v for tr in tracks.values()])
        a_all = np.concatenate([tr.a for tr in tracks.values()])
        v_ok = v_all[~np.isnan(v_all)]
        a_ok = a_all[~np.isnan(a_all)]

        if obs_s >= 120 and len(v_ok) > 100:
            vmax = float(np.percentile(v_ok, 99.5))
            M["v_max"] = schema.value("v_max", vmax)
            M["v_max_kmh"] = schema.value("v_max_kmh", vmax * 3.6)
        else:
            M["v_max"] = schema.value("v_max", None, note=f"{minutes:.1f} min observed; a ceiling needs 2 min")
            M["v_max_kmh"] = schema.value("v_max_kmh", None, note="follows v_max")

        # Peak acceleration is not measurable here and is withheld for every
        # player rather than published inflated: the tracker quantises position
        # to roughly a metre at 25 fps, and every estimator tried (filtered
        # derivative at 0.6-2 Hz, effort-mean, integrative dv/dt over real
        # speed rises) lands the whole squad 30-70 % above the human ceiling.
        # That is the tracker talking, not the athletes. Sub-second
        # acceleration needs timing gates or high-speed video - which is
        # precisely the lab's speed-equipment case.
        note_pk = ("withheld for the whole squad: positional quantisation (~1 m at 25 fps) "
                   "inflates sub-second acceleration beyond human limits; measuring this "
                   "needs timing gates or high-speed video")
        M["a_peak"] = schema.value("a_peak", None, note=note_pk)
        M["d_peak"] = schema.value("d_peak", None, note=note_pk)

        # The force-velocity family needs either a clean standing sprint (none
        # occurs in match play here) or sub-second acceleration the tracker
        # cannot support (see a_peak). Withheld with the same escalation path.
        why_fv = ("match play offered no standing sprint to fit, and the tracker's "
                  "quantisation rules out the in-situ acceleration-speed profile; "
                  "a force-velocity profile needs dedicated sprint testing")
        for k in ("tau", "a_max", "f0", "v0", "p_max", "rf_peak"):
            M[k] = schema.value(k, None, note=why_fv)

        # The braking and effort-count family rests on the same acceleration
        # channel as a_peak, and that channel's noise floor - measured on this
        # squad's near-stationary spells - is 3.7 m/s^2 RMS, above the standard
        # 2.0 / 2.5 m/s^2 effort thresholds themselves. Counting or fitting
        # efforts there is counting the tracker.
        why_acc = ("withheld: the acceleration channel's noise floor (3.7 m/s^2 RMS, "
                   "measured while players stand near-still) sits above the effort "
                   "threshold; effort detection needs LPS/GPS athlete tracking or "
                   "higher-resolution video")
        M["d_capacity"] = schema.value("d_capacity", None, note=why_acc)
        M["d_deficit"] = schema.value("d_deficit", None, note=why_acc)

        # change of direction
        tns = []
        for tr in tracks.values():
            tns.extend(turns(tr))
        if len(tns) >= 8 and obs_s >= 90:
            M["cod_count_p90"] = schema.value("cod_count_p90", len(tns) / minutes * 90)
            hard = [r for r in tns if r["deg"] >= 90]
            if len(hard) >= 4:
                loss = [1 - r["exit"] / r["entry"] for r in hard if r["entry"] > 0]
                M["cod_speed_loss"] = schema.value("cod_speed_loss", float(np.mean(loss) * 100))
                deficit = [max(0.0, r["dt"] - r["path"] / r["entry"]) for r in hard]
                M["cod_deficit"] = schema.value("cod_deficit", float(np.mean(deficit)),
                                                note="time lost vs covering the turn path at entry speed, floored at zero per turn")
                L = [1 - r["exit"] / r["entry"] for r in hard if r["side"] == "L"]
                R = [1 - r["exit"] / r["entry"] for r in hard if r["side"] == "R"]
                if len(L) >= 3 and len(R) >= 3:
                    lm, rm = np.mean(L), np.mean(R)
                    M["cod_asymmetry"] = schema.value("cod_asymmetry", abs(lm - rm) / max(lm, rm) * 100)
                else:
                    M["cod_asymmetry"] = schema.value("cod_asymmetry", None,
                                                     note=f"{len(L)} left / {len(R)} right turns; 3 each needed")
            else:
                for k in ("cod_speed_loss", "cod_deficit", "cod_asymmetry"):
                    M[k] = schema.value(k, None, note=f"only {len(hard)} turns of 90 deg or more")
        else:
            why = f"{len(tns)} turns seen; the deficit needs 8"
            for k in ("cod_count_p90", "cod_speed_loss", "cod_deficit", "cod_asymmetry"):
                M[k] = schema.value(k, None, note=why)

        # volume
        dist = sum(tr.dist for tr in tracks.values())
        zones = {z: 0.0 for z, _, _ in ZONES}
        n_acc = n_dec = 0
        mech = 0.0
        run_rows = []
        for hname, tr in tracks.items():
            dt = 1.0 / FPS
            for z, lo, hi in ZONES:
                m = ~np.isnan(tr.v) & (tr.v >= lo) & (tr.v < hi)
                zones[z] += float(np.sum(tr.v[m]) * dt)
            for s, e in tr.seg:
                t, v, a = tr.t[s:e], tr.v[s:e], tr.a[s:e]
                n_acc += len(efforts(t, a, ACC_EV, True, v=v, min_dv=1.0))
                n_dec += len(efforts(t, a, DEC_EV, False, v=v, min_dv=1.0))
                mech += float(np.nansum(np.abs(a)) * dt)
                for i0, i1 in efforts(t, v, HSR, True, hold=0.8):
                    j0 = i0
                    while j0 > s - s and j0 > 0 and not np.isnan(v[j0 - 1]) and v[j0 - 1] > 2.0:
                        j0 -= 1
                    run_rows.append({
                        "half": hname, "t0": round(float(t[j0]), 2), "t1": round(float(t[i1 - 1]), 2),
                        "v_peak": round(float(np.nanmax(v[i0:i1])), 2),
                        "dist_m": round(float(np.nansum(v[j0:i1]) * dt), 1),
                        "x0": round(float(tr.xy[s + j0, 0]), 1), "y0": round(float(tr.xy[s + j0, 1]), 1),
                        "x1": round(float(tr.xy[s + i1 - 1, 0]), 1), "y1": round(float(tr.xy[s + i1 - 1, 1]), 1),
                    })
        run_rows.sort(key=lambda r: -r["v_peak"])
        if obs_s >= 300:
            k90 = 90.0 / minutes
            M["distance_p90"] = schema.value("distance_p90", dist * k90)
            M["hsr_p90"] = schema.value("hsr_p90", (zones["hsr"] + zones["sprint"]) * k90)
            M["sprint_p90"] = schema.value("sprint_p90", zones["sprint"] * k90)
            why_acc2 = ("withheld: the acceleration channel's measured noise floor "
                        "(3.7 m/s^2 RMS at standstill) exceeds the effort threshold")
            M["accel_p90"] = schema.value("accel_p90", None, note=why_acc2)
            M["decel_p90"] = schema.value("decel_p90", None, note=why_acc2)
            M["mech_load_p90"] = schema.value(
                "mech_load_p90", None,
                note="withheld: the integral of |a| is dominated by quantisation noise on this tracker")
        else:
            why = f"{minutes:.1f} min observed; per-90 rates need 5"
            for k in ("distance_p90", "hsr_p90", "sprint_p90", "accel_p90", "decel_p90", "mech_load_p90"):
                M[k] = schema.value(k, None, note=why)

        # spatial
        sp = spatial_block(halves, q)
        if sp and sp["obs_s"] >= 60:
            M["nn_dist_mean"] = schema.value("nn_dist_mean", sp["nn_dist_mean"])
            M["approach_speed_p95"] = schema.value("approach_speed_p95", sp["approach_speed_p95"])
            if obs_s >= 300:
                M["space_gain_p90"] = schema.value("space_gain_p90", sp["space_gain_m"] * 90 / minutes)
            else:
                M["space_gain_p90"] = schema.value("space_gain_p90", None, note="per-90 rates need 5 min")
            M["teammate_spread"] = schema.value("teammate_spread", sp["teammate_spread"])
        else:
            why = "too few shared frames with a positioned opponent"
            for k in ("nn_dist_mean", "approach_speed_p95", "space_gain_p90", "teammate_spread"):
                M[k] = schema.value(k, None, note=why)

        # pitch area (90 % confidence ellipse), attack-normalised heat + mean position
        heat = np.zeros((HEAT_NY, HEAT_NX))
        pts_norm = []
        for hname, tr in tracks.items():
            sgn = halves[hname]["attack"].get(halves[hname]["team_of"][q], 1.0)
            xy = tr.xy.copy()
            if sgn < 0:
                xy = PITCH - xy
            pts_norm.append(xy)
        pts = np.vstack(pts_norm)
        cov = np.cov(pts.T)
        M["pitch_area"] = schema.value("pitch_area", float(np.pi * 4.605 * np.sqrt(max(np.linalg.det(cov), 0))))
        gx = np.clip((pts[:, 0] / PITCH[0] * HEAT_NX).astype(int), 0, HEAT_NX - 1)
        gy = np.clip((pts[:, 1] / PITCH[1] * HEAT_NY).astype(int), 0, HEAT_NY - 1)
        np.add.at(heat, (gy, gx), 1)
        heat = heat / heat.max()
        avg = pts.mean(axis=0)

        # per-second speed series for the profile sparkline
        series = {}
        for hname, tr in tracks.items():
            sec = (tr.t - tr.t[0]).astype(int)
            vv = np.where(np.isnan(tr.v), 0, tr.v)
            out = np.zeros(sec.max() + 1)
            cnt = np.zeros(sec.max() + 1)
            np.add.at(out, sec, vv)
            np.add.at(cnt, sec, ~np.isnan(tr.v))
            with np.errstate(invalid="ignore"):
                series[hname] = [round(float(x), 2) for x in np.where(cnt > 12, out / np.maximum(cnt, 1), 0)]

        bands = {k: schema.band(k, M[k]["v"]) for k in M if schema.band(k, M[k].get("v")) is not None}
        obj = {
            "pid": pid_s, "halves_observed": halves_obs, "minutes_by_half": minutes_by_half,
            "metrics": M, "bands": bands,
            "zones_m": {z: round(v, 1) for z, v in zones.items()},
            "heat": [[round(float(heat[y, x]), 3) for x in range(HEAT_NX)] for y in range(HEAT_NY)],
            "avg_pos": [round(float(avg[0]), 1), round(float(avg[1]), 1)],
            "top_runs": run_rows[:12],
            "speed_series": series,
            "source": "Bepro tracker positions (dataset ground truth), pitch metres at 25 fps",
        }
        with open(OUT / f"{pid_s}.json", "w") as fh:
            json.dump(obj, fh, indent=1)
        pub = sum(1 for m in M.values() if m.get("v") is not None)
        rej = sum(1 for m in M.values() if "rejected" in m)
        log[pid_s] = {"minutes": round(minutes, 1), "published": pub, "null": len(M) - pub, "rejected": rej,
                      "runs": len(run_rows), "name": info.get("name")}
        print(f"{pid_s} {info.get('name', '?'):24s} {minutes:5.1f} min  {pub:2d} published  {rej} rejected")

    with open(OUT / "_build.json", "w") as fh:
        json.dump(log, fh, indent=1)
    print(f"\n{len(log)} players written to {OUT}")


if __name__ == "__main__":
    main()
