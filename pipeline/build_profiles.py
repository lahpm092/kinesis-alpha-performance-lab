"""Merge every per-player artifact into store/players/<pid>.json + index.json.

Tolerant of missing stages: a player with no verified window gets portrait null
with the reason, a player with no pose window gets biomech nulls with the
reason, a player with no public record keeps found=false - absence is data.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lab import schema  # noqa: E402

STORE = ROOT / "store"
BUILD = STORE / "build"
TEAM_LABEL = {"9834": "Tsukuba B", "30798": "Tsukuba C1"}

BIOMECH_KEYS = ["stride_freq", "stride_len", "contact_ratio", "trunk_lean_accel",
                "trunk_lean_max", "knee_flex_swing", "knee_ext_vel", "hip_ext_vel",
                "hip_rom", "knee_valgus_cod", "plant_shin_angle", "gait_asymmetry"]


def maybe(path):
    return json.load(open(path)) if path.exists() else None


def main():
    roster = json.load(open(STORE / "roster.json"))
    kit_audit = maybe(BUILD / "audit" / "kit_audit.json") or {}
    kit_failed = kit_audit.get("failed", {})
    (STORE / "players").mkdir(exist_ok=True)
    index = []
    for kf in sorted((BUILD / "kinematics").glob("4*.json")):
        pid = kf.stem
        kin = json.load(open(kf))
        r = roster.get(pid, {})
        name = r.get("name")
        if name == "Unknown":
            name = None
        name_ja = (r.get("name_ja") or "").strip() or None
        if name_ja == "Unknown":
            name_ja = None
        team_id = r.get("team")
        shirt = r.get("shirt")
        display = name or (f"{TEAM_LABEL.get(team_id, '?').split()[-1]} #{shirt}" if shirt else f"pid {pid}")

        M = dict(kin["metrics"])

        # prefer the SAM 3D Body pass; fall back to the RTMPose 2D pass
        bio3 = maybe(BUILD / "biomech3d" / f"{pid}.json")
        bio2 = maybe(BUILD / "biomech" / f"{pid}.json")
        bio = None
        if bio3 and bio3.get("strips"):
            bio = bio3
        elif bio2 and bio2.get("strips"):
            bio = bio2
        else:
            bio = bio3 or bio2
        biomech_source = bio.get("source") if bio else None
        biomech_compare = bio3.get("compare_2d") if bio3 else None
        ground_plane = bio3.get("ground_plane") if bio3 else None
        if pid in kit_failed:
            why = "withheld by the kit audit: " + kit_failed[pid]
            for k in BIOMECH_KEYS:
                M[k] = schema.value(k, None, note=why)
            strips = None
            windows = []
            bio = None
            biomech_source = None
            biomech_compare = None
            ground_plane = None
        elif bio and bio.get("metrics"):
            M.update(bio["metrics"])
            strips = bio.get("strips")
            windows = bio.get("windows", [])
        else:
            why = "no trajectory-verified pose window for this player yet"
            for k in BIOMECH_KEYS:
                M[k] = schema.value(k, None, note=why)
            strips = None
            windows = []

        wins = maybe(BUILD / "windows" / f"{pid}.json")
        portrait = None
        portrait_why = "no camera window passed trajectory verification"
        num_pre = maybe(BUILD / "numbers" / f"{pid}.json")
        if num_pre and num_pre.get("window_flags"):
            portrait_why = ("the trajectory-verified window failed the shirt-number "
                            "identity check (a different number is legible on the back) "
                            "and is quarantined")
        if pid in kit_failed:
            portrait_why = "withheld by the kit audit: " + kit_failed[pid]
        pfile = STORE / "media" / "portraits" / f"{pid}.png"
        if pfile.exists():
            portrait = f"media/portraits/{pid}.png"
            portrait_why = None
        verification = None
        if wins:
            ver = [w for w in wins.get("windows", []) if w.get("verified")]
            if ver:
                best = min(ver, key=lambda w: w.get("median_err_px", 999))
                verification = {"windows": len(ver), "median_err_px": best["median_err_px"],
                                "hit_rate": best["hit_rate"], "delta_s": best["delta"]}

        ev = maybe(BUILD / "events" / f"{pid}.json")
        pub = maybe(BUILD / "public" / f"{pid}.json")

        # shirt-number OCR evidence (never renames; evidence only)
        num = maybe(BUILD / "numbers" / f"{pid}.json")
        shirt_check = None
        if num:
            shirt_check = {"verdict": num["verdict"], "sheet_reads": num["sheet_reads"],
                           "digit_reads": num["n_digit_reads"],
                           "frames_checked": num["frames_checked"],
                           "rival": num.get("rival")}

        # archived roster photo (matched by printed name text, never by face)
        photos = maybe(BUILD / "photos" / "roster_photos.json") or {}
        ph = photos.get(pid)
        photo = None
        if ph and ph.get("photo_url"):
            photo = {"url": ph["photo_url"], "page_url": ph.get("page_url"),
                     "matched_by": ph.get("matched_by"),
                     "source": "official club roster (tsukubashukyu.com), Wayback snapshot"}

        # free analytics-API record
        apis = maybe(BUILD / "public" / "api_enrichment.json") or {}
        api_rec = apis.get("players", {}).get(pid) if isinstance(apis, dict) else None
        if api_rec and api_rec.get("not_found"):
            api_rec = {"not_found": True, "queried": api_rec.get("queried")}

        bands = {k: schema.band(k, m.get("v")) for k, m in M.items()}
        bands = {k: b for k, b in bands.items() if b}

        minutes = M["obs_minutes"]["v"] or 0
        conf = ("high" if minutes >= 60 else "medium" if minutes >= 30 else "low")
        published = sum(1 for m in M.values() if m.get("v") is not None)

        prof = {
            "id": pid, "pid": pid, "display": display, "name": name, "name_ja": name_ja,
            "shirt": shirt, "position": r.get("position") or None,
            "team": {"id": team_id, "label": TEAM_LABEL.get(team_id, "?")},
            "side": r.get("side"),
            "portrait": portrait, "portrait_why": portrait_why,
            "identity": {
                "method": "Bepro team sheet shipped with the dataset",
                "name_source": "team sheet" if name else None,
                "note": None if name else "this substitute is not on the published team sheet; known only by shirt number",
                "verification": verification,
                "shirt_check": shirt_check,
                "kit_audit": ("failed: " + kit_failed[pid]) if pid in kit_failed else None,
            },
            "photo": photo,
            "observed_minutes": minutes,
            "minutes_by_half": kin["minutes_by_half"],
            "halves_observed": kin["halves_observed"],
            "metrics": M, "bands": bands,
            "zones_m": kin["zones_m"], "heat": kin["heat"], "avg_pos": kin["avg_pos"],
            "top_runs": kin["top_runs"], "speed_series": kin["speed_series"],
            "events": ev, "public": pub, "analytics_api": api_rec,
            "biomech_strips": strips, "pose_windows": windows,
            "biomech_source": biomech_source, "biomech_compare": biomech_compare,
            "ground_plane": ground_plane,
            "confidence": {"level": conf, "minutes": minutes,
                           "why": f"{minutes:.0f} min of one match; ceilings pool upward with more footage"},
            "coverage": {"published": published, "total": len(M)},
        }
        json.dump(prof, open(STORE / "players" / f"{pid}.json", "w"), indent=1, ensure_ascii=False)
        index.append({
            "id": pid, "display": display, "name": name, "name_ja": name_ja, "shirt": shirt,
            "position": r.get("position") or None, "team": team_id,
            "team_label": TEAM_LABEL.get(team_id, "?"),
            "minutes": round(minutes, 1),
            "v_max": (M["v_max"]["v"]), "distance_p90": M["distance_p90"]["v"],
            "portrait": portrait, "published": published,
            "photo": photo["url"] if photo else None,
        })
    index.sort(key=lambda r: -r["minutes"])
    json.dump(index, open(STORE / "players" / "index.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"metrics": schema.catalogue_json(), "groups": schema.GROUP_LABELS,
               "provenance": schema.PROVENANCE_MEANING},
              open(STORE / "catalogue.json", "w"), indent=1)
    print(f"{len(index)} profiles -> store/players/")


if __name__ == "__main__":
    main()
