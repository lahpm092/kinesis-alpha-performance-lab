# Store contract

Every numeric artifact is one JSON file; `store/media/` holds the derived
images and clips those files point at. Every published number is `{v, u, p}` —
value, unit, provenance (`measured` / `derived` / `modelled`) — with optional
`n` (note / null-reason) and `rejected` (raw value withheld by plausibility
limits). A metric the data cannot support is **null with the reason**, never
estimated, never silently omitted. See `lab/schema.py`.

Source dataset: SoccerTrack v2 match 117092 (Bepro), CC BY 4.0.
University of Tsukuba B (team 9834, home) vs C1 (team 30798, away).
All raw inputs live outside the repo (see `scripts/fetch_footage.sh`); the
store ships processed artifacts only.

## Files

### `store/match.json`
Match metadata: teams, dataset + license, per-half video source (Drive id,
duration, size, fps), tracker frame ranges, and the measured tracker→video
alignment `{delta_s, method, err_px}` per half.

### `store/roster.json`
`pid` (string) → `{name, name_ja, shirt, position, team, side}`. Provenance:
the Bepro team sheet shipped with the dataset. Names are never model-read.

### `store/build/kinematics/<pid>.json`
Physical block from the 25 fps tracker positions (pitch metres, absolute):
- `pid`, `halves_observed`, `minutes_by_half`
- `metrics`: catalogue keys → `{v,u,p,n?,rejected?}` (speed / accel / decel /
  cod / load / spatial groups)
- `bands`: key → `low|mid|high` vs the population reference
- `heat`: 24×16 row-major grid of occupancy weights, attacking left→right
  normalised (both halves pooled)
- `avg_pos`: `[x, y]` metres in the same normalised frame
- `top_runs`: up to 12 `{half, t0, t1, v_peak, dist_m, x0, y0, x1, y1}`
  (match-clock seconds; used for crop windows and the profile sparkline)
- `speed_series`: per-second median speed, `{half: [...]}`
- `zones_m`: distance by speed zone `{walk, jog, run, hsr, sprint}`

### `store/build/events/<pid>.json`
Technical counts from the dataset event log (`player_nodes.csv`):
`{passes: {attempted, completed, pct, forward, backward, long, medium, short},
receives, intercepts, clearances?, shots?, other: {raw event type → count}}`
each leaf `{v,u,p}` with `p: "measured"` (dataset annotation).

### `store/build/scenes/<name>.json`
One file per extracted scene clip (`work/windows/<name>.mp4`, not shipped):
`{name, vt0, fps?, t0?, players}`. `vt0` is the clip's start on the half's
video clock (match clock = `vt0 + delta`, the per-window alignment below).
`players` maps every candidate `pid` seen by the tracker in the clip to its
trajectory-verification result `{median_err_px, hit_rate, verified,
n_boxes}` — `verified: false` rows are kept: the failure is data.

### `store/build/windows/<pid>.json`
`{pid, windows: [...]}` — the crop windows every media stage downstream
(portraits, OCR, biomech, showcase overlays) draws boxes from. Each window:
- `half, k, kind, fps, clip, rect, vt0, frames, delta`
- `run`: `{half, t0, t1, v_peak}` — the top-run that motivated the window
- `median_err_px, hit_rate, n_checked, verified` — projected-trajectory
  verification against the tracker
- `boxes`: `[{i, box: [x0, y0, x1, y1], err, score}]`, per clip frame `i`
  in clip pixel space, present only when `verified` is true
`rect` is the clip's crop of the source panorama; boxes are already in clip
space. Match clock of clip frame `f` = `vt0 + delta + f/fps`.

### `store/build/biomech/<pid>.json`
From RTMPose-x halpe26 on trajectory-verified native crop windows:
- `windows`: `[{half, t0, t1, n_poses, mean_score}]`
- `metrics`: gait/posture/joint catalogue keys → `{v,u,p,n?}`
- `strips`: `{t, kneeL, kneeR, hipL, hipR, trunk, omega_kneeL, omega_kneeR}`
  downsampled for the profile page chart
- absent players: file exists with `windows: []` and every metric null with
  the reason (`not on camera in a processed window`).

### `store/build/biomech3d/<pid>.json`
From SAM 3D Body (Meta MHR rig) on the same trajectory-verified windows —
the preferred skeleton source; the RTMPose pass above is kept as the
cross-model check:
- `windows`: `[{half, t0, t1, n_poses, clip, v_peak}]`
- `metrics`: same catalogue keys, measured on the 3D skeleton; on 12.5 fps
  proxy windows the angular-velocity metrics stay null with the reason
- `strips`: same shape as the 2D pass (the UI is source-agnostic)
- `ground_plane`: `{n, p0, inlier_frac, tilt_vs_camera_deg}` RANSAC fit
  through the heel/toe cloud, or null — trunk lean and plant-shin angle are
  referenced to it when credible
- `compare_2d`: `{metric: {sam3d, rtmpose_2d}}` where both models measured
  the same window

### `store/build/numbers/<pid>.json`
EasyOCR digit reads of the torso crop of every verified box, checked against
the team sheet: `{team_sheet, verdict: confirmed|illegible|inconclusive|
mismatch, frames_checked, n_digit_reads, sheet_reads, rival?, window_flags:
[{clip, rival, n}], reads: [...]}`. A `window_flags` entry quarantines that
window from portraits and biomech — reads are evidence, never a rename.

### `store/build/photos/roster_photos.json`
Archived official-roster photos, matched by the printed name beside the
photo (never by face): `{pid: {photo_url (web.archive.org), page_url,
matched_by, content_type} | {not_found, why}}`. The UI hotlinks the archive;
the repo does not redistribute the images.

### `store/build/public/api_enrichment.json`
Free-API sweep (Transfermarkt ceapi, Wikidata SPARQL, Wikipedia REST,
J.League site): `{apis_tested: [...], players: {pid: {api, matched_name,
confidence_reason, source_urls, facts} | {not_found, queried}}}`. Acceptance
requires exact-kanji name + consistent club context.

### `store/build/public/<pid>.json`
Public-record lookup by name + team (never by face):
`{query, found, sources: [{kind, url, title}], summary, image?: {url,
license, attribution}, method}`. `found: false` files still exist — the
absence is data.

### `store/players/<pid>.json`
The merged profile the UI reads. Identity + portrait + all metric groups +
events + heat + runs + strips + public summary + `confidence {level, why,
minutes}`. `portrait` is a repo-relative path or null with reason.

### `store/players/index.json`
`[{id, display, name, shirt, position, team, side, minutes, v_max, portrait,
value_eur?}]` — one row per profile for the roster grid, sorted by minutes.

### `store/valuation.json`
The priced book (s08): assumptions (all `modelled`, every one a control),
per-player `{value_eur, index, risk, factors, coverage, confidence}`,
ranked; plus `lab_capex` from `lab/knowledge/hpx_lab.json`.

### `store/training.json`
Pre-generated 12-week blocks (s09): per player `qualities`, `priorities`,
`protocols` (selected + blocked-with-capex), `week` (MD±), `targets`,
`cost`, `uplift`. Grounded in `lab/knowledge/protocols.json`, which cites
its sources.

### `store/catalogue.json`
`{metrics: [...], groups: {...}, provenance: {...}}` — the schema snapshot
the UI renders labels/units/limits/references from.

### `store/media/showcase/`
The pipeline view's precomputed showcase (`pipeline/build_showcase.py`,
media stage). Every number here is measured or model-derived from the
shipped match; nothing is invented for the animation.

- `positions_1st.json`, `positions_2nd.json` — the full-match tracker replay
  at 1 Hz: `{half, hz: 1, t0, n, pitch: [105, 68],
  players: {pid: [[x_dm, y_dm] | null, ...]}, ball: [[x_dm, y_dm] | null, ...],
  source}`. Decimetre integers in pitch metres × 10; arrays are aligned to
  match clock `t = t0 + i` seconds, each sample the tracker frame nearest
  that second; `null` where the tracker did not observe. The build asserts
  each pid's mean position against its kinematics `avg_pos` before writing.
- `scenes.json` + `scene_<name>.mp4` — mask/skeleton overlay clips rendered
  from the scene footage: `{scenes: [{name, half, fps, t0, dur_s, video,
  wh, players: [{pid, shirt, side, name, n_boxes, median_err_px, hit_rate}],
  clean, n_frames}], notes}`. `t0` is match clock; `players` lists only
  trajectory-verified identities, and the overlay draws masks and skeletons
  only on those — unverified bodies stay untouched. `clean` is the
  aggregated 2D cleaning report; joints the cleaner removed are absent in
  the render, not guessed.
- `skel3d/index.json` — `[{pid, k, name, shirt, side, half, seconds,
  v_peak, file}]`, one row per published 3D window; only kit-audit-surviving
  players appear.
- `skel3d/<pid>_<k>.json` — the cleaned 3D skeleton the interactive viewer
  plays: `{pid, k, half, fps, t0_clip, n, names, bones,
  frames: [[[x_mm, y_mm, z_mm] × J] | null, ...], ground: {n, p0,
  inlier_frac} | null, clean, source}`. Millimetre integers,
  root(pelvis)-centred per frame; `null` frames are the cleaner's
  withheld stretches; depth is model-inferred (SAM 3D Body, monocular)
  and `source` says so.

### `store/uploads/`
Bring-your-own-footage results (`./klab process`; uploads themselves stage
in `work/uploads/`, outside the store). Exists only after a video has been
processed on this machine.

- `index.json` — `[{id, processed_at, n_tracks}]`.
- `<id>/result.json` — `{id, source: {name, bytes, duration_s, wh, fps},
  n_tracks, tracks: [{k, frames, seconds, mask_px_mean, skel3d, crop,
  clean}], notes}`. `skel3d` is the store-relative path of the track's
  skeleton file; `crop` is a `work/` path and is not served; `notes` carry
  the honest caveats — no identities, no tracker ground truth, monocular
  depth is model-inferred.
- `<id>/skel3d/track<k>.json` — same schema as
  `store/media/showcase/skel3d/*.json`, so the same viewer renders both.
- `<id>/overlay.mp4` — masks + cleaned skeleton drawn on the uploaded
  footage.

## Invariants

1. No number without `{v,u,p}`. 2. No value outside its plausibility limits
(withheld with `rejected`). 3. Observation gates: `v_max` 120 s, per-90 rates
300 s, braking slope 5 efforts, COD deficit 8 turns. 4. Never differentiate
position across a tracker gap > 0.5 s. 5. Names only from the team sheet or a
cited public source. 6. Every valuation and training number that rests on an
assumption says `modelled` and shows the assumption.
