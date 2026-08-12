# Measured results — match 117092

What the pipeline measured about its own inputs, so every design decision in
the store traces to a number.

## Tracker ↔ video alignment

- 1st half: `match_t = video_t + 10.9 s`, **no axis flips**. Fitted by
  person-detector trajectory match over two independent sprints
  (pids 467324, 467250), median trajectory error 131 px at the optimum;
  cross-checked coarsely over 13 probe frames (best hypothesis "no flip" at
  every rank). Every extraction window then re-fits the offset locally
  (±3 s) and its residual is published per profile.
- 2nd half: prior −84 s from the file's pre-kickoff lead-in; refined per
  window (±8 s scan) because the global fit was cut short by Drive quota.

## Speed validation

Our filtered-position speeds vs the vendor's own smoothed channel, per player
(1st half): agreement within **±0.1 m/s** on v_max for every player checked;
half-distance integrals agree to a few percent. Published ceilings are what
this match contains: fastest player 7.46 m/s (26.8 km/h) — university
football, not a calibration error.

## The acceleration verdict

Tracker positions are quantised to roughly 1 m at 25 fps. The acceleration
channel's noise floor, measured on the squad's near-stationary spells
(v < 1 m/s), is **3.7 m/s² RMS — above the 2.0/2.5 m/s² effort thresholds
themselves.** Every estimator tried (filtered derivative at 0.6–2 Hz cutoffs,
effort-mean, integrative Δv/Δt over ≥1.5 m/s rises, vendor-channel
derivative, in-situ A–S envelope) put the squad's peak acceleration 30–70 %
above the human plausibility ceiling. Conclusion shipped in the store: the
whole `a_peak / d_peak / τ / F0 / V0 / Pmax / d_capacity / d_deficit /
accel_p90 / decel_p90 / mech_load` family is **withheld with that reason** on
all 45 profiles. Turn detection survives because it is integrative (mean
velocity vectors over 0.4 s windows + a ≥1.5 m path-deviation check that
quantisation cannot fake): 28–365 turns/90, median 219, inside the published
reference band.

## The skeleton upgrade (SAM 3D Body)

SAM 3D Body (dinov3 checkpoint) regresses the full MHR rig per frame on the
trajectory-verified windows, on Apple Silicon MPS at **~1.0 s/frame** with
the rig's float64 torchscript running on CPU. Coverage: 22 of 24 window
players reconstructed (2 refused with fewer than 40 usable frames), of which
**17 survive the kit audit below and publish**; most carry a credible RANSAC
ground plane through the heel/toe cloud (camera tilt ~12°, consistent with
an elevated panorama rig). On 12.5 fps proxy windows the angular-velocity
metrics are withheld outright.

The RTMPose 2D pass runs on the same windows as the cross-model check, and
the aggregate comparison tells exactly the story 3D reconstruction should:
**stride cadence agrees to a median 0.2 Hz** (the two models see the same
legs move), while **2D knee flexion reads a median 32° higher than 3D**
across 7 players — the systematic projection inflation you get measuring a
3D joint on the image plane, now measured instead of suspected. Hip ROM
differs by +8°, trunk lean by +6°. The ground plane unlocks two metrics 2D
could not honestly measure: gravity-referenced trunk lean and shin angle at
foot plant.

## The shirt-number cross-check

EasyOCR reads digit candidates off the torso crop of every verified box
(Apple Vision read zero digits on this footage — night lighting, small
print). Reads are evidence, never a rename: a read counts only if its
geometry sits centrally in the torso crop, a rival only if it is a number
someone actually wears, and single digits contained in a two-digit sheet
number count as partial reads of it. Outcome across 24 players with
windows: 1 confirmed outright (#15, six exact reads), 4 inconclusive,
18 illegible (backs rarely face the camera legibly in the available
windows), and **1 mismatch that caught a real Bepro tracker identity swap**
— the body tracked as #13 wears a high-confidence legible #40 through an
aerial-duel window. Those windows are quarantined from portraits and
biomechanics, and the profile carries the flag. Portrait frames now obey
OCR evidence: frames that read a different rostered number (±12 frames)
are rejected, frames that read the sheet number outrank everything —
which is how #15's portrait became his own legible back.

## The kit audit

The six exact "#15" reads fixed the kit ground truth (away C1 white, home
B blue, GKs distinct), which made a second audit possible: the boxes each
biomech/portrait window actually analysed, checked against the expected kit
in normally-exposed frames. **Five players failed** — their tracked boxes
show the other side's kit — and every derived artifact from those windows
(3D and 2D biomech, portraits) is withheld with the audit's reason on the
profile; the vendor tracker metrics stand on their own provenance. The
lesson is now part of the method: trajectory verification at 70 px licenses
a body, not an identity — the number on the back and the kit on the body
are the second and third factors, and absence of any factor is published,
not papered over. Coverage after the audit: 17 players with 3D biomech,
15 with footage portraits.

## Identity enrichment without faces

- **Archived roster photos**: 54 of 60 players matched on the club's
  archived official roster pages (2023 + 2025 Wayback snapshots) by the
  printed kanji/phonetic name beside each photo; hotlinked with citation,
  never redistributed. The 6 unmatched are the unnamed substitutes — face
  matching would identify them and is refused by design.
- **Open analytics APIs**: Transfermarkt's site + ceapi JSON (the club
  "Tsukuba Univ." id 10711), Wikidata SPARQL, Wikipedia REST and the
  J.League site produced 16 verified records (exact-kanji + club context),
  including four players who turned professional. TheSportsDB returned only
  same-name strangers — all rejected; Sofascore is bot-walled. 44 players
  honestly not found: university squads live below the analytics APIs'
  waterline, and the store says so per player.

## Store coverage (tests/selftest.py)

Re-run after the SAM 3D / OCR / photo / API integration — see the selftest
output in CI for the current counts; every new block is under the same
{v,u,p} + null-with-reason contract. 45 profiles; 41 named from the team
sheet; 39 public records found (2 ambiguous, recorded as not-found); era
pinned to the 2023 season by roster cross-checks.

## Footage economics

The Drive-hosted panoramas throttle hard after ~1 GB of range traffic
(adaptive chunking collapses 4 MB → 64 KB); the HF mirror is login-gated;
the "mirror" Drive folder holds the same file ids. Hence the scene-batched
extraction design (one near-side band crop serves 6–12 players) and the local
fallbacks (`biomech_alt.mkv` native 28 s; `master_2nd.mkv` 3200 px 198 s).

Measured again a day later: the quota resets to roughly **1.6 GB per day per
IP**, then re-locks (64 MB ranges flow at 6.5 MB/s for ~4 minutes, after
which even 64 KB ranges return the consent page). `pipeline/
build_windows_full.py` is written for the day the full halves land on disk:
it cuts targeted per-player windows (fastest runs, moving-away segments for
shirt OCR, biggest-on-screen for portraits) straight from the local files —
`./klab media` picks it up automatically.
