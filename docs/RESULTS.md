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

## Store coverage (tests/selftest.py)

3,816 checks, 0 failures at last run: 670 published values, 1,130
withheld-with-reason, 2 rejected by plausibility limits. 45 profiles; 41
named from the team sheet; 39 public records found (2 ambiguous, recorded as
not-found); era pinned to the 2023 season by roster cross-checks.

## Footage economics

The Drive-hosted panoramas throttle hard after ~1 GB of range traffic
(adaptive chunking collapses 4 MB → 64 KB); the HF mirror is login-gated;
the "mirror" Drive folder holds the same file ids. Hence the scene-batched
extraction design (one near-side band crop serves 6–12 players) and the local
fallbacks (`biomech_alt.mkv` native 28 s; `master_2nd.mkv` 3200 px 198 s).
