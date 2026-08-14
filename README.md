# KINESIS ALPHA · Performance Lab

Match video in — measured players, a priced book, and a personalised training
block out.

![The squad](docs/img/squad.png) This repo is the **performance-lab half of KINESIS ALPHA**, split
out so it can be developed on its own; the match simulator lives in
[kinesis-alpha](https://github.com/lahpm092/kinesis-alpha) and the two rejoin
later.

It ships **fully processed**: one complete SoccerTrack v2 match (University of
Tsukuba B v C1, both halves) already run through the whole chain, so the first
thing you see is the finished product — 45 real players with full-match
kinematics, technical events, public records, segmentation portraits,
skeleton biomechanics, an asset ranking, and a pre-generated HPX training
block each.

## See it (no dependencies beyond python3)

```bash
git clone https://github.com/lahpm092/kinesis-alpha-performance-lab
cd kinesis-alpha-performance-lab
./klab serve          # opens http://127.0.0.1:8340
```

Six views:

| view | what it is |
|---|---|
| **The match** | teams, mean-position pitch, the numbers of the night, and what this tracker cannot see |
| **The squad** | 45 player cards — portraits are SAM 3 cutouts of the footage itself |
| a profile | speed / volume / COD / space / technical panels, heatmap, sparkline, **3D skeleton strips (SAM 3D Body)**, shirt-number verification, archived roster photo, open-API record, public record with source URLs, price, priorities — and the ledger of absences |
| **The book** | every player priced as a developable asset; the assumptions are sliders and the book reprices live |
| **The lab** | a 12-week block per player from cited protocols; instruments the lab lacks show **blocked, with the price** — the plan doubles as the capital case |
| **The pipeline** | bring your own match, and watch the shipped one end to end: full-pitch tracker replay, SAM 3 masks + pose on the footage, interactive 3D skeletons |

## The skeleton stack

Joint angles are measured by **SAM 3D Body** (Meta's MHR rig, monocular 3D
per frame): angles live in 3D instead of the image plane, the ground plane is
RANSAC-fitted through the heel/toe cloud so trunk lean references the actual
pitch, and **RTMPose-x runs on the same windows as a cross-model check** —
where both models measured, the profile shows both numbers side by side.
Angular velocities remain floor estimates at 25 fps and are withheld
entirely on 12.5 fps proxy windows; monocular depth is model-inferred and
every metric's note says so.

Identity has more legs than the team sheet and trajectory verification:
**the shirt number is OCR-read off the player's back** in every verified
frame and checked against the sheet, and every biomech/portrait window is
**kit-audited** against the side's colours. Reads are evidence, never a
rename — one Bepro tracker identity swap (a body tracked as #13 wearing a
legible #40 through an aerial duel) was caught exactly this way, five more
windows failed the kit audit, and all of that media is withheld with its
reason on the profile rather than shipped wrong. `docs/RESULTS.md` tells
the full story.

![A profile](docs/img/profile.png)
![The book](docs/img/book.png)

## The honesty law

Every number is `{v, u, p}` — value, unit, provenance (`measured` /
`derived` / `modelled`). A metric the footage cannot support is **null with
the reason**, never estimated, never silently dropped. Values outside human
plausibility are withheld with the raw figure kept under `rejected`. This
match's tracker quantises position to ~1 m at 25 fps, so the entire
peak-acceleration family is withheld — its measured noise floor (3.7 m/s² RMS
at standstill) exceeds the effort thresholds themselves. The UI shows that
reasoning on every profile; `tests/selftest.py` (3,800+ checks) enforces it.

Identity: names come only from the dataset's Bepro team sheet, bodies are
matched by projected-trajectory verification (median error and detector
agreement shown per profile) and cross-checked against OCR shirt-number
reads, public-record facts each carry a source URL, archived roster photos
are matched by the printed name beside them, and there is **no face
recognition anywhere**.

## Rebuild it yourself

The store is committed, so this is optional. You need a Python env with
`numpy scipy torch torchvision opencv-python rtmlib onnxruntime transformers`
(see `requirements.txt`), ffmpeg, and the SoccerTrack v2 match files
(`scripts/fetch_footage.sh` streams the panoramas through a local range proxy;
the tracker/event files come with the dataset).

```bash
./klab build     # roster → events → kinematics → profiles → finance → training
./klab media     # scenes → windows → shirt OCR → SAM 3 portraits → RTMPose + SAM 3D Body biomech → showcase
./klab selftest
```

The pipeline view's showcase artifacts — the 1 Hz tracker replay, the
mask/skeleton scene overlays, and the cleaned 3D skeleton windows — are
precomputed by `pipeline/build_showcase.py` in the media stage and committed
under `store/media/showcase/`.

![The pipeline](docs/img/pipeline.png)

The SAM 3D Body checkpoint (`model.ckpt` + `assets/mhr_model.pt`,
[facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3),
SAM License) and the [sam-3d-body](https://github.com/facebookresearch/sam-3d-body)
inference code are needed only for the media stage; paths are set at the top
of `pipeline/build_biomech3d.py`. On Apple Silicon the model runs on MPS with
the MHR rig on CPU (the rig's torchscript needs float64).

`docs/STORE.md` is the artifact contract; `pipeline/*.py` are one stage each
and restartable.

## Bring your own match

The pipeline view accepts a video (mp4 / mov / mkv) by drag-and-drop. It
lands in `work/uploads/` and stays on this machine; the store is written
only by pipeline stages. Processing needs the same ML env and checkpoints
as the media stage:

```bash
./klab process work/uploads/<id>/<file>   # the exact command is printed by the upload
```

The lane runs person detection and tracking, per-frame box-prompted SAM 3
segmentation, a per-player crop, SAM 3D Body per frame, and the shared
skeleton cleaner
(`pipeline/skelclean.py`: confidence gate, bone-length gate, jump gate,
gaps ≤ 3 frames interpolated — longer stays absent, never invented). It
writes `store/uploads/<id>/`: a `result.json`, one cleaned 3D skeleton
file per track in the same schema the showcase viewer reads, and a
mask-and-skeleton `overlay.mp4`. Its notes say what your footage cannot
support: no identities, no tracker ground truth, and monocular depth is
model-inferred.

## Data & attribution

- **SoccerTrack v2** (Bepro), match 117092 — panoramas, tracker positions,
  team sheet and event log. **CC BY 4.0.**
- Players are real students of the University of Tsukuba football club
  (筑波大学蹴球部). Public-record panels cite archived official rosters and
  club pages; two ambiguous identities are recorded as *not found* rather
  than guessed.
- Training protocols and equipment: the HPX Performance Lab menu
  (`lab/knowledge/`), every protocol with its citation.
- No raw unprocessed video ships in this repo. Portraits, skeleton strips
  and the short mask/skeleton overlay clips under `store/media/` are derived
  artifacts of the CC BY 4.0 footage (SoccerTrack v2 / Bepro), attributed
  above.

## Repo layout

```
klab                 entry point: serve / build / media / process / selftest
web/                 the UI — no build step, vanilla ES modules
lab/                 schema (the metric catalogue), finance, training, server
lab/knowledge/       HPX equipment menu + cited protocol library
pipeline/            one file per stage, restartable, artifact-in/artifact-out
store/               the processed match (what the UI reads)
docs/STORE.md        the artifact contract
tests/selftest.py    the contract, enforced
```
