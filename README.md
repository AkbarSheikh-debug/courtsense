# CourtSense — single-camera padel analytics

One fixed camera → calibrated 3D court → 4 tracked players with world-space speed/distance →
ball 2D track → events (hit / bounce / glass / net) → **physics-fitted 3D ball** → 3D bodies →
rallies, padel point rules & score → shot types → analytics → web app (video overlays, live player
cards, heatmaps, Shot DNA, match flow, head-to-head, **interactive 3D replay**, clip search & reels,
one-click corrections) and an annotated MP4.

<p align="center"><img src="docs/demo.gif" alt="CourtSense features: live player silhouettes, floor rings and 3D ball arcs over the match video with a live dashboard, an orbitable 3D rally replay, and Showtime mode with player intro, slow-motion shot calls, score bug and point card" width="720"><br>
<sub>Live overlays and 3D ball flight · live dashboard · 3D replay · Showtime presentation mode.
Demo footage: PadelTracker100 (CC BY 4.0).</sub></p>

Design and accuracy targets: [PLAN.md](PLAN.md). Label spec for own data: [docs/LABEL_SPEC.md](docs/LABEL_SPEC.md).

## Quick start with Docker (recommended)

The image contains the code, all dependencies and the model weights. You need Docker and, for GPU speed,
an NVIDIA GPU with a recent driver (on Windows: Docker Desktop with the WSL 2 backend).

```bash
docker pull akbardebug/courtsense:latest
docker run --gpus all -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" -v "$PWD/data:/app/data" akbardebug/courtsense
# open http://localhost:8000 and drop a match video onto the page
```

Analyse a video from the command line instead (put it in `./data` first):

```bash
docker run --gpus all -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" akbardebug/courtsense     run /app/data/match.mp4 --out /app/artifacts/match --render
```

Or with Compose: `docker compose up` (builds the image from this repo if it is not pulled yet).
No NVIDIA GPU? Leave out `--gpus all`; everything runs on the CPU, only much slower.
Optional: add `-e ROBOFLOW_API_KEY=<your key>` to download the Roboflow Universe padel models on start
(they improve automatic court calibration on broadcast footage; they are not redistributed in the image).
If automatic calibration is unsure, the web app's **Calibrate** page lets you place the court points by hand.

## Local install (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python tools/fetch_weights.py                   # model weights from the GitHub release -> models/
python -m courtsense run match.mp4 --render     # full analysis -> artifacts/match/ (+ overlay.mp4)
python -m courtsense serve                      # web app on http://127.0.0.1:8000
```

Optional Roboflow models (needs `pip install -r requirements-tools.txt` and `ROBOFLOW_API_KEY` in `.env`, see
`.env.example`): `python tools/rf_fetch_models.py`.

`run` options: `--start/--end` (seconds), `--stages players,ball`, `--force ball3d`, `--court-json court.json`
(manual calibration), `--rig clubA_court2` (cache/reuse the camera of a fixed rig),
`--set pipeline.ball.backends=[roboflow]` (any config override).

Re-runs are incremental: each stage is cached by its inputs, and the expensive raw detections (players,
ball candidates) are cached separately, so changing tracker / event / 3D settings re-uses them. Only models that actually run are hashed (e.g. retraining an
unused TrackNet backend does not invalidate ball results; the silhouette model only affects the `masks` stage).
`--force <stage>` re-runs a stage and everything that depends on it.

In the web app: drop a video (or give a local path) → progress streams live → open the match.
A match opens in the **broadcast view**: the video with glowing player silhouettes (`masks` stage, YOLO11-seg;
pose-skeleton fallback), perspective floor rings with a live speed arc, ID chips, pop-up shot call-outs, the current
shot's true 3D arc (flown part solid, the rest dashed, soft ground track), net clearance, the landing target ("x m
from glass"), the ball as a comet with its height/speed, bounce ripples, floor trails, partner spacing and a click-to-
spotlight player — next to a HUD synced to the playhead: rally card (shot dots, point banner), player cards with live
crops, speed dials and sparklines, court heatmap (this rally / whole match / mini 3D), a live event feed, match flow,
shot DNA and head-to-head, all counted up to "now". **Smart slow-mo** slows down around every hit, **skip dead time**
jumps between rallies; overlay layers toggle individually. Keys: space play/pause, ←/→ frame (shift 5 s), N/P
next/previous rally; ⛶ makes the whole dashboard full screen.
The analysis tabs underneath:
- **3D replay** — neon/bloom court with limbs, comet trail, shot arcs and landing rings; broadcast, corner, top, side, far views.
- **Rallies** — a momentum strip plus one card per rally: mini court with the numbered ball chain, stroke chips (hover to
  trace), outcome confidence ring, score before → after and one-click A/B winner correction.
- **Shots & clips** — shot explorer: filter by player, stroke family and minimum speed; all matching shots drawn on a
  court (hover ↔ list), shot mix, play the selection as a reel or export an MP4 reel.
- **Events** — lane timeline of hits / bounces / glass with rally bands and a live playhead, toggle tiles, list.
- **Stats** — tiles, per-player metric bars and court zones, team won-by / lost-by and formation.
- **Export** — file tiles for every table (parquet/JSON/CSV) and a per-stage compute chart.
**Calibrate** (also offered when the auto-calibration is flagged low-confidence): a perspective locator shows where the
selected keypoint is on the court, the automatic fit's estimate is drawn as a ghost target, "load auto points" fills
everything from the automatic fit so you only drag what is off, and a magnifier loupe follows the cursor; preview the
fit (RMSE gauge, camera height) and save — everything downstream is recomputed.
**SHOWTIME** (button top-right of a match, or `#/m/<match>/show`) turns a match into a full-screen presentation for an
audience. **Highlights** gives a player intro with count-ups, then the top 3–5 rallies as a countdown, each with its own
reason (play of the clip, fastest shot, longest rally, off the glass, overhead barrage). Every rally plays with a score
bug and a shot ticker, slowing to 0.5× around big hits. A point card follows, with the finisher, stat tiles, a mini
court and an orbiting instant 3D replay. The summary shows the final points, the MVP with a photo, head-to-head duels
and clickable top moments. **Full match** plays every rally the same way. Subtle synthesised sound effects play
(whoosh, impact, stinger); the video keeps its own audio. Keys: space pause, ←/→ previous/next scene, H highlights,
M mute, F full screen, Esc exit.
**Player names:** "✎ player names" in the match title bar sets the four player names and two team names (stored in
`names.json` next to the match). They are used everywhere: chips, feed, 3D labels and Showtime. Without names the app
shows A1–B2 / TEAM A–B.
Shot speeds are shown only when the 3D fit is not pinned at the speed cap (`V_MAX`); a pinned fit is hidden, not
reported as a false ~162 km/h.
Deep links: `#/m/<match>?t=75&tab=Stats` opens a match at 75 s on a given tab. The Export tab offers
the raw tables (parquet/JSON) and spreadsheet-ready CSVs (shots, events, player tracks, 3D ball).

## Models — what runs today, what training improves

Every stage has a fallback, so the pipeline always runs end to end; a trained model is picked up
automatically as soon as its file exists (see `configs/pipeline.yaml`).

| Stage | Used now | Better model (train any time) |
|---|---|---|
| Court calibration | service-box segmentation → quads → homography → full camera + painted-line refinement. Box model: Roboflow `padel_court-k0xne` ONNX if fetched (mAP 99.5), else the own `models/court_seg.pt` (YOLO11s-seg trained on the same CC BY 4.0 dataset with `training/train_court_seg.py`, mask mAP50-95 0.99; reprojection 5.1–7.9 px vs 5.4–5.6 px with the Roboflow model on three FinalM_1 clips) | `models/court_kp.pt` adds floor keypoints — the current dataset is too narrow (detects nothing on WPT broadcast) |
| Players + 2D pose | YOLO11x-pose (COCO) at native 1920 px + batched crop re-pose for far players | — |
| Ball | `models/ball_tracknet.pt` (3-frame heatmap net; dev_M1 F1 0.82 @4 px), else `models/ball_yolo.pt` (0.67), else Roboflow `padel-wpt-10videos` v11 (mAP 89.9) on native-res tiles, else motion fallback; `ball.ensemble: true` merges backends | `training/build_yolo_ball.py` + `train_yolo_ball.py` (all 15 Roboflow sets, dedup'd); `train_tracknet.py` (PadelTracker100 heatmaps) |
| Events | 2D kink candidates + ray/plane hypotheses + wrist proximity; real events chosen by the 3D fit (optimal partitioning), weak labels re-decided from the 3D contact | `models/events.pt` — `training/train_events.py` |
| 3D ball | rally-level physics least squares with per-segment spin (no training); settings under `pipeline.ball3d` (`event_penalty`, `min_label_conf`, `spin_sigma`, `workers`); hits closer than `events.merge_hits_s` (0.4 s) are one contact | — |
| 3D bodies | billboard lift (built in) | SAM 3D Body service: `pipeline.pose3d.backend=sam3d` |
| Shots | rules on 3D contact height / speed / volley / glass / side, then swing-pose models: `overhead.pt` (overhead vs ground, CV 95 %) and `side.pt` (forehand vs backhand, CV 89 %) read the hitter's arm joints over the 21 frames around contact; output has `shot` (padel subtype), `side` and `family` | `models/shots.pt` — `training/train_shots.py` learns the stroke family (forehand / backhand / overhead) and is installed only if its time-blocked CV accuracy beats the rules; the rules keep the subtype inside that family |

Roboflow datasets and models are CC BY 4.0: credit the authors (list in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); each fetched `models/roboflow/*/meta.json`).

## Training recipes

```powershell
# ball detector (YOLO11s, merged Roboflow sets; ~3 h on an RTX 5080 when it has the GPU to itself)
python training/build_yolo_ball.py ; python training/train_yolo_ball.py   # add --resume to continue an interrupted run
# court keypoints (~15 min)
python training/build_court_kp.py ; python training/train_court_kp.py
# PadelTracker100 -> gold format, then TrackNet heatmap ball model
python training/prep_padeltracker.py ; python training/train_tracknet.py --epochs 30
# learned hit detector + shot classifier (needs a pipeline run on the labelled match first)
# (train on FinalF_1, keep FinalM_1 for evaluation)
python -m courtsense run data/raw/padeltracker100/2022_BCN_FinalF_1.mp4 --out artifacts/train_F1 --end 670
python training/train_events.py --match artifacts/train_F1 --labels data/datasets/pt100/2022_BCN_FinalF_1/shots.csv
python training/train_shots.py  --match artifacts/train_F1 --labels data/datasets/pt100/2022_BCN_FinalF_1/shots.csv
# swing-pose stroke models (forehand/backhand, overhead): pose around every labelled stroke of both matches,
# FinalM_1 frames 0-5400 held out (~30 min GPU), then 5-fold time-blocked CV and install
python training/build_stroke_side.py ; python training/train_side.py
```

## Evaluation

```powershell
python -m courtsense run data/raw/padeltracker100/2022_BCN_FinalM_1.mp4 --out artifacts/dev_M1 --start 60 --end 120
python eval/run_eval.py --match artifacts/dev_M1 --gold data/datasets/pt100/2022_BCN_FinalM_1
python eval/rally_starts.py --match artifacts/dev_M1 --gold data/datasets/pt100/2022_BCN_FinalM_1   # rally boundaries
```
Ball F1 @ 4 px (near/far split; `--tol 8` for a looser match), player detection P/R, hit F1, shot accuracy
(fine, coarse, and stroke family = the level PadelTracker100 labels at) and
3D-ball health → `eval/reports/<match>.json` + `.md`. Synthetic 3D-ball and camera tests: `python -m pytest tests`.
Current numbers on a held-out clip and what changed to get them: PLAN.md §13.1.

## Layout
```
courtsense/   camera.py court.py pipeline.py  calibrate/ players/ ball/ events/ ball3d/ pose3d/ shots/ rallies/ analytics/ viz/ io/ models/
web/          server.py (FastAPI, jobs + SSE) · static/ (vanilla ES modules + Three.js, no build step)
training/     dataset builders + trainers      eval/  metrics + report     tools/  Roboflow fetch/inspect
services/sam3d/  gRPC stubs for the SAM 3D Body service     tests/  unit + synthetic tests
artifacts/<match>/  manifest.json, *.parquet, *.json, chunks/, overlay.mp4   (git-ignored)
```

## Licence

CourtSense's source code is released under the [MIT licence](LICENSE), © 2026 Akbar Sheikh. Any copy or
substantial portion of it must keep that copyright and licence notice. Third-party software, model weights
and training datasets keep their own licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
(notably, the YOLO-based weights and the Ultralytics library are AGPL-3.0).

## Using and contributing

Fork this repository to build on it, and open a pull request to contribute back. See
[CONTRIBUTING.md](CONTRIBUTING.md). No match footage is included; use your own videos (one fixed camera
behind a baseline, as in broadcast padel).
