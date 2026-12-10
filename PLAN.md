# CourtSense — single-camera padel analytics

> Plan v4 (padel-only v1; after two self-review passes — see §12 Review log). Date: 2026-12-08.
> Sport: **padel** (2v2). Tennis is out of scope for v1; the court/rules config keeps the door open later.
> Working name "CourtSense"; rename freely. Not a copy of the "Padel Vision" demo: own UI, own design, own models.

---

## 1. What the reference video actually shows (and where it falls short)

Analysed frame-by-frame from a public reference demo video (13.8 s, 30 fps, 2558×1434 screen recording):

| Feature in reference | Observed behaviour |
|---|---|
| 4-player tracking, IDs A1/A2 (near team), B1/B2 (far team) | Mask "glow" segmentation + ground rings; spectators behind glass correctly ignored |
| Ball marker + trail | Works on the in-play ball, **but a static false-positive "BALL" marker sits near the net in most frames** (a ball lying on court, never suppressed) |
| Shot labels over players | SERVE, FOREHAND, BACKHAND, FH VOLLEY, SMASH appear at hit moments |
| Rally state | "RALLY 1 · IN PLAY · 00:07.3", "RALLY END · 11 SHOTS · TEAM B ERROR" |
| Player cards | live speed km/h gauge, distance (m), shot count |
| Court heatmap (top-down) | per-team occupancy heatmap, ball 2D path, ball height label ("2.0 m", "3.0 m"), a "3D VIEW" button |
| Match flow | per-team speed timeline + shot dots |
| Shot DNA radar | serve / forehand / FH volley / smash / overhead / BH volley / backhand counts per team |
| Head to head | distance, top km/h, shots, points |

Footage: **one fixed, elevated camera behind the back glass** (typical club rig).

**Measured weakness of this camera geometry** (from the frames): the far half of the court (10 m deep)
spans only ≈120 px vertically at native resolution → **≈12 px per metre in depth** on the far side vs
≈130 px/m laterally. A 3-px foot-point jitter = ±25 cm depth error on the far side. Any naive
"bbox bottom → homography → frame-to-frame distance" will hugely inflate far-player distance/speed
and make far-side ball height unreliable. Our design handles this explicitly (§5.3, §5.7).

## 2. Goals — what "better" means, concretely

Everything the reference does, **plus**:

1. **True 3D replay**: interactive 3D court (glass walls / net) with each player's 3D body (SAM 3D Body →
   SMPL mesh or skeleton) and the 3D ball arc, scrubbable, free camera, synced with video.
   (Reference only has a 2D minimap with a height label.)
2. **Measured accuracy, not vibes**: a gold-standard annotated test set and an evaluation harness with
   published numbers per module (HOTA/IDF1, ball F1, bounce error in cm, shot accuracy, rally F1).
3. **Physics-based 3D ball** with bounce position at sub-frame precision, ball speed off the racket,
   contact height, net clearance, wall/glass usage (padel).
4. **Richer shot taxonomy** incl. padel-specific overheads (bandeja, víbora, smash) and modifiers
   (off-the-glass, lob, drop), with per-shot quality metrics.
5. **Uncertainty everywhere**: each number carries a confidence; low-confidence calls (e.g. point winner)
   are flagged and correctable in the UI.
6. **Biomechanics from 3D pose**: split-step timing, contact point vs body, knee flexion, reaction time.
7. **Padel-native**: glass-wall and mesh rebounds, play outside the court through the side doors,
   padel serve/scoring rules — handled as first-class cases, not as tennis with walls.
8. **Search & clips**: "all of B2's backhand volleys" → auto clip reel.
9. **No false static balls**: trajectory-level physics gating removes balls lying on court.

Non-goal for v1: live real-time with the full stack (see §9). v1 is VOD (upload a match → full analysis).

## 3. What we reuse from your previous projects

| Your project | What we take | Change needed |
|---|---|---|
| `3D-keypoints-SAM3D-VOD` (Fast SAM 3D Body, gRPC) | 3D body mesh/joints per person (70 MHR joints, MHR→SMPL MLP, temporal smoother, gravity alignment, keypoint-prompt encoder) | Feed it our tracked boxes + masks + 2D keypoint prompts; add **world anchoring** to the calibrated court (§5.5) |
| `fighter-detection-Cutie` | Cutie mask propagation, click-to-seed initialisation, mask separation logic, gRPC service skeleton | Seed **4** players (or 2); use Cutie as the identity cue during player overlaps (McByte-style), not as the primary tracker |
| `client-for-orchestrator` | `ring_corners.py` (homography, quad validation, rig cache, click-outside-frame picking), `visualize_movement.py` (heatmap/zones/tracks), `preview_helper.py` (click-to-pick + confirm loop), `promo_dashboard.py` (MP4 dashboard renderer), job/SSE pattern | Ring → court geometry; add full 3×4 camera calibration (not just floor homography); new widgets |

Pattern we keep from all three: each stage is an independent, cacheable service writing a per-frame
artifact; an orchestrator chains them. Locally it runs as one CLI.

## 4. Data plan (you currently have none — this is the critical path)

### 4.1 Public data (verified to exist; verify contents in Phase 0)

| Dataset | Use | Notes |
|---|---|---|
| **PadelTracker100** (Zenodo 14653706, CC BY 4.0) | ball positions, player poses, player court coords, shot events (backhand/forehand/smash/serve/dropshot/other) | ~100k frames, 2 WPT 2022 Finals matches, single camera angle. 7.1 GB labels zip — **must confirm frames are included**; if not, frames must be re-extracted from the match videos |
| Roboflow Universe — padel | `padel_court_keypoints` (10 kp, ~450 imgs), several padel ball/player detection sets, a padel pose set | Licences vary per project — check each; quality varies, use for pre-training only |
| WASB-SBDT (nttcom, MIT) | ball detector code + tennis-pretrained weights (~95% F1 on tennis per paper) | used only as a **starting point** for the padel ball model (same ball size/look); confirm weights download in Phase 0 |
| TrackNet tennis dataset (optional) | ~20k frames with ball labels | extra pre-training for the ball detector only, if padel data proves too small |
| COCO / CrowdPose | persons, 2D pose | backbone pretraining (already in YOLO11 weights) |

### 4.1b Phase 0 audit results (2026-12-08, measured, not from listings)

- **15 of 16** selected Roboflow sets downloaded (~3.4 GB, all CC BY 4.0 per API; attribution in
  `data/raw/roboflow/LICENSES.md`). **Refused:** `sqqa/padel-ball-hit` (the only padel shot-type set with
  bandeja/remate/volea/contrapared/globo/saque) — owner never generated an export; needs the owner or
  our own labels.
- **Train counts are inflated by Roboflow augmentation** (e.g. padel-ll7pp: 15,128 train vs 9,156
  originals). Re-export un-augmented, or dedupe by source name before use.
- **Almost all images are pre-resized to 640×640 (or 416/800)** — the ball becomes only a few pixels.
  Fine for pre-training a detector; the real ball model must train on full-resolution video frames
  (PadelTracker100 videos are 1920×1080).
- **Heavy duplication is likely** (three ~9.2–9.9k "padel" sets look like copies of one source).
  Perceptual-hash dedup across all sets is mandatory before building any validation split.
- **Court keypoint formats differ:** `padel_court_keypoints` = 10 points stored as tiny boxes;
  `padel-specific-key-point` = real keypoints incl. wall/barrier/net points; `padel_court` = segmentation
  polygons. Need one converter to the common keypoint list from LABEL_SPEC.
- **PadelTracker100** (verified): 2 matches, full videos + labels in one zip: 45,934 + 53,953 frames @30 fps
  1080p; ball labelled in 83 % / 36 % of frames (rest *unknown*, not "absent"); 4 players/frame with
  COCO keypoints; shots only {Forehand, Backhand, Serve, Smash, Dropshot, Other} (frame-level, ~12k
  labelled frames). No volley/bandeja/víbora → finer shot types need own labels.

### 4.2 Own data — required for "very accurate" on *your* camera

Public data is broadcast/WPT style. Accuracy on a club camera requires in-domain data:

- **Record 4–6 matches** from the target rig. Camera spec that matters most for accuracy:
  - **60 fps** (halves inter-frame ball travel; 100 km/h ball moves ~0.9 m/frame at 30 fps); 4K or ≥1080p.
  - Fixed, elevated (3–5 m) behind back glass, whole court + both back walls visible.
  - Shutter ≥1/1000 if the camera allows (less motion blur on the ball).
- If recording is impossible: use public YouTube club-camera footage **for internal development only**
  (do not redistribute), plus PadelTracker100.

### 4.3 Labelling (CVAT or Roboflow Annotate), model-assisted

1. Pre-label with SAM 3 / 3.1 (open weights, text prompts "person", "padel ball", "racket") +
   our first-pass models; humans only correct.
2. Label spec (written in Phase 0, versioned):
   - Court keypoints: 10 floor points + net-post tops + glass-wall top corners + the side-wall glass
     steps (where the side glass drops from 3 m to 2 m) + side-door edges.
   - Players: box + track ID at 5 fps (interpolate), team.
   - Ball: centre point every frame, visibility {visible, occluded, out-of-frame}.
   - Events per frame: hit (+hitter ID), floor bounce, back-glass hit, side-glass hit, mesh/fence hit,
     net hit, ball leaves court (over wall / through door).
   - Shot type at each hit; rally start/end; point winner + reason.
3. Estimated effort (with pre-labels): ball ~2–3 s/frame → 20k frames ≈ 15 h; events+shots ≈ 1.5–2 h per
   match-hour; players ≈ 1 h per match-hour. Total for a solid v1: **~40–60 labelling hours**.
4. **Gold test set**: 3 full matches (never trained on), different days/lighting, ideally ≥2 venues.
   All reported metrics come from this set only.

## 5. System design (module by module)

**Padel court model used everywhere** (configs/padel.yaml; FIP dimensions, verify against your venue):
20 × 10 m playing area; net 0.88 m at centre, 0.92 m at posts; service lines 6.95 m from the net;
back walls 3 m glass + 1 m mesh (4 m total); side walls glass for the first 4 m from each back wall
(3 m high then stepping to 2 m), then mesh up to 3 m; two side doors per side (players and ball may
leave the court through them). Ball Ø 6.35–6.77 cm. The walls are planes in the 3D model: the
ball is allowed to rebound off them, and they also serve as calibration references.

```
video ─► 0 ingest ─► 1 calibrate ─► 2 players det+track ─► 3 pose2D ─► 4 pose3D (SAM3D svc)
                         │                     │                │
                         ▼                     ▼                ▼
                    5 ball detect ─► 6 ball 2D tracks ─► 7 events (hit/bounce/wall/net)
                                                              │
                                     8 ball 3D (physics, rally-level fit) ◄──┘
                                                              │
                         9 shots ─► 10 rallies & points ─► 11 analytics ─► 12 web app / MP4 / JSON
```
Every stage writes `artifacts/<match>/<stage>.parquet` (+ a version hash of its inputs/model) → resumable,
debuggable, and each can be served as a gRPC service later, same as your orchestrator.

### 5.0 Ingest
Decode with PyAV/NVDEC; record exact timestamps (VFR-safe — your MOVEMENT_API already hit the
hard-coded-fps bug). For broadcast footage: shot-boundary detection + a "main camera view" classifier;
only main-view segments are analysed.

### 5.1 Calibration — full camera, not just floor homography
- Court keypoint model (YOLO11-pose / HRNet heatmap) fine-tuned on padel keypoints (Roboflow
  `padel_court_keypoints` → own labels).
- **Non-coplanar points are essential for 3D** — padel is ideal here because the walls give many
  points at known heights: floor lines + net-post tops (0.92 m) + back-glass tops (3 m) + mesh tops
  (4 m) + side-glass steps (3 m → 2 m) + vertical glass-panel joints.
- Solve intrinsics (f, k1, k2; principal point ≈ centre) + extrinsics via PnP + Levenberg-Marquardt over
  point **and line** correspondences (court lines must be straight after undistortion).
- Fixed rig: calibrate once, cache per rig id (your `ring_corners.py` cache idea), re-verify each match;
  detect camera bumps by keypoint drift and re-solve.
- Manual fallback: click-picker reused from `ring_corners.py`.
- **Gate**: mean reprojection error < 2 px on held-out lines.

### 5.2 Player detection & tracking (fixed-cardinality, offline)
- Detector: YOLO11-seg (or RF-DETR-Seg) at full resolution on the court ROI; class "person".
- Player filter: foot point inside the court enclosure; exactly **4 players**. Never spawn a 5th ID, so
  spectators behind the glass, coaches and players on the next court can't take an identity.
  (People seen *through* the glass are a padel-specific false-positive source: reject by foot point
  outside the enclosure and by a refraction/reflection-aware appearance check.)
- **Play outside the court**: when a player runs out through a side door (to play the ball back from
  outside), their track is kept alive in a "outside-door" zone instead of being dropped; it is
  re-associated on return.
- Seeding: click the players on frame 0 (reuse `preview_helper` confirm loop) or automatic from team
  side + appearance.
- Association (offline, uses the future): tracklets by ByteTrack → link with min-cost assignment on
  (a) world-space Kalman motion, (b) appearance re-ID embedding (OSNet / shirt colour), (c) team-side
  prior, (d) **Cutie mask propagation through overlaps** (partners crossing is the #1 ID-switch cause
  in padel). This is the McByte idea (Roboflow `trackers` ships it) on top of your existing Cutie code.
- Side changes at odd games: detected at change-overs, identity kept by re-ID.
- Partners switching left/right sides of their half (common on lobs) is expected behaviour, not an error:
  the team stays fixed, the individual identity is resolved by the cues above.
- **Gate**: IDF1 ≥ 0.98, < 1 ID switch per 10 min on gold set.

### 5.3 Ground position, speed, distance, heatmaps — with error propagation
- Ground point = midpoint of ankle keypoints (fallback mask bottom), **not bbox bottom** (bbox bottom
  jumps with leg spread and occlusion).
- Project to court metres with the calibrated camera.
- **Anisotropic measurement noise** from the projection Jacobian (far-side depth noise ~10× lateral)
  → constant-acceleration Kalman filter + RTS smoother in world space.
- Speed/distance from the smoothed track; distance only accumulates above a noise floor.
- Heatmaps: KDE on smoothed positions, per player/team/rally phase; zone occupancy (net / transition /
  back), time-at-net, partner spacing, formation (both-up / split / both-back).
- **Gate**: distance within ±5 % of ground truth (gold set with manually traced paths, plus a
  walk-a-measured-line test on your own court).

### 5.4 2D pose
Top-down on tracked crops at native resolution (far players are only ~100–150 px tall) with ViTPose-H
or RTMPose-x (YOLO11-pose as fast fallback). Also outputs wrist/racket-hand trajectories for hit
detection. Optional racket detector (fine-tuned) → racket-head position.

### 5.5 3D pose (your SAM 3D Body service)
- Input per frame: boxes + Cutie masks + 2D keypoints as prompts (the prompt encoder already supports it).
- **World anchoring**: rotate camera-space body into court frame using the calibrated camera rotation;
  translate so the lowest foot joint projects onto the smoothed ground point; scale from known camera
  geometry → bodies stand on the court in metres.
- Cost: ~65 ms/frame on 5090 per your docs → too slow for every frame of a 1 h match on a 5080. Run at
  **10 fps baseline + dense (every frame) in ±0.6 s windows around every hit**, interpolate + your
  SmootherMLP. Processing ≈ 1–1.5× match length.
- VRAM: your docs say ~7 GB under load → stage-by-stage execution (one heavy model loaded at a time).

### 5.6 Ball detection & 2D tracking
- Detector: heatmap model over 3–5 stacked frames (WASB-style HRNet, or TrackNetV3 + inpainting).
  Fine-tune on PadelTracker100 → own data.
- **Resolution matters**: on the far side the ball is ~6–8 px at native res; the usual 512×288 input
  makes it ~1–2 px. Run on the court ROI at ≥1280 px wide (or two overlapping tiles: near/far half).
- Tracker: candidate peaks → tracklets (constant-acceleration model in image space) → offline linking.
- **Static-ball suppression**: candidates with near-zero motion over >0.5 s are labelled "dead ball"
  and excluded (fixes the reference's main visible bug).
- Gap filling: physics interpolation across short occlusions (behind players / net).
- **Gate**: F1 ≥ 0.90 @ 4 px (near side ≥ 0.95, far side ≥ 0.85).

### 5.7 Events: hit / floor bounce / wall / net
- Learned per-frame event classifier (1D temporal CNN/GRU) on features: ball 2D position/velocity/
  acceleration, distance from ball to each player's wrists/racket, wrist speed, ball-to-wall proximity
  in image of the calibrated planes. Rules (direction change + proximity) as features + fallback.
- **Sub-frame timing**: fit the arc before and after an event and intersect → bounce time and
  location between frames (key for bounce accuracy at 30 fps).
- **Gate**: hit F1 ≥ 0.95 (±2 frames), bounce F1 ≥ 0.90.

### 5.8 3D ball trajectory — how one camera can give height
Why it is solvable: between events the ball is a ballistic object (gravity + quadratic drag, optional
spin). **Known g and known frame times fix the metric scale**, so a calibrated camera + physics gives a
unique 3D arc even when the ball moves along the camera's line of sight. (Same principle as TT3D /
"Where Is The Ball", CVPR-W 2025.)
- Per rally, a joint non-linear least-squares over all flight segments (scipy `least_squares` / Ceres-
  style): state per segment (p0, v0), shared drag coefficient, robust (Huber) reprojection error.
- Constraints: floor bounce z = 0 at event time; glass rebound exactly on the wall plane (back glass,
  side glass, and corner double-rebounds as two consecutive wall events); mesh hits flagged separately
  (irregular rebound, larger uncertainty); segment continuity in position; hit point within reach of
  the hitter's 3D wrist + racket length (ties §5.5 to §5.8).
- Padel advantage: wall rebounds are extra "known-location" anchor points. A rally with several glass
  rebounds is better constrained than an open tennis rally.
- Outputs: 3D ball path, height at any time, net clearance, bounce points, speed off the racket.
- Validation: (1) synthetic trajectories rendered with the real calibration (known ground truth);
  (2) net crossings must clear the net height; (3) bounce points vs labelled bounce frames;
  (4) on your court: drop a ball from a measured height, hit balls past a measured marker.
- **Honest targets** (to be confirmed by measurement): height ±15–25 cm near half, ±30–50 cm far half;
  bounce position ±20 cm near / ±40 cm far. Shown with uncertainty bands in the UI.

### 5.9 Shot classification
- Taxonomy: serve, return, forehand, backhand, FH volley, BH volley, bandeja, víbora, smash
  (flat / "por 3" / "por 4" kick-out), lob, chiquita, drop shot, + modifiers "off the back glass",
  "off the side glass", "contrapared" (hit into own wall), "played from outside".
- Context features that are padel-specific: did the ball touch glass before the hit, and which wall;
  contact height relative to the shoulder (bandeja / víbora / smash differ mainly in contact height,
  racket path and outgoing speed); serve validity (underhand, contact at or below waist, after a bounce).
- Input per hit (window −0.6 s … +0.3 s): **3D body-centric joints** (view-independent → the same model
  works for near and far players) + context features: contact height (3D ball), ball bounced since last
  hit? (volley vs groundstroke), wall before hit, contact side vs body + handedness (FH/BH), outgoing
  ball speed & elevation (lob/drop/smash), player court position.
- Model: small ST-GCN / transformer on skeletons fused with a gradient-boosted head on context features.
- Data tricks: left/right mirroring (with FH↔BH label swap), random 3D rotations, time-warp.
- Need ≈1,500–2,500 labelled hits for v1 (PadelTracker100 shots + own).
- **Gate**: ≥ 90 % accuracy on coarse classes (serve/FH/BH/volley/overhead); ≥ 80 % on padel overhead
  sub-types.

### 5.10 Rallies, points, score
- Rally state machine / HMM over: serve detection, ball-in-flight activity, player motion.
- Point outcome rule engine on the 3D trajectory, padel rules: second floor bounce; ball hits the
  opponent's glass/mesh before bouncing in court (direct to wall = fault); ball hits own-side wall on a
  return (allowed — contrapared); net; ball hits a player; ball leaves through a door or over the wall
  (winner unless the opponent plays it back from outside); serve faults (wrong box, ball hits mesh after
  bounce, double fault) → winner/error + reason + confidence.
- Score state machine with padel scoring (advantage or golden point, tiebreak, set/match; configurable
  per tournament format), manual override; OCR of broadcast scoreboard when present.
- **Honest note**: point-outcome attribution is the least reliable piece; it ships with confidence
  and a one-click correction UI. **Gate**: rally boundary F1 ≥ 0.95; point winner ≥ 85 %.

### 5.11 Analytics (per player / team / rally / match)
Distance, avg/max speed, sprints, coverage heatmaps, zone time, net approaches, formation, partner
spacing, reaction time (opponent hit → first step), split-step detection; shot counts & Shot DNA,
shot speed, contact height, placement maps (where each player's shots land), depth, net clearance,
wall usage, rally length distribution, errors vs winners, momentum timeline.

### 5.12 Product: web app + exports
- Backend: FastAPI job API (submit → SSE progress → results), same shape as your orchestrator client.
- Frontend: React + TypeScript; video player with client-side overlays (togglable masks, IDs, ball
  trail, shot labels); **Three.js 3D replay** (court with glass/net, SMPL meshes or skeletons, ball with
  trail and height, bounce markers, free camera); dashboards (player cards, heatmaps, Shot DNA, match
  flow, head-to-head); clip search + export.
- MP4 renderer for sharing (adapted from `promo_dashboard.py`).
- JSON/Parquet export of everything.

## 6. Tech stack
Python 3.12, PyTorch with CUDA 12.8+ (**required for the RTX 5080 / Blackwell sm_120**), Ultralytics
YOLO11, Roboflow `supervision` + `trackers`, Cutie, SAM 3D Body (your service), SAM 3.1 (labelling
only), WASB/TrackNetV3 code, OpenCV, SciPy, PyAV, Parquet (pyarrow/polars), FastAPI, React/TS,
Three.js. TensorRT 10.8+ later for speed. Docker as in your existing services.

## 7. Repository layout
```
Tennis/
  PLAN.md
  configs/            padel.yaml (court + wall geometry, rules, scoring format, shot taxonomy)
  courtsense/
    ingest/ calibrate/ players/ pose2d/ pose3d/ ball/ events/ ball3d/ shots/ rallies/ analytics/
    io/ (artifact schema, parquet), viz/ (overlays, MP4 renderer)
    pipeline.py       CLI: courtsense run match.mp4 --sport padel
  services/           gRPC wrappers (cutie, sam3d adapters)
  training/           per-model training scripts + dataset converters
  eval/               gold-set metrics, report generator
  web/                FastAPI backend + React/Three.js frontend
  data/               (git-ignored) raw, labels, artifacts
```

## 8. Phased build with exit gates
Each phase ends with numbers on the gold set; we don't move on until the gate passes (or we
consciously accept and document a gap).

| Phase | Weeks | Deliverable | Exit gate |
|---|---|---|---|
| 0 Setup & data | 1 | env (torch cu128 on 5080), datasets downloaded & verified, label spec, CVAT, first footage recorded, gold-set selected | data on disk; PadelTracker100 contents confirmed |
| 1 Calibration + players | 2–3 | court keypoints, camera solve, 4-player tracking, smoothed positions, speed/distance, heatmaps, basic overlay video | reproj < 2 px; IDF1 ≥ 0.98; distance ±5 % |
| 2 Ball 2D | 3–5 | fine-tuned ball detector, tracker, static-ball suppression | F1 ≥ 0.90 @ 4 px |
| 3 Pose | 5–6 | 2D top-down pose, SAM3D integration + world anchoring | PCK@0.1 ≥ 0.9 near / 0.8 far; feet on floor ±5 cm |
| 4 Events + 3D ball | 6–8 | event model, sub-frame bounces, rally-level physics fit | hit F1 ≥ 0.95; bounce F1 ≥ 0.90; synthetic height RMSE < 10 cm |
| 5 Shots + rallies | 8–10 | shot classifier, rally/point engine, score | shots ≥ 90 % coarse; rallies F1 ≥ 0.95 |
| 6 Product | 9–12 | web app, 3D replay, dashboards, clip search, MP4 export | end-to-end 1 h match processed unattended |
| 7 Hardening | 12+ | TensorRT, eval report, second venue / camera rig | metrics hold on unseen venue |

Rough processing time target on the RTX 5080: ≤ 1.5× match duration for full analysis.

## 9. Live mode (later, honest scope)
Full stack is not real-time on one 5080 (SAM3D for 4 people alone ≈ budget). A live mode is feasible
with: players + 2D pose + ball 2D + heatmaps + rally state live, and 3D ball / shots / 3D replay
finalised a few seconds after each rally (rally-level optimisation needs the whole rally anyway).

## 10. Risks & mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| No in-domain footage | accuracy collapses on your camera | record own matches (Phase 0) — single biggest lever |
| Far-side resolution (≈12 px/m depth) | noisy far speed/height | native-res ROI, anisotropic Kalman + RTS, physics fit, report error bands |
| 30 fps footage | blurred ball, coarse event timing | prefer 60 fps; sub-frame event fitting |
| Partners crossing | ID switches | fixed-cardinality offline linking + Cutie through overlaps + re-ID |
| Shot-type label scarcity, padel-specific overheads | weak sub-type accuracy | 3D view-invariant features, mirroring, active learning on low-confidence hits |
| Point attribution ambiguity | wrong winner/error | confidence + correction UI; not presented as certain |
| Licences (Roboflow sets vary; WPT/YouTube video) | can't ship models trained on them commercially | track licence per dataset; production models trained on own + CC-BY data |
| 16 GB VRAM | OOM with all models | stage-wise execution, one heavy model at a time |
| Blackwell sm_120 toolchain | old wheels crash | torch cu128+, TRT 10.8+ (your Dockerfiles already default to cu128) |
| Camera moves / broadcast cuts | calibration invalid | per-frame keypoint drift check, shot-boundary detection, main-view classifier |
| Glass reflections & people seen through glass | false player/ball detections | enclosure-based filtering, fixed 4 IDs, physics-gated ball tracks; include reflection negatives in training |
| Ball behind the back-glass frame posts / near-camera glass | missed ball near the camera | physics gap-filling; near-wall events constrained by the wall plane |

## 11. Credibility check — claim by claim
| Claim | Verdict | Basis |
|---|---|---|
| Accurate 4-player tracking from one camera | **Feasible** | fixed N, court geometry, offline linking; SportsMOT-class problem with strong priors |
| Accurate heatmaps/speed | **Feasible near side; needs smoothing far side** | measured 12 px/m far-side depth; solved by error-aware filtering |
| Ball detection | **Feasible** | WASB ~95 % F1 on tennis broadcast (paper); needs in-domain fine-tune + high-res input |
| 3D ball height from one camera | **Feasible with physics, with error bars** | gravity fixes scale; published monocular methods (TT3D, Where-Is-The-Ball); targets in §5.8 to be measured, not promised |
| 3D player bodies in court space | **Feasible** | your SAM 3D Body + our world anchoring |
| Shot classification | **Feasible for coarse classes; sub-types need data** | pose+context classifiers routinely ~90 %; padel overheads need own labels |
| Point winner / error reason | **Partially feasible** | rule engine + confidence + human correction |
| Real-time "live" full stack on one 5080 | **Not in v1** | compute budget (§5.5, §9) |

Unverified items to close in Phase 0: PadelTracker100 frames included in the zip; WASB tennis weight
download link; licence of each Roboflow Universe dataset we use; SAM 3.1 weight licence.

## 12. Review log (the "loop")
- **v1 → v2**: added full 3×4 camera calibration (floor homography alone cannot give ball height);
  replaced bbox-bottom ground point with ankle midpoint; made player tracking offline & fixed-cardinality;
  added static-ball suppression after spotting the reference's stuck "BALL" marker.
- **v2 → v3**: measured far-side resolution in the reference frames (≈12 px/m) → added anisotropic
  error propagation, native-res ball ROI/tiling, error-banded height targets; found SAM3D cost too high
  for every frame → 10 fps + dense-around-hits; added sub-frame bounce fitting and 60 fps recommendation;
  made shot classifier 3D body-centric so it transfers between near/far players; downgraded point
  attribution and live mode to honest scope; added exit gates per phase.
- **v3 → v4**: sport confirmed as **padel**. Dropped tennis from v1 (tennis datasets kept only as optional
  ball pre-training); added the padel court/wall model, glass/mesh rebound events, play-outside-the-court
  tracking, padel shot taxonomy (bandeja, víbora, por 3/por 4, chiquita, contrapared), padel serve and
  point rules, padel scoring, glass-reflection risks.
- Next review trigger: after Phase 0 data audit (dataset contents may change §4 and §8 timing).

## Sources
- Roboflow sports: https://github.com/roboflow/sports · Roboflow trackers (ByteTrack, McByte): https://trackers.roboflow.com/latest/
- PadelTracker100: https://zenodo.org/records/14653706 · paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12926558/
- Roboflow Universe padel court keypoints: https://universe.roboflow.com/general-pmycw/padel_court_keypoints
- WASB-SBDT: https://github.com/nttcom/WASB-SBDT · TrackNetV4: https://tracknetv4.github.io
- Where Is The Ball (CVPR-W 2025): https://arxiv.org/abs/2506.05763 · TT3D: https://arxiv.org/abs/2504.10035
- SAM 3: https://ai.meta.com/sam3/
- Prior open-source padel/tennis work: https://github.com/Joao-M-Silva/padel_analytics · https://github.com/crismiranda89/padel-analytics · https://github.com/abdullahtarek/tennis_analysis

## 13. Implementation status (2026-12-09)
Full program built end to end (`courtsense/`, `web/`, `training/`, `eval/`, `tests/`; usage in README.md).
Every stage runs today with a fallback; trained models are picked up automatically when their file appears.

| Module | Implemented as | Fallback / pending |
|---|---|---|
| 5.1 Calibration | Roboflow service-box seg (ONNX) → sub-px quads → median over frames → homography → closed-form f → LM with k1 + painted-line snapping; net-post tops as non-coplanar points; main-view check (replays excluded); manual click page in the web app; rig cache | own `court_kp.pt` (training) adds 10 floor keypoints |
| 5.2 Players | YOLO11x-pose, enclosure filter, fixed-4 Hungarian tracker (world distance + torso colour + team side), change-of-ends detection, forward/backward pass reconciliation | Cutie through overlaps not wired (service not running here) |
| 5.3 Ground/speed | ankle midpoint (z = 8 cm), Jacobian-propagated anisotropic noise, CV Kalman + RTS, noise-floored distance | — |
| 5.5 3D bodies | billboard lift in court coords; SAM 3D Body gRPC adapter with world anchoring (`pose3d.backend: sam3d`) | needs the SAM3D service running |
| 5.6 Ball 2D | YOLO (own, training) → TrackNet (own, training) → Roboflow `padel-wpt-10videos` v11 tiled at native res → motion; dead-ball suppression, tracklets + interval scheduling, gap fill | — |
| 5.7 Events | kink detection (piecewise-quadratic test) + ray/plane hypotheses + wrist proximity; learned hit model hook | `events.pt` needs a labelled run |
| 5.8 3D ball | joint rally-level LSQ: closed-form drag flight, robust reprojection, continuity, contact constraints, sub-frame event times, per-segment multi-start init, optimal-partitioning event selection, 3D-state relabelling of weak labels, speed cap, per-frame σ, chunks in parallel processes. Synthetic: z RMSE 0.8 cm (0 px noise), 4.7 cm (1 px), 8 cm (2 px) | — |
| 5.9 Shots | rules on 3D contact height / speed / volley / glass / side + MLP hook | `shots.pt` needs labelled hits |
| 5.10 Rallies | segmentation, padel point rules with confidence, golden point / advantage / tiebreak score, corrections | — |
| 5.11–5.12 | analytics JSON, web app (overlays, cards, heatmaps, Shot DNA, flow, H2H, 3D replay, clips/reels, calibration, corrections, exports), MP4 overlay | — |


### 13.1 Validation on real footage (2026-12-09)
Clip `dev_M1` = PadelTracker100 `2022_BCN_FinalM_1`, 60–120 s (1800 frames), scored with `eval/run_eval.py`
against the PadelTracker gold (ball boxes, player boxes, shot frames + types). Nothing below was trained on this match.

| Measure | first run | now | what changed |
|---|---|---|---|
| Players: detection recall / F1 | 0.68 / 0.80 | **0.96 / 0.97** | far players scored 0.10–0.17 at 1280 px input and were dropped; detector now runs at native 1920 px (11 fps with batched crop re-pose, was 3.7) |
| Players: unassigned in-court detections | 1139 | 85 | fwd/bwd identity passes are reconciled per disagreement run by trajectory continuity (teammates share kit, so per-detection appearance votes created duplicates); coasting slots decay velocity and may re-acquire anywhere after 0.3 s |
| Hits: precision / recall / F1 (stroke window ±3 fr) | 0.38 / 0.73 / 0.50 | **0.82 / 0.80 / 0.81** with TrackNet (0.75 / 0.75 / 0.75 with YOLO; 39 predicted, 40 true) | 3D event selection replaced the hand threshold (see below); learned `events.pt` (FinalF_1); one contact often produced two hit events 3–10 frames apart (two kinks, or a 3D-chunk end + the next chunk's start): hits closer than 0.4 s are merged, keeping the most confident (`events.merge_hits_s`) |
| Rallies (gold: 5 serves in the clip) | 1 rally for the whole minute | 8 rallies, serves aligned | segmentation now uses padel's alternation rule: a quick same-team run is pre-serve bouncing (last touch = serve); a same-team repeat ends the point |
| Ball 2D (Roboflow wpt model), R / P @15 px | 0.81 / 0.97 | — | recall 0.88 in open court but **0.72 within 3 frames of a hit** (ball on the racket is called "racket" or missed) |
| Ball 2D, own YOLO11s (80 epochs, val mAP50 0.77) | — | displayed track @8 px: **P 0.90 / R 0.81**; @4 px: P 0.71 / R 0.64 (was 0.65 / 0.58 with the epoch-49 weights); median error 1.1 px | installed as `models/ball_yolo.pt`, used automatically ahead of Roboflow |
| Ball 2D, own TrackNet (3-frame heatmap, FinalF_1, best val F1 0.912 at epoch 8; plateau ~0.91 from epoch 2) | — | **@4 px: P 0.88 / R 0.77 / F1 0.82** (YOLO 0.71 / 0.64 / 0.67; ensemble YOLO+TrackNet 0.80 / 0.76 / 0.78); median ball-height σ 0.30 m (YOLO 0.45 m) | now the first backend (`ball.backends: [tracknet, yolo, roboflow]`) |
| Rally starts vs gold point starts (`eval/rally_starts.py`, ±20 fr) | — | dev_M1 TrackNet: P 0.80 / R 0.57 (8 rallies → 5); train_F1: F1 0.20 → 0.22 | a same-team repeat no longer ends the rally when the 3D ball crossed the net twice in between with ≥ 50 % coverage (the opponents' return was missed by the hit detector). Point boundaries in this edited broadcast are only 2–3 s apart and the ball is often sent back across the net between points, so boundaries remain the weakest link → a serve detector (server behind the service line, ball drop + bounce, formation) is the next step |
| Gap fill (interp frames, median error) | 10.3 px | 9.4 px | event-aware fill: one curve if both sides agree, else each side's flight extrapolated to their meeting point; no fill if they never meet |
| 3D ball reprojection on gold (detected frames) | 8.0 px median, 54 frames > 60 m/s | ~4 px, 0 frames > 60 m/s | per-segment spin acceleration with a Gaussian prior (σ 3 m/s²) |
| Shots: stroke family (forehand side / backhand side / overhead / serve) | 0.60 learned, 0.63 rules (30 matched shots) | **0.83** with the YOLO ball (fh 14/16, bh 4/4, overhead 4/4; the rest are serve/rally-start confusions); 0.76 with the TrackNet ball — the difference is rally starts labelled "serve" (see rally starts) | swing-pose models: the hitter's arm joints relative to the shoulders over the 21 frames around contact, mirrored per court half, from `build_stroke_side.py` (pose around every labelled stroke of FinalF_1 + FinalM_1 after 3 min). Time-blocked CV: forehand/backhand 0.89 (single best cue 0.81), overhead vs ground 0.95 (majority 0.73). Earlier: | PadelTracker labels only families (volleys are filed under forehand/backhand), so the learned model chooses the family and the rules keep the padel subtype inside it. 5-fold time-blocked CV on FinalF_1: 0.67 learned vs 0.64 rules; the dev_M1 difference is one shot. Added 2D pose side cues (racket wrist / ball vs shoulder centre, mirrored per half): 73 % sign accuracy alone |

Findings that shaped the 3D-ball design:
* 2D kink detection cannot tell real events from label jitter (even the *gold* track yields 235 kinks/min at the old threshold).
  Real events are now chosen by **optimal partitioning**: minimise Σ single-flight misfit + λ·#events (λ = 50, BIC-like) by
  dynamic programming over the candidates. Greedy elimination was tried first and removed a real serve bounce squeezed
  between two spurious kinks.
* Depth reversals (glass rebounds, hits straight towards/away from the camera) are nearly invisible in 2D, so confident
  wall contacts and confident player contacts are never charged the penalty (a synthetic back-glass bounce was otherwise lost).
* Wrong contact labels bend the whole fit; labels with conf < 0.6 only impose continuity and are re-decided from the fitted
  3D contact state (floor: z≈0 and vz flips; glass: at the wall and the normal velocity reverses).
* The camera is not the limiting factor (projected glass tops at 3 m, fence at 4 m and net top land on the image structures);
  the remaining ~3–4 px misfit even on gold tracks is spin (Magnus), which the gravity+drag flight does not model.
* The own court-keypoint model (`court_kp.pt`, val mAP 1.0 on its own dataset) detects nothing on WPT broadcast frames:
  the dataset is too narrow. Calibration uses the Roboflow service-box segmentation path (line RMSE 0.6 px).

Pipeline engineering added during validation: raw detections are cached separately from tracking (`players_dets`,
`ball_candidates` keyed by detector settings + weights + calibration + range), and every stage records an output id so a
re-run invalidates its dependents. Ball-3D chunks run in parallel processes (136 s → 22–40 s per minute of video).

Learned models: `events.pt` and `shots.pt` are trained on FinalF_1 (frames 0–20099, 462 labelled shots,
`artifacts/train_F1`) and evaluated on dev_M1 only. `train_shots.py` installs its model only when the cross-validated
accuracy beats the rules on the same shots.

Remaining limits: 4 of the 10 missed hits are > 0.8 s from any predicted hit (whole exchanges where the ball was hidden or
not detected around the racket), the rest are timing offsets just outside the stroke window; forehand/backhand from one view reached ~89 % only once the
whole swing sequence was used (single-frame cues top out near 75 %). Rally boundaries (above) are now the main error
source for serve labels and the score.

Cache keys hash only what actually runs: the ball stage hashes the active backends' weights (retraining an unused
TrackNet no longer invalidates ball results) and the players stage ignores `seg_*` (the silhouette model only feeds
`masks`).
