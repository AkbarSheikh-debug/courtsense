# CourtSense label spec v0.1 (padel)

Used for (a) correcting auto pre-labels on your own footage and (b) building the **gold test set**.
Tool: CVAT (self-hosted) or Roboflow Annotate. One video = one task; frame rate of labelling is per layer.

## Golden rules
1. **Gold-set videos are never used for training or tuning.** Whole matches, chosen before any model sees them.
2. Label what is **visible**; mark occlusion explicitly instead of guessing.
3. When unsure, use the `uncertain` flag. Unsure labels are excluded from scoring, not silently wrong.
4. Frame numbers are 0-based, counted from the first decoded frame of the **original** file (never a re-encoded copy).

## Layers

| Layer | Rate | What | Format |
|---|---|---|---|
| **court** | once per camera setup + every 5 min | keypoints below, click-picked (can be outside the frame) | `court.json`: `{name: [x, y]}` px |
| **players** | every 5th frame (interpolate between) | box per player + `player_id` (A1 A2 B1 B2) + `team` | COCO bbox + attribute |
| **ball** | **every frame** in gold clips, every 3rd in train clips | centre point of ball, `vis` ∈ {visible, occluded, out_of_frame}; tolerance for scoring = 4 px | CSV `frame,x,y,vis` |
| **events** | every frame where one occurs | see Events | CSV `frame,event,player_id,note` |
| **shots** | one per `hit` event | shot type + modifiers | CSV columns on the hit row |
| **rallies** | per rally | `start_frame` (serve contact), `end_frame` (dead ball), winner team, reason | CSV |

## Court keypoints (padel)
Floor: the 4 outer corners; the 2 net/side-line intersections; the 2 service-line/side-line intersections; the 2 service-line/centre-line intersection points on each side of the net (centre line meets service line and net).
Heights (needed for full 3D calibration): net post tops (0.92 m), net centre top (0.88 m), back-glass top corners (3.0 m), back-mesh top corners (4.0 m), side-glass step points (3 m → 2 m), side-door frame corners.
Name them `floor_*`, `net_*`, `wall_*`; keep the list fixed so training data stays compatible across venues.

## Events (frame = first frame where it is clearly true)
| event | definition |
|---|---|
| `hit` | racket–ball contact; `player_id` = who hit it |
| `floor_bounce` | ball touches the floor |
| `back_glass` / `side_glass` | ball touches glass (say which in `note`: back, side-left, side-right) |
| `mesh` | ball touches fence/mesh above the glass |
| `net` | ball touches the net (tape or body) |
| `left_court` | ball leaves the court (over wall / through a door) |

## Shot types (one per `hit`)
`serve, return, forehand, backhand, forehand_volley, backhand_volley, bandeja, vibora, smash, smash_por3, smash_por4, lob, chiquita, drop_shot, other`
Modifiers (0..n, semicolon-separated): `off_back_glass, off_side_glass, contrapared, from_outside`.
Decision hints: volley = ball has **not** bounced since the opponent's last hit; bandeja = overhead, low-speed, ball kept short/deep with slice; víbora = sidespin overhead with the racket sweeping behind the head; smash = flat/fast overhead; por3 / por4 = smash intended to bounce out over the side wall / 4 m back mesh; chiquita = soft low shot to the opponents' feet from the back; contrapared = shot played after the ball hit **your own** wall (modifier).

## Rallies
Start = serve contact. End = the frame the point is decided (second bounce, fault, net, out). `winner` ∈ {near, far}; `reason` ∈ {double_bounce, wall_before_floor, net, out, door, hit_player, serve_fault, double_fault, other}; set `uncertain` if the footage cannot decide it.

## Quality control
- 10 % of every labelled video is labelled twice by two people; agreement must be ≥ 95 % within ±2 frames for events and ≥ 0.9 IoU for player boxes. Disagreements go to a third review.
- Every correction batch is exported with the labeller id and tool version.

## Gold set (target)
3 full matches, ≥ 2 different venues/days, each ≥ 25 min, fully labelled on all layers; locked (read-only, hash recorded in `eval/gold_manifest.json`) before the first model evaluation.
