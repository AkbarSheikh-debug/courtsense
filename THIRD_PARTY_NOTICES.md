# Third-party notices

CourtSense's own source code is released under the MIT licence (see [LICENSE](LICENSE)).
It builds on the following third-party software, models and data, which keep their own licences.

## Software

| Component | Licence | Notes |
|---|---|---|
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | Python dependency used for player, ball and court-keypoint detection. |
| [PyTorch](https://pytorch.org) | BSD-3-Clause | |
| [ONNX Runtime](https://onnxruntime.ai) | MIT | |
| [three.js](https://threejs.org) (`web/static/vendor`) | MIT | 3D replay in the web app. |
| FastAPI, Uvicorn, NumPy, SciPy, pandas, PyArrow, OpenCV, PyAV, Pillow | BSD / MIT / Apache-2.0 | See each package. |

## Model weights (`models/*.pt`, GitHub release assets and the Docker image)

| File | What it is | Licence |
|---|---|---|
| `yolo11x-pose.pt`, `yolo11x-seg.pt` | Ultralytics YOLO11 COCO pose / segmentation models, unchanged | AGPL-3.0 (Ultralytics) |
| `ball_yolo.pt`, `court_kp.pt`, `court_seg.pt` | YOLO11 models fine-tuned for this project | Fine-tuned from Ultralytics weights: AGPL-3.0. Training data: CC BY 4.0 (below) |
| `ball_tracknet.pt` | TrackNet-style ball heatmap network trained for this project | MIT; trained on PadelTracker100 (CC BY 4.0) |
| `events.pt`, `shots.pt`, `side.pt`, `overhead.pt` | small hit / stroke classifiers trained for this project | MIT; trained on PadelTracker100 (CC BY 4.0) |

If you need to use the YOLO-based parts in a closed-source product, check Ultralytics' licensing terms.

## Datasets used for training (attribution, CC BY 4.0)

- **PadelTracker100**, Zenodo record 14653706: https://zenodo.org/records/14653706 (CC BY 4.0)
- Roboflow Universe: https://universe.roboflow.com/awecesar/padel-ball-detection-i1vvv — CC BY 4.0, 8838 imgs
- Roboflow Universe: https://universe.roboflow.com/padel-ll7pp/padel-dataset — CC BY 4.0, 9156 imgs
- Roboflow Universe: https://universe.roboflow.com/padel-rbqpp/padel-detection-5 — CC BY 4.0, 5267 imgs
- Roboflow Universe: https://universe.roboflow.com/padel1/padel-tennis-ball-detection-1hz4l — CC BY 4.0, 1000 imgs
- Roboflow Universe: https://universe.roboflow.com/tennisballs/padel-balls — CC BY 4.0, 383 imgs
- Roboflow Universe: https://universe.roboflow.com/nicolai-hoirup-nielsen/padel-qkqun — CC BY 4.0, 277 imgs
- Roboflow Universe: https://universe.roboflow.com/padel-analyzer/padel-balls-6lp8r — CC BY 4.0, 116 imgs
- Roboflow Universe: https://universe.roboflow.com/yolo-data-labeling/padel-wpt-10videos — CC BY 4.0, 1545 imgs
- Roboflow Universe: https://universe.roboflow.com/perso-ayjgj/paddle-insights — CC BY 4.0, 1087 imgs
- Roboflow Universe: https://universe.roboflow.com/kayenga-campos/padel-tracking-objects — CC BY 4.0, 855 imgs
- Roboflow Universe: https://universe.roboflow.com/giuseppe-paolini-xj6ip/padel-players-detection-on-yolov4-tiny — CC BY 4.0, 689 imgs
- Roboflow Universe: https://universe.roboflow.com/general-pmycw/padel_court_keypoints — CC BY 4.0, 452 imgs
- Roboflow Universe: https://universe.roboflow.com/plaimaker/padel-specific-key-point — CC BY 4.0, 501 imgs
- Roboflow Universe: https://universe.roboflow.com/luffy-ivkp7/padel_court-k0xne — CC BY 4.0, 252 imgs
- Roboflow Universe: https://universe.roboflow.com/janiek/padel-yxkac — CC BY 4.0, 238 imgs

The optional Roboflow Universe models used by `tools/rf_fetch_models.py` are not redistributed here.
Fetch them yourself with your own Roboflow API key; they remain under their authors' licences.
