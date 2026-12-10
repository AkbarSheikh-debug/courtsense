"""Train the court keypoint model (YOLO11-pose, 10 floor keypoints) -> models/court_kp.pt.

  python training/build_court_kp.py && python training/train_court_kp.py --epochs 150
Auto calibration uses it (together with the Roboflow court-box model) as soon as the file exists.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(a.model)
    m.train(data=str(ROOT / "data/datasets/court_kp/data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            project=str(ROOT / "runs/court_kp"), name="v1", exist_ok=True, degrees=3, translate=0.05, scale=0.25,
            mosaic=0.0, fliplr=0.5, patience=40, workers=4)
    best = ROOT / "runs/court_kp/v1/weights/best.pt"
    if best.exists():
        shutil.copy2(best, ROOT / "models/court_kp.pt")
        print("installed models/court_kp.pt")


if __name__ == "__main__":
    main()
