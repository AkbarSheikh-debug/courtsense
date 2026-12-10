"""Fine-tune a YOLO11 single-class ball detector on data/datasets/ball_yolo.

  python training/train_yolo_ball.py --model yolo11s.pt --epochs 80 --imgsz 640 --batch 32

Result: runs/ball_yolo/<name>/weights/best.pt -> copy to models/ball_yolo.pt (done automatically).
The pipeline picks models/ball_yolo.pt up as the `yolo` ball backend as soon as it exists.
Inference runs on 640-px tiles of the native-resolution frame, matching the training scale.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true", help="continue runs/ball_yolo/<name>/weights/last.pt")
    a = ap.parse_args()

    from ultralytics import YOLO
    last = ROOT / f"runs/ball_yolo/{a.name}/weights/last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        install(a.name)
        return
    model = YOLO(a.model)
    model.train(
        data=str(ROOT / "data/datasets/ball_yolo/data.yaml"),
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
        project=str(ROOT / "runs/ball_yolo"), name=a.name, exist_ok=True,
        # small-object friendly augmentation: no heavy scale-down, keep mosaic, mild HSV
        scale=0.3, mosaic=1.0, close_mosaic=10, hsv_h=0.01, fliplr=0.5, degrees=0.0,
        patience=20, cos_lr=True, amp=True, plots=True,
    )
    install(a.name)


def install(name):
    best = ROOT / f"runs/ball_yolo/{name}/weights/best.pt"
    if best.exists():
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "models/ball_yolo.pt")
        print("installed", ROOT / "models/ball_yolo.pt")


if __name__ == "__main__":
    main()
