"""Train the court-box segmentation model (YOLO11-seg: the four service boxes LL/LR/UL/UR + 'ext') -> models/court_seg.pt.

Data: Roboflow Universe luffy-ivkp7/padel_court-k0xne (CC BY 4.0), downloaded by tools/rf_download.py into
data/raw/roboflow/luffy-ivkp7__padel_court-k0xne. Auto calibration uses this model when the Roboflow ONNX court
model (models/roboflow/court_corners) is not installed.

  python training/train_court_seg.py --epochs 120
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/roboflow/luffy-ivkp7__padel_court-k0xne"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    # absolute data.yaml so ultralytics finds the split folders wherever it is run from
    cfg = ROOT / "runs/court_seg/data.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f"path: {DATA.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                   "names: [LL, LR, UL, UR, ext]\n")
    from ultralytics import YOLO
    m = YOLO(a.model)
    # no horizontal flip: LL/LR and UL/UR are side-specific classes
    m.train(data=str(cfg), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(ROOT / "runs/court_seg"),
            name="v1", exist_ok=True, fliplr=0.0, degrees=3, translate=0.08, scale=0.3, mosaic=0.5, patience=40,
            workers=4)
    best = ROOT / "runs/court_seg/v1/weights/best.pt"
    if best.exists():
        shutil.copy2(best, ROOT / "models/court_seg.pt")
        print("installed models/court_seg.pt")


if __name__ == "__main__":
    main()
