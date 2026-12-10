"""Download the CourtSense model weights from the GitHub release into models/.

  python tools/fetch_weights.py            # all weights
  python tools/fetch_weights.py --tag v1.0.0 --only ball_tracknet.pt court_kp.pt

The Docker image already contains them; this is for local (non-Docker) installs.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

REPO = "AkbarSheikh-debug/courtsense"
WEIGHTS = ["ball_tracknet.pt", "ball_yolo.pt", "court_kp.pt", "court_seg.pt", "events.pt", "shots.pt", "side.pt", "overhead.pt",
           "yolo11x-pose.pt", "yolo11x-seg.pt"]
MODELS = Path(__file__).resolve().parents[1] / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0.0")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    for name in a.only or WEIGHTS:
        dst = MODELS / name
        if dst.exists() and not a.force:
            print(f"ok    {name} (exists)")
            continue
        url = f"https://github.com/{REPO}/releases/download/{a.tag}/{name}"
        print(f"get   {name} ...", end="", flush=True)
        tmp = dst.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:  # noqa: BLE001
            print(f" failed: {e}")
            tmp.unlink(missing_ok=True)
            sys.exit(1)
        tmp.replace(dst)
        print(f" {dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
