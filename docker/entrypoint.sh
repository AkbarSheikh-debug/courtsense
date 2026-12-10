#!/bin/sh
# CourtSense container entrypoint.
set -e
# let ONNX Runtime find the CUDA/cuDNN libraries that ship with the PyTorch wheels
NV=$(python -c "import glob, os, site; print(':'.join(sorted(glob.glob(os.path.join(site.getsitepackages()[0], 'nvidia', '*', 'lib')))))")
export LD_LIBRARY_PATH="${NV}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# optional: with your own Roboflow key, fetch the Roboflow Universe padel models once (better auto calibration)
if [ -n "$ROBOFLOW_API_KEY" ] && [ ! -f models/roboflow/court_corners/weights.onnx ]; then
  echo "fetching Roboflow models (ROBOFLOW_API_KEY is set) ..."
  python tools/rf_fetch_models.py || echo "warning: Roboflow model download failed; continuing without them"
fi
exec python -m courtsense "$@"
