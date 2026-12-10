"""Neural narration with Kokoro (offline): says.json -> wav/<id>.wav (24 kHz int16) + wav/durations.json.
usage: python tts.py <model.onnx> <voices.bin> [voice] [speed]"""
import json, sys, wave
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

D = Path(__file__).parent
model, voices = sys.argv[1], sys.argv[2]
voice = sys.argv[3] if len(sys.argv) > 3 else "af_heart"
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
k = Kokoro(model, voices)
out = D / "wav"; out.mkdir(exist_ok=True)
durs = {}
for line in json.loads((D / "says.json").read_text(encoding="utf-8")):
    x, sr = k.create(line["say"], voice=voice, speed=speed, lang="en-us")
    x = np.asarray(x, np.float32)
    nz = np.flatnonzero(np.abs(x) > 0.01)                     # trim leading/trailing silence
    if len(nz):
        x = x[max(0, nz[0] - int(0.03 * sr)): nz[-1] + int(0.12 * sr)]
    with wave.open(str(out / f"{line['id']}.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    durs[line["id"]] = round(len(x) / sr, 3)
    print(f"{line['id']:10s} {durs[line['id']]:5.2f}s")
(out / "durations.json").write_text(json.dumps(durs))
print("total", round(sum(durs.values()), 1), "s")
