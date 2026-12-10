"""Assemble the recorded tour: screencast frames -> 30 fps H.264, narration + synthesised music bed + whooshes -> AAC."""
import bisect, json, sys, wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

D = Path(__file__).parent
OUT = Path(sys.argv[1])
FPS, SR = 30, 48000
tl = json.loads((D / "timeline.json").read_text())
frames, marks = tl["frames"], tl["marks"]
lat = float(np.median([f[2] - f[0] for f in frames]))       # Date.now() vs frame clock
t0 = frames[0][0]
fts = [f[0] - t0 for f in frames]
mk = {m["id"]: (m["t"] - lat - t0, m["dur"]) for m in marks}
T = mk["end"][0] + 0.3
N = int(T * SR)
print(f"duration {T:.1f}s, {len(frames)} frames, latency {lat*1000:.0f} ms")

# ---------------------------------------------------------------- audio
def read_wav(p):
    with wave.open(str(p)) as w:
        sr, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    return np.interp(t_new, np.arange(len(x)) / sr, x).astype(np.float32)

voice = np.zeros(N, np.float32)
for m in marks:
    p = D / "wav" / f"{m['id']}.wav"
    if not p.exists():
        continue
    x = read_wav(p); x *= 0.92 / (np.abs(x).max() + 1e-6)
    s = int(max(0, mk[m["id"]][0] + 0.15) * SR)
    voice[s:s + len(x)] += x[: max(0, N - s)]

t = np.arange(N) / SR
note = lambda n: 440.0 * 2 ** ((n - 69) / 12)
prog = [(57, [57, 60, 64]), (53, [53, 57, 60]), (48, [48, 52, 55]), (55, [55, 59, 62])]   # Am F C G
bar = 4.0
music = np.zeros(N, np.float32)
for i in range(int(T / bar) + 1):
    root, tri = prog[i % 4]
    a, b = int(i * bar * SR), min(N, int((i + 1) * bar * SR + 1.2 * SR))
    if a >= N:
        break
    tt = t[a:b] - i * bar
    env = np.clip(tt / 1.0, 0, 1) * np.clip((bar + 1.2 - tt) / 1.2, 0, 1)
    pad = sum(np.sin(2 * np.pi * note(n + 12) * (1 + d) * tt) for n in tri for d in (-0.0015, 0.0015)) / 6
    pad += 0.25 * sum(np.sin(2 * np.pi * note(n + 24) * tt) for n in tri) / 3
    bass = np.sin(2 * np.pi * note(root - 12) * tt) + 0.3 * np.sin(2 * np.pi * note(root) * tt)
    music[a:b] += (0.055 * pad + 0.045 * bass * np.clip(tt / 0.15, 0, 1) * np.exp(-tt * 0.35)) * env
    arp = [tri[0] + 12, tri[1] + 12, tri[2] + 12, tri[1] + 24, tri[2] + 12, tri[0] + 24, tri[1] + 12, tri[2] + 24]
    for k in range(12):                                       # 8th notes at 90 bpm
        s0 = a + int(k * bar / 12 * SR); s1 = min(N, s0 + int(0.6 * SR))
        if s0 >= N:
            break
        u = t[s0:s1] - t[s0]
        music[s0:s1] += 0.022 * np.sin(2 * np.pi * note(arp[k % 8]) * u) * np.exp(-u * 7) * (1 - np.exp(-u * 400))
# duck under narration, fade in/out
def movavg(x, k):                                            # centred moving average via cumulative sums
    c = np.cumsum(np.pad(x.astype(np.float64), (k // 2 + 1, k - k // 2), mode="edge")); return ((c[k:] - c[:-k]) / k)[: len(x)].astype(np.float32)
act = movavg((np.abs(voice) > 0.02).astype(np.float32), int(0.25 * SR)) > 0.01
duck = movavg(np.where(act, 0.42, 1.0), int(0.35 * SR))
music *= duck * np.clip(t / 2.5, 0, 1) * np.clip((T - t) / 3.0, 0, 1)

def whoosh(at, dur=0.9, gain=0.10):
    s = int(max(0, at) * SR); n = min(int(dur * SR), N - s)
    if n <= 0:
        return
    rng = np.random.default_rng(int(at * 100)); x = rng.standard_normal(n).astype(np.float32)
    u = np.arange(n) / n
    alpha = 0.02 + 0.25 * np.sin(np.pi * u) ** 2               # one-pole low-pass, opening then closing
    y = np.empty(n, np.float32); acc = 0.0
    for i in range(n):
        acc += alpha[i] * (x[i] - acc); y[i] = acc
    env = np.sin(np.pi * np.clip(u * 1.15, 0, 1)) ** 2
    music[s:s + n] += gain * y / (np.abs(y).max() + 1e-6) * env

for cue in ("intro", "pipe1", "open", "show", "outro"):
    whoosh(mk[cue][0] - 0.25)

mix = voice + music
mix = np.tanh(mix * 1.1) / np.tanh(1.1)
stereo = np.stack([mix, mix]).astype(np.float32)

# ---------------------------------------------------------------- mux
OUT.parent.mkdir(parents=True, exist_ok=True)
c = av.open(str(OUT), "w")
vs = None
for codec, opts in (("h264_nvenc", {"preset": "p6", "cq": "26", "rc": "vbr", "maxrate": "12M", "bufsize": "24M"}), ("libx264", {"crf": "23", "preset": "medium"})):
    try:
        vs = c.add_stream(codec, rate=FPS); vs.width, vs.height, vs.pix_fmt = 1920, 1080, "yuv420p"; vs.options = opts
        vs.codec_context.open(); break
    except Exception as e:
        print("encoder", codec, "unavailable:", e); c.close(); c = av.open(str(OUT), "w"); vs = None
aus = c.add_stream("aac", rate=SR)
aus.layout = "stereo"; aus.bit_rate = 192000
print("video encoder:", vs.codec_context.name)

nV = int(T * FPS); last_j, arr = -1, None
apos, CH = 0, 1024
for i in range(nV):
    tv = i / FPS
    j = max(0, bisect.bisect_right(fts, tv) - 1)
    if j != last_j:
        arr = np.asarray(Image.open(D / "frames" / frames[j][1]).convert("RGB").resize((1920, 1080)))
        last_j = j
    fade = min(1.0, tv / 0.8, (T - tv) / 1.2)
    a = arr if fade >= 1 else (arr.astype(np.float32) * max(0.0, fade)).astype(np.uint8)
    vf = av.VideoFrame.from_ndarray(a, format="rgb24"); vf.pts = i
    for p in vs.encode(vf):
        c.mux(p)
    while apos < min(N, int((i + 1) / FPS * SR)):           # interleave audio
        chunk = stereo[:, apos:apos + CH]
        if chunk.shape[1] < CH:
            chunk = np.pad(chunk, ((0, 0), (0, CH - chunk.shape[1])))
        af = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk), format="fltp", layout="stereo"); af.sample_rate = SR; af.pts = apos
        for p in aus.encode(af):
            c.mux(p)
        apos += CH
    if i % 900 == 0:
        print(f"  {tv:.0f}s")
for p in vs.encode():
    c.mux(p)
for p in aus.encode():
    c.mux(p)
c.close()
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
