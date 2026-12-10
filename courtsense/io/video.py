"""Video decode (PyAV, exact per-frame timestamps, VFR-safe) and H.264 encode (browser-playable)."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Iterator

import av
import numpy as np


class VideoReader:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with av.open(self.path) as c:
            s = c.streams.video[0]
            self.width = s.codec_context.width
            self.height = s.codec_context.height
            self.fps = float(s.average_rate or s.guessed_rate or 30)
            self.time_base = s.time_base
            n = s.frames
            if not n and s.duration:
                n = int(float(s.duration * s.time_base) * self.fps)
            if not n and c.duration:
                n = int(c.duration / 1e6 * self.fps)
            self.n_frames = int(n or 0)
            self.duration = self.n_frames / self.fps if self.fps else 0.0

    def __len__(self):
        return self.n_frames

    def frames(self, start: int = 0, end: int | None = None, step: int = 1,
               max_side: int = 0) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_s, bgr). Index counts decoded frames from 0 (label spec rule 4)."""
        end = self.n_frames if end is None or end <= 0 else end
        with av.open(self.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            if start > 0:
                # seek a bit early, then decode forward counting by pts
                ts = int((start / self.fps - 1.0) / s.time_base) if start / self.fps > 1.0 else 0
                c.seek(max(ts, 0), stream=s, backward=True, any_frame=False)
            idx = None
            for fr in c.decode(s):
                t = float(fr.pts * s.time_base) if fr.pts is not None else None
                if idx is None:
                    idx = int(round(t * self.fps)) if (t is not None and start > 0) else 0
                else:
                    idx += 1
                if idx < start:
                    continue
                if idx >= end:
                    break
                if (idx - start) % step:
                    continue
                img = fr.to_ndarray(format="bgr24")
                if max_side and max(img.shape[:2]) > max_side:
                    import cv2
                    s_ = max_side / max(img.shape[:2])
                    img = cv2.resize(img, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA)
                yield idx, (t if t is not None else idx / self.fps), img

    def read(self, index: int, max_side: int = 0) -> np.ndarray | None:
        for _, _, img in self.frames(index, index + 1, max_side=max_side):
            return img
        return None

    def sample(self, n: int, start: int = 0, end: int | None = None) -> list[tuple[int, np.ndarray]]:
        end = end or self.n_frames
        idxs = np.linspace(start, max(start, end - 1), n).astype(int)
        out = []
        for i in idxs:
            img = self.read(int(i))
            if img is not None:
                out.append((int(i), img))
        return out


class VideoWriter:
    """H.264 MP4 writer (NVENC if available, else libx264), yuv420p for browser playback."""

    def __init__(self, path: str | Path, fps: float, width: int, height: int, crf: int = 21):
        self.path = str(path)
        self.c = av.open(self.path, "w")
        w, h = width - width % 2, height - height % 2
        self.size = (w, h)
        rate = Fraction(fps).limit_denominator(1001)
        last = None
        for codec, opts in (("h264_nvenc", {"preset": "p5", "cq": str(crf)}),
                            ("libx264", {"crf": str(crf), "preset": "veryfast"}),
                            ("mpeg4", {})):
            try:
                self.s = self.c.add_stream(codec, rate=rate)
                self.s.width, self.s.height = w, h
                self.s.pix_fmt = "yuv420p"
                self.s.options = opts
                self.s.codec_context.open()
                break
            except Exception as e:  # encoder unavailable -> next
                last = e
                try:
                    self.c.close()
                except Exception:
                    pass
                self.c = av.open(self.path, "w")
        else:
            raise RuntimeError(f"no usable encoder: {last}")

    def write(self, bgr: np.ndarray):
        w, h = self.size
        if bgr.shape[1] != w or bgr.shape[0] != h:
            bgr = bgr[:h, :w]
        fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")
        for p in self.s.encode(fr):
            self.c.mux(p)

    def close(self):
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
