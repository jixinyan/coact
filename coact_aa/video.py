"""One episode's video, as ActiveArena's own evaluation writes it (``script/eval_policy.py``): a frame per step,
10 frames a second, H.264 through ffmpeg - here the robot's head camera and fixed cameras on the scene side by
side.

Runs in the simulator's process (:mod:`.sim`), which writes the file into the episode's record.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

FPS = 10
HEIGHT = 384


def _even(n: int) -> int:
    return n - (n % 2)


def tile(images, height: int = HEIGHT) -> np.ndarray:
    """RGB pictures scaled to one height and put side by side (even width and height, as yuv420p wants)."""
    import cv2

    h = _even(int(height))
    parts = []
    for image in images:
        image = np.asarray(image)[..., :3]
        w = max(2, int(round(image.shape[1] * h / image.shape[0])))
        parts.append(cv2.resize(np.ascontiguousarray(image), (w, h), interpolation=cv2.INTER_AREA)
                     if image.shape[:2] != (h, w) else image)
    out = np.concatenate(parts, axis=1)
    return np.ascontiguousarray(out[:, :_even(out.shape[1])].astype(np.uint8))


def ffmpeg() -> str:
    found = shutil.which("ffmpeg") or str(Path(sys.prefix) / "bin" / "ffmpeg")
    return found


class Recorder:
    """Frames to an mp4; the first frame fixes the size (later ones are fitted to it).  Fragmented, so a file
    cut off by a killed process still plays."""

    def __init__(self, path, fps: int = FPS):
        self.path = Path(path)
        self.fps = int(fps)
        self.size: tuple[int, int] | None = None
        self.frames = 0
        self._proc: subprocess.Popen | None = None

    def add(self, frame) -> None:
        frame = np.asarray(frame, np.uint8)[..., :3]
        if self._proc is None:
            frame = tile([frame], height=frame.shape[0])
            self.size = (frame.shape[1], frame.shape[0])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._proc = subprocess.Popen(
                [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                 f"{self.size[0]}x{self.size[1]}", "-framerate", str(self.fps), "-i", "-", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", "-movflags", "+frag_keyframe+empty_moov", str(self.path)],
                stdin=subprocess.PIPE)
        elif (frame.shape[1], frame.shape[0]) != self.size:
            import cv2

            frame = cv2.resize(np.ascontiguousarray(frame), self.size, interpolation=cv2.INTER_AREA)
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1

    def close(self) -> None:
        if self._proc is not None:
            proc, self._proc = self._proc, None
            proc.stdin.close()
            proc.wait()
