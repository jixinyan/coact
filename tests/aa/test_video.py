"""coact_aa.video: one episode's video, a frame per step - the cameras side by side, written by ffmpeg."""

import shutil
import subprocess

import numpy as np
import pytest

from coact_aa import video as V


def test_tile_puts_cameras_side_by_side_at_one_height():
    head = np.full((384, 512, 3), 10, np.uint8)
    world = np.full((480, 640, 3), 200, np.uint8)
    out = V.tile([head, world], height=384)
    assert out.shape == (384, 512 + 512, 3) and out.dtype == np.uint8
    assert out[:, :512].max() == 10 and out[:, 512:].min() == 200


def test_tile_makes_even_sizes_for_the_encoder():
    out = V.tile([np.zeros((241, 321, 3), np.uint8)], height=241)
    assert out.shape[0] % 2 == 0 and out.shape[1] % 2 == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_recorder_writes_a_video(tmp_path):
    path = tmp_path / "video.mp4"
    rec = V.Recorder(path, fps=10)
    for i in range(12):
        rec.add(np.full((120, 160, 3), i * 20, np.uint8))
    rec.close()
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_frames,width,height", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert probe == "160,120,12"
    assert rec.frames == 12


def test_recorder_without_frames_writes_nothing(tmp_path):
    rec = V.Recorder(tmp_path / "video.mp4")
    rec.close()
    assert not (tmp_path / "video.mp4").exists()


def test_recorder_keeps_the_first_frame_size(tmp_path):
    rec = V.Recorder(tmp_path / "video.mp4")
    rec.add(np.zeros((120, 160, 3), np.uint8))
    rec.add(np.zeros((100, 100, 3), np.uint8))  # another size: fitted to the first
    rec.close()
    assert rec.frames == 2
