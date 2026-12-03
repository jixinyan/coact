"""coact_aa.session: the pieces of an episode that need no simulator."""

import numpy as np

from hexashell.geometry import rot_x, rot_z
from hexashell.runtime import card

from coact_aa import session as S


def test_view_axis_is_the_link_axis_along_the_cameras_minus_z():
    link = np.eye(4)
    link[:3, :3] = rot_z(0.3) @ rot_x(-1.0)
    # an OpenGL camera (it looks along its -z) looking along the link's x
    gl = np.eye(4)
    gl[:3, :3] = link[:3, :3] @ np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert S.view_axis(gl, link).tolist() == [1.0, 0.0, 0.0]


def test_system_prompt_comes_from_coact_aa_prompts():
    text = card.system_prompt(S.AASession.prompt_folder(None))
    assert "Astribot S1" in text and "robot.head(pitch=, yaw=)" in text
    assert "ARX" not in text


def test_video_path_is_absolute_for_the_simulator_that_changes_directory(tmp_path, monkeypatch):
    from coact_aa import session as S

    monkeypatch.chdir(tmp_path)
    path = S.video_path("results/rec")
    assert path == str(tmp_path / "results" / "rec" / "video.mp4")
