"""ActiveArena (Astribot S1 humanoid on a RoboTwin snapshot) for HexaShell and CoAct.

Two sides, as HexaShell's RoboTwin bench has them:

- the simulator server (:mod:`.server`, :mod:`.sim`, :mod:`.daemon`) runs in ActiveArena's own Python 3.10
  environment and speaks HexaShell's wire protocol (``open``, ``act``, ``observe``, ``state``, ``close``,
  ``hello`` on a warm server's socket);
- the episode side (:mod:`.session`, :mod:`.host`, :mod:`.rig`, :mod:`.kinematics`, :mod:`.proxy`) runs
  in HexaShell's environment and drives the S1's arms with HexaShell's own motion code, unmodified.

:mod:`.protocol` is shared by both and imports nothing but the standard library.
"""

import os as _os

# RENDER_GPU (an nvidia-smi index) is the card the simulator renders on; the runtime reads it under its own names
if _os.environ.get("RENDER_GPU"):
    _os.environ["HEXA_EGL_DEVICE"] = _os.environ["HEXASHELL_EGL_DEVICE"] = _os.environ["RENDER_GPU"]
