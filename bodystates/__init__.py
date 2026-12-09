"""bodystates: the body states of every football player from SkillCorner Body Pose.

For every player and frame (25 fps): how he moves (``still``, ``forward``,
``sideways``, ``backward``: the chest relative to the run), where his chest
points (``ball``, ``side``, ``back``) and where his head points (``ball``,
``away``), each ``unknown`` when the pose is missing or unreliable.

The front door::

    import bodystates as bs

    bs.download(1925299)                 # once per match: open data + pose (~630 MB), then bs.prepare
    s = bs.body_states(1925299)          # player x frame: move, facing, gaze, angles, speed, position
    runs = bs.episodes(s, "move", 10)    # continuous stretches in the same way of moving, >= 0.4 s
    gaze = bs.gaze_profile(s)            # time on the ball, gaze switches and Jordet scans per second

Where the data are read from and written to: :mod:`bodystates.paths` (``BODYSTATES_DATA`` or
:func:`set_data_dir`). :func:`prepare` alone turns a pose archive already on disk into the parquet tables.

Other modules (imported on demand):
    match     match metadata, events, players and loading of derived tables
    pose      body orientation (torso, head, hips) from the 29 pose joints
    motion    run direction and speed from positions
    geometry  angles, bearings and circular statistics
    extract   streaming reader of the pose archives (read_frames for single frames)
    fetch     download from the official sources (download)
    viewer    3D viewer of clips (three.js page): every player's body and body states
    viz       static figures (matplotlib)
The study of the first defender who retreats (delaying or running back) and its statistics:
    retreat, outcomes, duel, danger, stats, from_tracking
"""

from .extract import prepare
from .fetch import download
from .paths import POSE_MATCHES, set_data_dir
from .states import (FACING_STATES, GAZE_STATES, MOVE_STATES, UNKNOWN, body_states, episodes, gaze_profile,
                     gaze_switches, scans)

__version__ = "0.1.0"

__all__ = ["download", "prepare", "body_states", "episodes", "gaze_profile", "gaze_switches", "scans", "set_data_dir",
           "POSE_MATCHES", "MOVE_STATES", "FACING_STATES", "GAZE_STATES", "UNKNOWN", "__version__"]
