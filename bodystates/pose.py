"""Body orientation from SkillCorner Body Pose joints.

Three ground-plane headings per player and frame, in degrees in (-180, 180],
0 = +x of the pitch, counter-clockwise positive (the convention of SkillCorner's
``src/features/pose_orientation.py``):

* torso: the left->right shoulder axis rotated +90 deg (where the chest faces);
* head:  from the midpoint of the ears to the nose (where the face points);
* hips:  the left->right hip axis rotated +90 deg.

Only x and y are used: z is relative to the player's centroid, not the pitch.

Extraction stores the raw angles together with the worst p90 error of the joints
behind them, so reliability gates are applied (and varied) at analysis time with
:func:`reliable_headings`, not baked into the data.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .geometry import angdiff

#: Anatomically plausible widths (m); outside them the pose has collapsed or
#: stretched and the angle is noise even though the maths succeeds.
SHOULDER_WIDTH_M = (0.15, 0.60)
HIP_WIDTH_M = (0.10, 0.50)
#: Below this ground-plane length (m) the ears->nose vector has no direction
#: (head seen from straight above or below, or a collapsed face).
MIN_HEAD_VECTOR_M = 0.02

#: Default accuracy gate on the worst joint behind an angle. Joints are
#: typically 7-15 cm; 15 keeps most frames.
MAX_ERR_CM = 15.0
#: Head turned further than this from the torso is anatomically implausible
#: (neck rotation is ~70-80 deg each way): treat it as a flipped estimate.
MAX_HEAD_TORSO_DEG = 100.0

#: Columns produced by :func:`orientation`, in order.
FIELDS = ("torso_deg", "torso_err", "head_deg", "head_err",
          "hip_deg", "hip_err", "stance_m", "stance_err")

NAN = float("nan")


def _err(*joints: dict) -> float:
    return max((j.get("p90_mae_cm") or math.inf) for j in joints)


def _axis_heading(left: dict, right: dict, width: tuple[float, float]) -> float:
    """Heading of the left->right axis rotated +90 deg, NaN if implausible."""
    lx, ly = left["xyz"][0], left["xyz"][1]
    rx, ry = right["xyz"][0], right["xyz"][1]
    if not width[0] <= math.hypot(rx - lx, ry - ly) <= width[1]:
        return NAN
    return math.degrees(math.atan2(rx - lx, -(ry - ly)))


def orientation(joints: dict) -> tuple[float, ...]:
    """Raw headings and their joint errors for one player in one frame.

    Args:
        joints: The ``joints`` dict of one ``player_data`` entry (not None).

    Returns:
        Values for :data:`FIELDS`. An angle is NaN when its joints are missing
        or the geometry is degenerate; errors are inf when SkillCorner gives none.
    """
    missing = (NAN, math.inf)
    ls, rs = joints.get("lShoulder"), joints.get("rShoulder")
    torso = (_axis_heading(ls, rs, SHOULDER_WIDTH_M), _err(ls, rs)) if ls and rs else missing

    nose, le, re = joints.get("nose"), joints.get("lEar"), joints.get("rEar")
    head = missing
    if nose and le and re:
        vx = nose["xyz"][0] - (le["xyz"][0] + re["xyz"][0]) / 2
        vy = nose["xyz"][1] - (le["xyz"][1] + re["xyz"][1]) / 2
        angle = math.degrees(math.atan2(vy, vx)) if math.hypot(vx, vy) > MIN_HEAD_VECTOR_M else NAN
        head = (angle, _err(nose, le, re))

    lh, rh = joints.get("lHip"), joints.get("rHip")
    hips = (_axis_heading(lh, rh, HIP_WIDTH_M), _err(lh, rh)) if lh and rh else missing

    la, ra = joints.get("lAnkle"), joints.get("rAnkle")
    stance = missing
    if la and ra:  # distance between the ankles: how open the feet are
        stance = (math.hypot(la["xyz"][0] - ra["xyz"][0], la["xyz"][1] - ra["xyz"][1]), _err(la, ra))

    return (*torso, *head, *hips, *stance)


def reliable_headings(players: pd.DataFrame, max_err_cm: float = MAX_ERR_CM,
                      max_head_torso_deg: float = MAX_HEAD_TORSO_DEG) -> pd.DataFrame:
    """Gate the raw angles of a players table.

    Args:
        players: Table from :mod:`bodystates.extract` (or a slice of it).
        max_err_cm: Accuracy gate on the worst joint behind each angle.
        max_head_torso_deg: Head-torso rotation above which the head is dropped.

    Returns:
        Columns ``torso``, ``head``, ``hips`` aligned with `players`, NaN where
        unreliable. The head also requires a reliable torso, as a sanity check
        that the whole upper-body pose is sound.
    """
    torso = players.torso_deg.where(players.torso_err <= max_err_cm)
    head = players.head_deg.where((players.head_err <= max_err_cm) & torso.notna())
    head = head.where(np.abs(angdiff(head, torso)) <= max_head_torso_deg)
    hips = players.hip_deg.where(players.hip_err <= max_err_cm)
    return pd.DataFrame({"torso": torso, "head": head, "hips": hips}, index=players.index)


def smooth_headings(players: pd.DataFrame, max_err_cm: float = MAX_ERR_CM,
                    frames: int = 5, columns=("torso", "head")) -> pd.DataFrame:
    """Reliable headings (`columns` among torso, head, hips), circularly smoothed per player.

    Raw headings jitter by a few degrees from frame to frame, which becomes
    tens of degrees per second if differentiated. Each heading is replaced by
    the circular mean of the reliable values in a centred window of `frames`
    (5 = 0.2 s); a window whose mean resultant length is below 0.5 (the frames
    disagree) gives NaN rather than an arbitrary direction.

    `players` must hold consecutive frames per player (as the players table does).
    """
    h = reliable_headings(players, max_err_cm)
    out = {}
    for col in columns:
        rad = np.radians(h[col].astype(float))
        roll = lambda s: s.rolling(frames, center=True, min_periods=1).mean()  # noqa: E731
        c = np.cos(rad).groupby(players.player_id).transform(roll)
        s = np.sin(rad).groupby(players.player_id).transform(roll)
        out[col] = pd.Series(np.degrees(np.arctan2(s, c)), index=players.index).where(np.hypot(c, s) > 0.5)
    return pd.DataFrame(out, index=players.index)
