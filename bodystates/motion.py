"""Where players run, from positions only: the proxy most models use for body orientation.

The run direction is the heading of the displacement over the last
``window_s`` seconds (the same window used to average the torso), so at frame t
it describes the movement *up to* t, as a model working on tracking would see it.
Below ``MIN_SPEED`` a player is practically standing and the direction is noise.

Positions in the pose tables are SkillCorner tracking interpolated to 25 fps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POSE_FPS = 25
WINDOW_S = 0.4
#: Below this speed (m/s) the run direction is treated as undefined.
MIN_SPEED = 1.0


def run_table(players: pd.DataFrame, window_s: float = WINDOW_S) -> pd.DataFrame:
    """Run heading and speed for every row of a players table.

    Args:
        players: Players table of :func:`bodystates.match.pose_players` (or a
            slice holding consecutive frames per player).
        window_s: Length of the displacement window.

    Returns:
        Columns ``run_deg`` and ``run_speed`` aligned with `players`; NaN where
        the player has no position exactly ``window_s`` earlier.
    """
    w = int(round(window_s * POSE_FPS))
    g = players.groupby("player_id", sort=False)
    dx = players.x - g.x.shift(w)
    dy = players.y - g.y.shift(w)
    ok = (players.frame - g.frame.shift(w)) == w
    return pd.DataFrame({
        "run_deg": np.degrees(np.arctan2(dy, dx)).where(ok),
        "run_speed": (np.hypot(dx, dy) / window_s).where(ok),
    }, index=players.index)
