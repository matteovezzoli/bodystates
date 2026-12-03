"""Recognising the retreating defender's choice (facing the play or runs back) from positions alone.

Part three of ``docs/PLAN_3B.md``. The features use only what tracking data give:
positions of the players over time and their position group. They are computed
from displacements over fixed windows in seconds (0.4 s before and after the start
of the episode), so that they do not depend on the frame rate. Coordinates are
normalised so that the attack goes towards +x: the defender's own goal is at +x.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import match, outcomes

POSE_FPS = 25
WINDOW_S = 0.4
FEATURES = ["speed_post", "speed_pre", "speed_change", "angle_to_goal", "reversal", "angle_from_carrier",
            "across_share", "bend", "dist_carrier", "carrier_speed_goal", "closing", "goal_dist", "abs_y",
            "central_defender", "full_back", "midfielder"]


def angle_between(u, v) -> float:
    """Angle in degrees (0–180) between two 2-D vectors; NaN if one of them is (almost) zero."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.hypot(*u), np.hypot(*v)
    if nu < 1e-6 or nv < 1e-6:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0))))


def features(match_id: int, episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per episode with the positional features of the plan (see ``FEATURES``)."""
    pos = outcomes._positions(match_id)
    length, _ = match.pitch_size(match_id)
    group = match.players_info(match_id).set_index("player_id").group
    w = int(round(WINDOW_S * POSE_FPS))
    rows = []
    for e in episodes.itertuples():
        s = match.attack_sign(match_id, int(e.carrier_team), int(e.period))
        f0 = int(e.start)

        def at(pid, f):
            return np.array(outcomes._xy(pos, int(pid), f)[:2]) * s

        d_pre, d0, d_mid, d_post = at(e.defender_id, f0 - w), at(e.defender_id, f0), at(e.defender_id, f0 + w // 2), at(e.defender_id, f0 + w)
        c0, c_post = at(e.carrier_id, f0), at(e.carrier_id, f0 + w)
        v_pre, v_post, v_car = (d0 - d_pre) / WINDOW_S, (d_post - d0) / WINDOW_S, (c_post - c0) / WINDOW_S
        away = d0 - c0                                   # from the carrier to the defender
        sp_post, sp_pre = float(np.hypot(*v_post)), float(np.hypot(*v_pre))
        axis = away / max(float(np.hypot(*away)), 1e-6)
        across = np.array([-axis[1], axis[0]])
        dist0, dist_post = float(np.hypot(*away)), float(np.hypot(*(d_post - c_post)))
        g = group.get(int(e.defender_id), "")
        rows.append({"key": e.key, "speed_post": sp_post, "speed_pre": sp_pre, "speed_change": sp_post - sp_pre,
                     "angle_to_goal": angle_between(v_post, (1.0, 0.0)), "reversal": angle_between(v_post, v_pre),
                     "angle_from_carrier": angle_between(v_post, away),
                     "across_share": abs(float(v_post @ across)) / sp_post if sp_post > 1e-6 else np.nan,
                     "bend": angle_between(d_mid - d0, d_post - d_mid),
                     "dist_carrier": dist0, "carrier_speed_goal": float(v_car[0]), "closing": (dist_post - dist0) / WINDOW_S,
                     "goal_dist": length / 2 - float(d0[0]), "abs_y": abs(float(d0[1])),
                     "central_defender": float(g == "Central Defender"), "full_back": float(g == "Full Back"),
                     "midfielder": float(g == "Midfield")})
    return pd.DataFrame(rows)
