"""Does delaying protect the goal? What the attack does until the end of its possession (exploratory).

For every episode of :func:`bodystates.retreat.episodes` we follow the attacking
team's possession (consecutive SkillCorner ``player_possession`` events of the
same team) from the start of the episode, for at most ``horizon_s`` seconds, and
record when the attack first **shoots**, first has the ball **in the box**, when
the defending team **recovers** the ball, and the **EPV** reached (SkillCorner's
``possession_epv_for_end``) by each instant. Coordinates are normalised so that
the attack goes towards +x.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import match, outcomes
from .duel import first_in

POSE_FPS = 25
BOX_DEPTH, BOX_HALF_WIDTH = 16.5, 20.16
TIMES = (2.0, 4.0, 6.0, 8.0, 10.0)


def in_box(xn, yn, length: float) -> np.ndarray:
    """True where the normalised point (attack towards +x) is inside the penalty area the attack attacks."""
    xn, yn = np.asarray(xn, float), np.asarray(yn, float)
    return (xn >= length / 2 - BOX_DEPTH) & (xn <= length / 2) & (np.abs(yn) <= BOX_HALF_WIDTH)


@lru_cache(maxsize=None)
def _possessions(match_id: int) -> tuple[pd.DataFrame, dict]:
    ev = match.events(match_id)
    pp = (ev[ev.event_type == "player_possession"]
          [["event_id", "player_id", "team_id", "pose_start", "pose_end", "end_type",
            "possession_epv_for_start", "possession_epv_for_end"]]
          .sort_values("pose_start").reset_index(drop=True))
    return pp, {e: i for i, e in enumerate(pp.event_id)}


def possession_record(match_id: int, episodes: pd.DataFrame, horizon_s: float = 10.0, times=TIMES) -> pd.DataFrame:
    """One row per episode: ``t_shot``, ``t_box``, ``t_recovered`` (seconds from the start, NaN if not
    within the window), ``box_at_start``, ``epv_start`` (EPV at the start of the carrier's possession),
    ``epv_gain_<t>`` (highest EPV of the attack's possessions ended by t, minus ``epv_start``),
    ``poss_left_s`` (how long the team possession lasts after the start, capped at the horizon)."""
    pp, row_of = _possessions(match_id)
    pos = outcomes._positions(match_id)
    length, _ = match.pitch_size(match_id)
    starts_of = {int(tm): g.pose_start.to_numpy() for tm, g in pp.groupby("team_id")}
    H = int(round(horizon_s * POSE_FPS))
    rows = []
    for e in episodes.itertuples():
        s = match.attack_sign(match_id, int(e.carrier_team), int(e.period))
        start, end = int(e.start), int(e.start) + H
        i = row_of[e.possession_id]
        team = pp.team_id.iat[i]
        seq = [i]
        while seq[-1] + 1 < len(pp) and pp.team_id.iat[seq[-1] + 1] == team and pp.pose_start.iat[seq[-1] + 1] <= end:
            seq.append(seq[-1] + 1)
        poss = pp.iloc[seq]
        poss_end = int(poss.pose_end.iat[-1])
        # if the next possession is by the same team but beyond the horizon, the team possession is still going on
        nxt = seq[-1] + 1
        still_on = nxt < len(pp) and pp.team_id.iat[nxt] == team
        last = min(end, poss_end) if not still_on else end
        r = {"key": e.key, "poss_left_s": (min(last, end) - start) / POSE_FPS,
             "epv_start": float(pp.possession_epv_for_start.iat[i])}
        # shot
        shots = poss[(poss.end_type == "shot") & (poss.pose_end >= start) & (poss.pose_end <= end)].pose_end.to_numpy()
        r["t_shot"] = (shots.min() - start) / POSE_FPS if len(shots) else np.nan
        # ball in the box: the player in possession, frame by frame
        t_box, box0 = np.nan, False
        for p in poss.itertuples():
            a, b = max(int(p.pose_start), start), min(int(p.pose_end), end)
            if b < a or int(p.player_id) not in pos:
                continue
            f, x, y, _ = pos[int(p.player_id)]
            k = (f >= a) & (f <= b)
            inside = in_box(s * x[k], s * y[k], length)
            if inside.any():
                fb = int(f[k][np.argmax(inside)])
                if fb == start:
                    box0 = True
                t_box = (fb - start) / POSE_FPS
                break
        r["t_box"], r["box_at_start"] = t_box, float(box0)
        # ball recovered by the defending team
        f_rec = first_in(starts_of.get(int(e.team_id), []), start + 1, end)
        r["t_recovered"] = (f_rec - start) / POSE_FPS if f_rec is not None else np.nan
        # EPV reached by t
        for t in times:
            done = poss[(poss.pose_end >= start) & (poss.pose_end <= start + int(round(t * POSE_FPS)))]
            v = done.possession_epv_for_end.to_numpy(float)
            v = v[np.isfinite(v)]
            r[f"epv_gain_{t:g}"] = (v.max() - r["epv_start"]) if len(v) and np.isfinite(r["epv_start"]) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
