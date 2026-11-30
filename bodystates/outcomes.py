"""Outcomes of study 3b (``docs/PLAN_3B.md``): what the attack does in the H seconds after an episode starts.

**Main outcome: metres gained towards the defended goal with the ball controlled
by the attack.** From the start of the episode we follow the chain of
possessions of the attacking team (SkillCorner ``player_possession`` events):

* the carrier keeps the ball: we follow him;
* he completes a pass to a teammate within H: we follow the teammate;
* a pass is still in the air when H runs out: we stop where it was played
  (the flight does not count until someone receives it);
* the ball is lost (unsuccessful pass, possession lost, shot, clearance, foul
  suffered, or the next possession belongs to the other team): we stop at the
  **last point where the attack controlled it**. A pass labelled unsuccessful
  stops the chain even if a teammate later gets the ball back.

The gain is the x of the last controlling player at the last controlled frame
minus the x of the carrier at the start, measured towards the goal the attack
attacks. Lower = the defender slowed the attack more.

The chain logic is in :func:`follow_chain` (no data needed, unit-tested);
:func:`controlled_gain` applies it to the episodes of a match. Positions come
from the tracking (25 fps, raw pitch coordinates).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import match

POSE_FPS = 25
STOP_LABEL = {"pass": "unsuccessful pass", "possession_loss": "possession lost", "shot": "shot",
              "foul_suffered": "foul suffered", "clearance": "clearance"}


def follow_chain(poss: pd.DataFrame, first: int, start_frame: int, horizon_frames: int,
                 keep_if_regained: bool = False) -> dict:
    """Follow the attack's possessions from row `first` of `poss` until the horizon or a stop.

    `poss` has one row per possession, sorted by ``pose_start``, with columns
    ``player_id``, ``team_id``, ``pose_start``, ``pose_end``, ``end_type``,
    ``pass_outcome`` (and optionally ``pass_range``). Returns the steps
    (player, first and last controlled frame), their rows in `poss`, the reason the chain stopped,
    the number of completed passes and whether a long pass was played.

    With ``keep_if_regained`` (alternative rule, for comparison only) an
    unsuccessful pass does not stop the chain when the next possession, within
    the horizon, belongs to a teammate.
    """
    end = start_frame + horizon_frames
    team = poss.team_id.iat[first]
    starts = poss.pose_start.to_numpy()
    steps, rows, n_passes, long_pass = [], [], 0, False
    i = first
    while True:
        p = poss.iloc[i]
        a, b = max(int(p.pose_start), start_frame), min(int(p.pose_end), end)
        steps.append((int(p.player_id), a, b))
        rows.append(i)
        if p.pose_end >= end:
            stop = "horizon reached"
            break
        # the possession ended before the horizon: a pass (if any) was played within H
        long_pass |= bool(p.end_type == "pass" and p.get("pass_range", None) == "long")
        nxt = np.flatnonzero(starts > p.pose_end)
        regained = (keep_if_regained and p.end_type == "pass" and nxt.size > 0
                    and starts[nxt[0]] <= end and poss.team_id.iat[nxt[0]] == team)
        if not (p.end_type == "pass" and (p.pass_outcome == "successful" or regained)):
            stop = STOP_LABEL.get(p.end_type, "unknown")
            break
        if nxt.size == 0 or starts[nxt[0]] > end:
            stop = "pass in flight"
            break
        if poss.team_id.iat[nxt[0]] != team:
            stop = "possession lost"
            break
        n_passes += 1
        i = int(nxt[0])
    return {"steps": steps, "rows": rows, "stop": stop, "n_passes": n_passes, "long_pass": long_pass,
            "last_player": steps[-1][0], "last_frame": steps[-1][2]}


@lru_cache(maxsize=None)
def _positions(match_id: int) -> dict:
    """Per player: sorted frames, x, y, detected (read once per match; used for fast lookups)."""
    pl = match.pose_players(match_id)[["frame", "player_id", "x", "y", "detected"]].sort_values(["player_id", "frame"])
    return {int(p): (g.frame.to_numpy(), g.x.to_numpy(np.float64), g.y.to_numpy(np.float64), g.detected.to_numpy(bool))
            for p, g in pl.groupby("player_id")}


@lru_cache(maxsize=None)
def _possessions(match_id: int) -> tuple[pd.DataFrame, dict]:
    ev = match.events(match_id)
    poss = (ev[ev.event_type == "player_possession"]
            [["event_id", "player_id", "team_id", "pose_start", "pose_end", "end_type", "pass_outcome", "pass_range"]]
            .sort_values("pose_start").reset_index(drop=True))
    return poss, {e: i for i, e in enumerate(poss.event_id)}


def _xy(pos: dict, player: int, frame: int, search: int = 12) -> tuple[float, float, bool]:
    """Position of `player` at `frame` (or the nearest frame within `search`, the earlier on ties), and whether he was detected."""
    t = pos.get(int(player))
    if t is None:
        return np.nan, np.nan, False
    f, x, y, det = t
    i = int(np.searchsorted(f, frame))
    if i < len(f) and f[i] == frame:
        j = i
    else:
        cands = [k for k in (i - 1, i) if 0 <= k < len(f) and abs(int(f[k]) - frame) <= search]
        if not cands:
            return np.nan, np.nan, False
        j = min(cands, key=lambda k: abs(int(f[k]) - frame))
    return float(x[j]), float(y[j]), bool(det[j])


def controlled_gain(match_id: int, episodes: pd.DataFrame, horizon_s: float = 3.0,
                    keep_if_regained: bool = False) -> pd.DataFrame:
    """Main outcome for each episode of `episodes` (from :func:`bodystates.retreat.episodes`).

    Coordinates in the output are normalised so that the attack goes towards +x.
    Columns: ``gain_m`` (main outcome), ``carrier_gain_m`` (control 2: the
    carrier only, while he keeps the ball), ``stop``, ``n_passes``,
    ``long_pass`` (control 3), ``seen`` (control 4: first and last controller
    detected by the camera), the start and last positions and the steps.
    """
    poss, row_of = _possessions(match_id)
    pos = _positions(match_id)
    horizon = int(round(horizon_s * POSE_FPS))
    out = []
    for e in episodes.itertuples():
        sign = match.attack_sign(match_id, int(e.carrier_team), int(e.period))
        c = follow_chain(poss, row_of[e.possession_id], int(e.start), horizon, keep_if_regained)
        x0, y0, seen0 = _xy(pos, int(e.carrier_id), int(e.start))
        xd, yd, _ = _xy(pos, int(e.defender_id), int(e.start))
        x1, y1, seen1 = _xy(pos, c["last_player"], c["last_frame"])
        pc, _, fc = c["steps"][0]
        xc, _, _ = _xy(pos, pc, fc)
        steps = [(p, a, b, *[sign * v for v in _xy(pos, p, a)[:2]], *[sign * v for v in _xy(pos, p, b)[:2]])
                 for p, a, b in c["steps"]]
        out.append({"key": e.key, "gain_m": sign * (x1 - x0), "carrier_gain_m": sign * (xc - x0),
                    "stop": c["stop"], "n_passes": c["n_passes"], "long_pass": c["long_pass"],
                    "seen": seen0 and seen1, "last_s": (c["last_frame"] - e.start) / POSE_FPS,
                    "x0": sign * x0, "y0": sign * y0, "x1": sign * x1, "y1": sign * y1,
                    "xd": sign * xd, "yd": sign * yd, "steps": steps})
    return pd.DataFrame(out)
