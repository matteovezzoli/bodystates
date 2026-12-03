"""The first defender retreating in front of the ball carrier: does he face the play or turn and run?

Definitions (pose clock, 25 fps):

* **carrier**: the player of a SkillCorner ``player_possession`` event, from its
  first to its last frame (the per-frame possession field is filled in only ~20%
  of frames, the events cover every possession).
* **first defender**: among the outfield players of the other team who are
  goal-side of the carrier (between him and their own goal), the closest to the
  carrier, if within ``MAX_DIST_M``.
* **retreating**: the first defender runs at least ``MIN_SPEED`` m/s in a
  direction within ``MAX_RUN_TO_GOAL_DEG`` of his own goal.
* **episode**: consecutive frames with the same possession, the same first
  defender, retreating, at least ``MIN_FRAMES`` long.
* **group** of an episode, from the body state (:mod:`bodystates.states`) in its
  first ``CLASSIFY_FRAMES``: ``runs back`` (running with the chest where he runs,
  ``move == forward``) or ``facing`` (facing the play: ``sideways`` or ``backward``).
  The majority of the known states decides; episodes with fewer than
  ``MIN_KNOWN`` known states in that window are ``unknown``.

Context is measured at the start of the episode only, so nothing that happens
afterwards enters. No outcome is computed here.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import match, states
from .geometry import angdiff

MAX_DIST_M = 15.0
MIN_SPEED = 1.5
MAX_RUN_TO_GOAL_DEG = 60.0
MIN_FRAMES = 10        # 0.4 s
CLASSIFY_FRAMES = 10   # 0.4 s
MIN_KNOWN = 7          # 70% of the classification window (the same share for other windows)
ACCEL_FRAMES = 10      # 0.4 s: the carrier's acceleration towards goal is measured over [start - 0.4 s, start]


@lru_cache(maxsize=None)
def carrier_frames(match_id: int) -> pd.DataFrame:
    """One row per frame with a carrier: frame, possession id, carrier, team and SkillCorner phase."""
    ev = match.events(match_id)
    pp = ev[ev.event_type == "player_possession"]
    rows = [(f, p.event_id, int(p.player_id), int(p.team_id), p.team_in_possession_phase_type)
            for p in pp.itertuples() for f in range(int(p.pose_start), int(p.pose_end) + 1)]
    out = pd.DataFrame(rows, columns=["frame", "possession_id", "carrier_id", "carrier_team", "phase_type"])
    return out.drop_duplicates("frame", keep="last").reset_index(drop=True)


@lru_cache(maxsize=None)
def first_defender_frames(match_id: int, max_dist: float = MAX_DIST_M) -> pd.DataFrame:
    """For every frame with a carrier: the first defender (within `max_dist`), whether he retreats
    (with the main thresholds), his body state and the context."""
    st = states.body_states(match_id)
    cols = ["frame", "player_id", "team_id", "period", "is_gk", "x", "y", "speed", "run_deg", "move",
            "chest_vs_run", "facing", "name", "role", "group"]
    st = st[cols]
    car = carrier_frames(match_id)
    c = car.merge(st.rename(columns={"player_id": "carrier_id", "x": "cx", "y": "cy", "speed": "c_speed",
                                     "run_deg": "c_run"})[["frame", "carrier_id", "cx", "cy", "c_speed", "c_run", "period"]],
                  on=["frame", "carrier_id"], how="inner")
    d = c.merge(st[~st.is_gk], on="frame", suffixes=("", "_d"))
    d = d[d.team_id != d.carrier_team].drop(columns="period_d")
    # the defending team's own goal: they attack +x  ->  own goal at -x
    d_pos = match.attacks_positive(match_id, d.team_id.to_numpy(), d.period.to_numpy())
    d["toward_own_goal"] = np.where(d_pos, -1.0, 1.0)            # sign of x pointing to their own goal
    d["goal_side_m"] = (d.x - d.cx) * d.toward_own_goal          # >0 = defender between carrier and own goal
    d["dist_m"] = np.hypot(d.x - d.cx, d.y - d.cy)
    d = d[(d.goal_side_m > 0) & (d.dist_m <= max_dist)]
    d = d.sort_values(["frame", "dist_m"]).drop_duplicates("frame").reset_index(drop=True)

    own_goal_heading = np.where(d.toward_own_goal > 0, 0.0, 180.0)
    d["run_vs_own_goal"] = np.abs(angdiff(d.run_deg.to_numpy(), own_goal_heading))
    d["retreating"] = (d.speed >= MIN_SPEED) & (d.run_vs_own_goal <= MAX_RUN_TO_GOAL_DEG)

    # context: carrier's speed towards the goal he attacks, his distance from it, cover behind the defender
    attack_heading = np.where(d.toward_own_goal > 0, 0.0, 180.0)  # the carrier attacks the defender's own goal
    d["c_speed_to_goal"] = d.c_speed * np.cos(np.radians(angdiff(d.c_run.to_numpy(), attack_heading)))
    length, _ = match.pitch_size(match_id)
    d["c_dist_to_goal_m"] = length / 2 - d.cx * d.toward_own_goal
    behind = st[~st.is_gk][["frame", "team_id", "x"]].merge(d[["frame", "team_id", "x", "toward_own_goal"]],
                                                          on=["frame", "team_id"], suffixes=("", "_first"))
    behind = behind[(behind.x - behind.x_first) * behind.toward_own_goal > 0.5]
    d["cover_behind"] = d.frame.map(behind.groupby("frame").size()).fillna(0).astype(int)
    d["match_id"] = match_id
    return d


@lru_cache(maxsize=None)
def _speed_to_goal(match_id: int) -> pd.Series:
    """Every player's speed towards the goal his team attacks (m/s), indexed by (player_id, frame)."""
    st = states.body_states(match_id)
    pos = match.attacks_positive(match_id, st.team_id.to_numpy(), st.period.to_numpy())
    v = st.speed.to_numpy(np.float64) * np.cos(np.radians(angdiff(st.run_deg.to_numpy(np.float64),
                                                                   np.where(pos, 0.0, 180.0))))
    return pd.Series(v, index=pd.MultiIndex.from_arrays([st.player_id.to_numpy(), st.frame.to_numpy()]))


@lru_cache(maxsize=None)
def _moves(match_id: int, side: float, back: float) -> pd.DataFrame:
    st = states.body_states(match_id)
    return pd.DataFrame({"frame": st.frame.to_numpy(), "player_id": st.player_id.to_numpy(),
                         "move": states.move_states(st, side, back)})


PRE_FRAMES = 25        # 1 s: the context of the main specification is measured 1 s before the start


@lru_cache(maxsize=None)
def _context_tables(match_id: int):
    """Positions of all players (the carrier can be a goalkeeper) and x of outfield players per frame and team."""
    st = states.body_states(match_id)
    xy = st.set_index(["player_id", "frame"])[["x", "y", "team_id"]].sort_index()
    by_frame = st[~st.is_gk].groupby(["frame", "team_id"]).x.apply(np.asarray)
    return xy, by_frame


def context_at(match_id: int, episodes: pd.DataFrame, offset: int = -PRE_FRAMES) -> pd.DataFrame:
    """The context of each episode measured `offset` frames from its start (default: 1 s before).

    Same definitions as the context at the start (:func:`first_defender_frames`),
    but for the episode's defender and carrier at that frame, whoever was first
    defender then: distance defender-carrier, carrier speed towards goal, carrier
    distance from goal, teammates behind the defender. Decided on 24 November 2026
    after the timing check (notebook 04, section 8): at the start the distance is
    already partly a consequence of how the defender defends.
    """
    xy, by_frame = _context_tables(match_id)
    f = episodes.start.to_numpy() + offset
    c = xy.reindex(pd.MultiIndex.from_arrays([episodes.carrier_id.to_numpy(), f]))
    d = xy.reindex(pd.MultiIndex.from_arrays([episodes.defender_id.to_numpy(), f]))
    sign = np.array([match.attack_sign(match_id, int(ct), int(p)) for ct, p in zip(episodes.carrier_team, episodes.period)])
    length, _ = match.pitch_size(match_id)
    behind =[int(((by_frame.get((fr, tm), np.array([])) - dx) * s > 0.5).sum()) if np.isfinite(dx) else np.nan
              for fr, tm, dx, s in zip(f, episodes.team_id, d.x.to_numpy(), sign)]
    v = _speed_to_goal(match_id).reindex(pd.MultiIndex.from_arrays([episodes.carrier_id.to_numpy(), f])).to_numpy()
    return pd.DataFrame({"key": episodes.key.to_numpy(),
                         "dist_m": np.hypot(c.x.to_numpy() - d.x.to_numpy(), c.y.to_numpy() - d.y.to_numpy()),
                         "c_speed_to_goal": v,
                         "c_dist_to_goal_m": length / 2 - c.x.to_numpy() * sign,
                         "cover_behind": behind})


def episodes(match_id: int, *, side: float = states.SIDE_DEG, back: float = states.BACK_DEG,
             window: int = CLASSIFY_FRAMES, min_speed: float = MIN_SPEED,
             max_angle: float = MAX_RUN_TO_GOAL_DEG, max_dist: float = MAX_DIST_M) -> pd.DataFrame:
    """One row per retreat episode of a first defender, with its group and the context at its start.

    The keyword arguments are the choices of the study's grid (``docs/PLAN_3B.md``):
    body thresholds, window that decides the group (= minimum episode length, in
    frames), minimum speed, maximum angle between the run and the own goal,
    maximum distance from the carrier. The defaults are the main specification.
    """
    min_frames = classify = int(window)
    min_known = -(-MIN_KNOWN * classify // CLASSIFY_FRAMES)          # 70% of the window, rounded up
    d = first_defender_frames(match_id, max_dist)
    if (side, back) != (states.SIDE_DEG, states.BACK_DEG):
        d = d.drop(columns="move").merge(_moves(match_id, side, back), on=["frame", "player_id"], how="left")
    d = d[(d.speed >= min_speed) & (d.run_vs_own_goal <= max_angle)].sort_values("frame")
    new = ((d.frame != d.frame.shift() + 1) | (d.player_id != d.player_id.shift())
           | (d.possession_id != d.possession_id.shift()))
    d = d.assign(ep=new.cumsum())
    rows = []
    for _, g in d.groupby("ep"):
        if len(g) < min_frames:
            continue
        head = g.iloc[:classify]
        known = head.move.astype(str)
        known = known[known.isin(["forward", "sideways", "backward"])]
        if len(known) < min_known:
            group = states.UNKNOWN
        else:
            group = "runs back" if (known == "forward").mean() > 0.5 else "facing"
        s = g.iloc[0]
        rows.append({
            "key": f"{match_id}:{int(s.player_id)}:{int(s.frame)}", "match_id": match_id,
            "possession_id": s.possession_id, "period": int(s.period), "start": int(s.frame), "end": int(g.frame.iloc[-1]),
            "seconds": len(g) / 25, "defender_id": int(s.player_id), "defender": s["name"], "role": s.role,
            "def_group": s.group, "team_id": int(s.team_id), "carrier_id": int(s.carrier_id), "carrier_team": int(s.carrier_team),
            "group": group, "share_sideways": (known == "sideways").mean() if len(known) else np.nan,
            "share_backward": (known == "backward").mean() if len(known) else np.nan,
            "chest_vs_run": float(np.nanmedian(np.abs(head.chest_vs_run))) if head.chest_vs_run.notna().any() else np.nan,
            # context at the start
            "dist_m": s.dist_m, "def_speed": s.speed, "c_speed": s.c_speed, "c_speed_to_goal": s.c_speed_to_goal,
            "c_dist_to_goal_m": s.c_dist_to_goal_m, "cover_behind": int(s.cover_behind), "phase_type": s.phase_type,
        })
    out = pd.DataFrame(rows)
    if len(out):
        # the carrier's acceleration towards goal in the 0.4 s before the start (control against reverse causality)
        v = _speed_to_goal(match_id)
        idx = lambda f: pd.MultiIndex.from_arrays([out.carrier_id.to_numpy(), f])  # noqa: E731
        now = v.reindex(idx(out.start.to_numpy())).to_numpy()
        before = v.reindex(idx(out.start.to_numpy() - ACCEL_FRAMES)).to_numpy()
        out["c_accel"] = (now - before) / (ACCEL_FRAMES / 25)
    return out
