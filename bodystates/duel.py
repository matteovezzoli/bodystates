"""The overall picture of a duel (part two of ``docs/PLAN_3B.md``).

For every episode of the first defender retreating (:mod:`bodystates.retreat`)
we follow what happens in the H seconds after its start, on both sides of the duel.

Attack side

* **metres gained** with the ball under control (:func:`bodystates.outcomes.controlled_gain`);
* **defender beaten**: in a frame in which the attack controls the ball (the
  chain of :func:`bodystates.outcomes.follow_chain`), the player in possession
  is at least ``BEATEN_M`` closer to goal than the first defender;
* **line broken**: a completed pass played by the chain breaks at least one
  SkillCorner defensive line (first, second-last or last);
* **ball recovered**: the defender's team starts a possession.

Teammates side

* **teammates behind the ball**: outfield teammates of the first defender
  (himself and the goalkeeper excluded) goal-side of the ball;
* **double-team**: a teammate of the first defender starts a SkillCorner
  ``on_ball_engagement`` (any subtype) **on the first carrier**: two defenders on
  the same player (decided on 26 November after the check of notebook 05; the
  wider version, any engagement on whoever has the ball, is kept as a check).

Yes/no outcomes are stored as the time of their first occurrence in seconds
from the start of the episode (NaN if it does not happen within H), so
"by time t" is simply ``time <= t``. Coordinates are normalised so that the
attack goes towards +x. The small rules are pure functions, unit-tested in
``tests/test_duel.py``; :func:`duel_record` applies them to a match.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import match, outcomes

POSE_FPS = 25
BEATEN_M = 1.0
LINES = ("first_line_break", "second_last_line_break", "last_line_break")   # from the nearest to the furthest
TIMES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
BEHIND_TIMES = (-1.0, 0.0) + TIMES


# --- the rules (no data needed) -------------------------------------------------------------

def first_beaten(xn_possessor, xn_defender, margin: float = BEATEN_M) -> int | None:
    """Index of the first frame in which the player in possession is at least `margin` metres
    closer to goal than the defender (attack towards +x), or None."""
    d = np.asarray(xn_possessor, float) - np.asarray(xn_defender, float)
    hit = np.flatnonzero(d >= margin)
    return int(hit[0]) if hit.size else None


def _flag(v) -> bool:
    return bool(pd.notna(v) and v)


def first_line_break(chain: pd.DataFrame, end_frame: int) -> tuple[int | None, str | None]:
    """The first completed pass of `chain` played by `end_frame` that breaks at least one line.

    `chain` holds the possessions of the chain in order, with ``pose_end`` (the
    frame of the pass), ``end_type``, ``pass_outcome`` and the SkillCorner flags
    in ``LINES``. Returns (frame of the pass, furthest line broken) or (None, None).
    """
    for r in chain.itertuples(index=False):
        if r.pose_end > end_frame:
            break
        if r.end_type == "pass" and r.pass_outcome == "successful":
            broken = [line for line in LINES if _flag(getattr(r, line))]
            if broken:
                return int(r.pose_end), broken[-1]
    return None, None


def first_in(starts, lo: int, hi: int) -> int | None:
    """The first value of the sorted `starts` in [lo, hi], or None."""
    s = np.asarray(starts)
    i = int(np.searchsorted(s, lo, side="left"))
    return int(s[i]) if i < len(s) and s[i] <= hi else None


RELEASES = ("still on the ball", "line-breaking pass", "other completed pass", "unsuccessful pass",
            "possession lost", "other")


def release(t_hold: float, end_type, pass_outcome, line_broken: bool, t: float = 3.0) -> str:
    """How the first carrier's possession ends by instant `t` (one of ``RELEASES``).

    Offside counts as an unsuccessful pass; shot, clearance, foul suffered and
    "unknown" endings are "other".
    """
    if t_hold > t:
        return "still on the ball"
    if end_type == "pass":
        if pass_outcome == "successful":
            return "line-breaking pass" if line_broken else "other completed pass"
        return "unsuccessful pass"
    if end_type == "possession_loss":
        return "possession lost"
    return "other"


def behind_ball(xn_players, xn_ball: float) -> int:
    """How many players are goal-side of the ball for the defending team (attack towards +x: larger x)."""
    return int(np.sum(np.asarray(xn_players, float) > xn_ball))


# --- the data -------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _chain_table(match_id: int) -> tuple[pd.DataFrame, dict]:
    """The possessions of :func:`bodystates.outcomes._possessions` with the SkillCorner line-break flags."""
    poss, row_of = outcomes._possessions(match_id)
    ev = match.events(match_id)
    flags = ev[ev.event_type == "player_possession"].set_index("event_id")[list(LINES)]
    return poss.join(flags, on="event_id"), row_of


@lru_cache(maxsize=None)
def _engagements(match_id: int) -> pd.DataFrame:
    ev = match.events(match_id)
    e = ev[ev.event_type == "on_ball_engagement"]
    return (e[["player_id", "team_id", "player_in_possession_id", "event_subtype", "pose_start", "pose_end"]]
            .sort_values("pose_start").reset_index(drop=True))


def _track(pos: dict, player: int, a: int, b: int):
    """Frames, x and y of `player` between frames `a` and `b` (included)."""
    t = pos.get(int(player))
    if t is None:
        empty = np.array([])
        return empty.astype(int), empty, empty
    f, x, y, _ = t
    i, j = np.searchsorted(f, a), np.searchsorted(f, b, side="right")
    return f[i:j], x[i:j], y[i:j]


def duel_record(match_id: int, episodes: pd.DataFrame, horizon_s: float = 3.0, times=TIMES) -> pd.DataFrame:
    """One row per episode of `episodes` (from :func:`bodystates.retreat.episodes`) with the whole duel.

    Columns: ``t_hold`` (seconds the first carrier keeps the ball after the start,
    not capped; he still has it at instant t if ``t_hold > t``), ``release`` (how his
    possession ends by H, see :func:`release`), ``gain_<t>`` (metres gained by t, for t in ``TIMES``), ``t_beaten``
    (and ``beaten_via``: by the carrier himself or after a pass; ``beaten_x/y``),
    ``t_line`` (and ``line``: the furthest line broken), ``t_recovered``,
    ``t_double`` (and ``double_subtype``; ``engaged_at_start`` if a teammate was
    already engaging the carrier at the start), ``t_double_any`` (the wider check,
    with ``double_any_subtype`` and ``double_any_on_carrier``), ``behind_<t>`` (teammates
    behind the ball at t, for t in ``BEHIND_TIMES``), ``behind_seen_<t>`` (the same,
    only teammates detected by the camera), ``mates_<t>`` (teammates counted),
    and for drawing ``path_d`` (the first defender from the start to H),
    ``mates_end`` and ``ball_end`` (teammates and ball at H).
    """
    chain_tab, row_of = _chain_table(match_id)
    pos = outcomes._positions(match_id)
    eng = _engagements(match_id)
    ball = match.pose_frames(match_id)[["ball_x", "ball_y"]]
    H = int(round(horizon_s * POSE_FPS))
    offs = {t: int(round(t * POSE_FPS)) for t in (-1.0, 0.0) + tuple(times) if t <= horizon_s}
    need = np.unique(np.concatenate([episodes.start.to_numpy() + o for o in offs.values()]))
    pl = match.pose_players(match_id)
    pl = pl[pl.frame.isin(need) & ~pl.is_gk][["frame", "player_id", "team_id", "x", "y", "detected"]]
    by = {k: g for k, g in pl.groupby(["frame", "team_id"])}
    starts_of = {int(tm): g.pose_start.to_numpy() for tm, g in chain_tab.groupby("team_id")}

    rows = []
    for e in episodes.itertuples():
        s = match.attack_sign(match_id, int(e.carrier_team), int(e.period))
        start, end = int(e.start), int(e.start) + H
        c = outcomes.follow_chain(chain_tab, row_of[e.possession_id], start, H)
        r = {"key": e.key, "t_beaten": np.nan, "beaten_via": None, "beaten_x": np.nan, "beaten_y": np.nan,
             # how long the first carrier keeps the ball after the start, frames counted inclusively as in
             # notebook 04 § 2 (not capped at H): he still has the ball at instant t if t_hold > t
             "t_hold": (int(chain_tab.pose_end.iat[row_of[e.possession_id]]) - start + 1) / POSE_FPS}
        first = chain_tab.iloc[row_of[e.possession_id]]
        r["release"] = release(r["t_hold"], first.end_type, first.pass_outcome,
                               any(_flag(first[line]) for line in LINES), horizon_s)

        # attack side: beaten, line broken, ball recovered
        fd, xd, yd = _track(pos, e.defender_id, start, end)
        for k, (p, a, b) in enumerate(c["steps"]):
            fp, xp, yp = _track(pos, p, a, b)
            common, ip, idd = np.intersect1d(fp, fd, return_indices=True)
            j = first_beaten(s * xp[ip], s * xd[idd])
            if j is not None:
                r.update(t_beaten=(common[j] - start) / POSE_FPS, beaten_via="carrier" if k == 0 else "after a pass",
                         beaten_x=s * xp[ip][j], beaten_y=s * yp[ip][j])
                break
        f_line, line = first_line_break(chain_tab.iloc[c["rows"]], end)
        r["t_line"] = (f_line - start) / POSE_FPS if f_line is not None else np.nan
        r["line"] = line
        f_rec = first_in(starts_of.get(int(e.team_id), []), start + 1, end)
        r["t_recovered"] = (f_rec - start) / POSE_FPS if f_rec is not None else np.nan

        # teammates side: double-team (decided on 26 November: a teammate engages the first carrier)
        mine = eng[(eng.team_id == e.team_id) & (eng.player_id != e.defender_id)]
        on_c = mine[mine.player_in_possession_id == e.carrier_id]
        r["engaged_at_start"] = bool(((on_c.pose_start < start) & (on_c.pose_end >= start)).any())
        f_dbl = first_in(on_c.pose_start.to_numpy(), start, end)
        r["t_double"] = (f_dbl - start) / POSE_FPS if f_dbl is not None else np.nan
        r["double_subtype"] = on_c[on_c.pose_start == f_dbl].event_subtype.iat[0] if f_dbl is not None else None
        r["double_player"] = int(on_c[on_c.pose_start == f_dbl].player_id.iat[0]) if f_dbl is not None else np.nan
        # the wider version of the first plan (any engagement by a teammate, on whoever has the ball): a check
        f_any = first_in(mine.pose_start.to_numpy(), start, end)
        if f_any is None:
            r.update(t_double_any=np.nan, double_any_subtype=None, double_any_on_carrier=None)
        else:
            n = mine[mine.pose_start == f_any].iloc[0]
            r.update(t_double_any=(f_any - start) / POSE_FPS, double_any_subtype=n.event_subtype,
                     double_any_on_carrier=bool(pd.notna(n.player_in_possession_id)
                                                and int(n.player_in_possession_id) == int(e.carrier_id)))

        # teammates side: behind the ball
        for t, o in offs.items():
            f = start + o
            g = by.get((f, int(e.team_id)))
            if g is None or f not in ball.index:
                r[f"behind_{t:g}"] = r[f"behind_seen_{t:g}"] = r[f"mates_{t:g}"] = np.nan
                continue
            g = g[g.player_id != e.defender_id]
            xn, bx = s * g.x.to_numpy(np.float64), s * float(ball.at[f, "ball_x"])
            r[f"behind_{t:g}"] = behind_ball(xn, bx)
            r[f"behind_seen_{t:g}"] = behind_ball(xn[g.detected.to_numpy(bool)], bx)
            r[f"mates_{t:g}"] = len(g)
            if o == H:
                r["mates_end"] = list(zip(xn, s * g.y.to_numpy(np.float64), xn > bx))
                r["ball_end"] = (bx, s * float(ball.at[f, "ball_y"]))
        r["path_d"] = (s * xd, s * yd)
        rows.append(r)

    out = pd.DataFrame(rows)
    for t in times:
        if t <= horizon_s:
            g = outcomes.controlled_gain(match_id, episodes, t).set_index("key").gain_m
            out[f"gain_{t:g}"] = out.key.map(g)
    return out


def nearest_mate(match_id: int, episodes: pd.DataFrame, offset: int = -25, lag: int = 10) -> pd.DataFrame:
    """The first defender's teammate nearest to the carrier, `offset` frames from the start of each episode.

    Outfield teammates only, the first defender excluded. Columns: ``mate_id``,
    ``mate_dist`` (m from the carrier at the start + `offset`) and ``mate_closing``
    (how fast that same teammate's distance from the carrier shrank over the
    previous `lag` frames, m/s, positive = approaching).
    """
    pl = match.pose_players(match_id)
    frames = np.unique(np.concatenate([episodes.start.to_numpy() + offset, episodes.start.to_numpy() + offset - lag]))
    pl = pl[pl.frame.isin(frames)][["frame", "player_id", "team_id", "x", "y", "is_gk"]]
    xy = pl.set_index(["player_id", "frame"])[["x", "y"]]
    by = {k: g for k, g in pl[~pl.is_gk].groupby(["frame", "team_id"])}
    rows = []
    for e in episodes.itertuples():
        f = int(e.start) + offset
        g = by.get((f, int(e.team_id)))
        c_now, c_before = xy.reindex([(int(e.carrier_id), f), (int(e.carrier_id), f - lag)]).to_numpy()
        if g is None or not np.isfinite(c_now).all():
            rows.append({"key": e.key, "mate_id": np.nan, "mate_dist": np.nan, "mate_closing": np.nan})
            continue
        g = g[g.player_id != e.defender_id]
        d = np.hypot(g.x.to_numpy() - c_now[0], g.y.to_numpy() - c_now[1])
        j = int(np.argmin(d))
        mate = int(g.player_id.iat[j])
        m_before = xy.reindex([(mate, f - lag)]).to_numpy()[0]
        d_before = np.hypot(*(m_before - c_before))
        rows.append({"key": e.key, "mate_id": mate, "mate_dist": float(d[j]),
                     "mate_closing": float((d_before - d[j]) / (lag / POSE_FPS))})
    return pd.DataFrame(rows)


@lru_cache(maxsize=None)
def _player_states(match_id: int) -> pd.DataFrame:
    """Body state ``facing`` (ball / side / back / unknown), speed and running direction, indexed by (player_id, frame)."""
    from . import states
    st = states.body_states(match_id)
    return pd.DataFrame({"facing": st.facing.astype(str).to_numpy(), "speed": st.speed.to_numpy(float),
                         "run_deg": st.run_deg.to_numpy(float)},
                        index=pd.MultiIndex.from_arrays([st.player_id.to_numpy(), st.frame.to_numpy()]))


def approach_speed(x: float, y: float, speed: float, run_deg: float, bx: float, by: float) -> float:
    """The part of a player's running speed that points at the ball (m/s; negative = moving away)."""
    bearing = np.degrees(np.arctan2(by - y, bx - x))
    return float(speed * np.cos(np.radians(run_deg - bearing)))


def second_defender(match_id: int, episodes: pd.DataFrame, times=(-1.0, 0.0) + TIMES) -> pd.DataFrame:
    """What the second defender does around each episode (part two of the plan, "what does the second defender do?").

    The **second defender** is the first defender's outfield teammate nearest to the
    carrier 1 s before the start (:func:`nearest_mate`), fixed before the choice. For
    every instant t in `times` (seconds from the start): ``dist_ball_<t>`` (m from the
    ball), ``approach_<t>`` (the part of his running speed that points at the ball,
    m/s: it describes his own movement, unlike the distance, which also changes when
    the ball moves), ``cover_<t>`` (1 if he is goal-side of the first defender by more
    than 0.5 m, else 0), ``facing_<t>`` (1 if his chest points at the ball, 0 if not,
    NaN if his chest is unknown). Also ``mate_id``, ``mate_dist`` and ``mate_closing``
    (his distance from the carrier and closing speed at −1 s).
    """
    nm = nearest_mate(match_id, episodes, offset=-25).set_index("key")
    pos = outcomes._positions(match_id)
    ball = match.pose_frames(match_id)[["ball_x", "ball_y"]]
    pst = _player_states(match_id)
    rows = []
    for e in episodes.itertuples():
        mate = nm.mate_id.get(e.key, np.nan)
        r = {"key": e.key, "mate_id": mate, "mate_dist": nm.mate_dist.get(e.key, np.nan),
             "mate_closing": nm.mate_closing.get(e.key, np.nan)}
        s = match.attack_sign(match_id, int(e.carrier_team), int(e.period))
        for t in times:
            f = int(e.start) + int(round(t * POSE_FPS))
            if not np.isfinite(mate) or f not in ball.index:
                r[f"dist_ball_{t:g}"] = r[f"approach_{t:g}"] = r[f"cover_{t:g}"] = r[f"facing_{t:g}"] = np.nan
                continue
            mx, my, _ = outcomes._xy(pos, int(mate), f, search=0)
            dx, _, _ = outcomes._xy(pos, int(e.defender_id), f, search=0)
            bx, by = ball.at[f, "ball_x"], ball.at[f, "ball_y"]
            r[f"dist_ball_{t:g}"] = float(np.hypot(mx - bx, my - by))
            r[f"cover_{t:g}"] = float(s * (mx - dx) > 0.5) if np.isfinite(mx) and np.isfinite(dx) else np.nan
            ps = pst.loc[(int(mate), f)] if (int(mate), f) in pst.index else None
            r[f"approach_{t:g}"] = approach_speed(mx, my, ps.speed, ps.run_deg, bx, by) if ps is not None else np.nan
            state = ps.facing if ps is not None else "unknown"
            r[f"facing_{t:g}"] = np.nan if state == "unknown" else float(state == "ball")
        rows.append(r)
    return pd.DataFrame(rows)


def double_team_split(match_id: int, episodes: pd.DataFrame, mate_ids, horizon_s: float = 3.0) -> pd.DataFrame:
    """Double-teams on the first carrier split by who makes them.

    ``t_by_mate``: seconds to the first engagement on the first carrier by the
    teammate in `mate_ids` (one per episode, e.g. the second defender);
    ``t_by_other``: by any other teammate of the first defender (himself and that
    teammate excluded). NaN if it does not happen within `horizon_s`; both can happen.
    """
    eng = _engagements(match_id)
    end = int(round(horizon_s * POSE_FPS))
    rows = []
    for e, mate in zip(episodes.itertuples(), mate_ids):
        on_c = eng[(eng.team_id == e.team_id) & (eng.player_id != e.defender_id) & (eng.player_in_possession_id == e.carrier_id)]
        start = int(e.start)
        by_mate = on_c[on_c.player_id == mate].pose_start.to_numpy()
        by_other = on_c[on_c.player_id != mate].pose_start.to_numpy()
        f1, f2 = first_in(np.sort(by_mate), start, start + end), first_in(np.sort(by_other), start, start + end)
        rows.append({"key": e.key, "t_by_mate": (f1 - start) / POSE_FPS if f1 is not None else np.nan,
                     "t_by_other": (f2 - start) / POSE_FPS if f2 is not None else np.nan})
    return pd.DataFrame(rows)


def by_time(record: pd.DataFrame, times=(0.0,) + TIMES) -> pd.DataFrame:
    """Long table: one row per episode and instant t, with the six measures of the duel by t."""
    parts = []
    for t in times:
        parts.append(pd.DataFrame({
            "key": record.key, "t": t,
            "gain_m": record[f"gain_{t:g}"] if t > 0 else 0.0,
            "beaten": record.t_beaten <= t, "line_broken": record.t_line <= t,
            "recovered": record.t_recovered <= t, "double_team": record.t_double <= t,
            "behind_ball": record[f"behind_{t:g}"], "double_any": record.t_double_any <= t,
            "behind_seen": record[f"behind_seen_{t:g}"]}))
    return pd.concat(parts, ignore_index=True)
