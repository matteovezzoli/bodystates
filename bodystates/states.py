"""Body states: SkillCorner Body Pose translated into states an analyst can read.

For every player and frame (25 fps), three states:

* ``move``: how the player moves, from the chest relative to the run
  (:mod:`bodystates.motion`): ``still`` (slower than ``STILL_SPEED``),
  ``forward`` (chest within ``SIDE_DEG`` of the run), ``sideways`` (shuffling
  side-on, between ``SIDE_DEG`` and ``BACK_DEG``), ``backward`` (moving
  backwards, chest more than ``BACK_DEG`` from the run).
* ``facing``: the chest relative to the ball: ``ball`` (within ``SIDE_DEG``),
  ``side``, ``back`` (more than ``BACK_DEG``).
* ``gaze``: the head relative to the ball: ``ball`` (within ``GAZE_DEG``) or
  ``away``.

Two brief gaze events (defined on 20 November 2026), found on the
head-ball angle with a gap between "on the ball" (``ON_BALL_DEG``) and "away"
(``AWAY_DEG``), so heads held steadily near the boundary do not count:

* :func:`scans` — a **look around** (Jordet's definition of visual exploratory
  activity: the face actively and temporarily directed away from the ball): on
  the ball, then away for ``EVENT_MIN_FRAMES``–``EVENT_MAX_FRAMES`` with a peak of
  at least ``SCAN_PEAK_DEG``, then back on the ball, with the ball at least
  ``SCAN_MIN_BALL_M`` away (closer, the "look" is usually the ball passing the
  defender).
* :func:`ball_checks` — a **check of the ball**, the mirror event: looking
  elsewhere (for example at the man being marked), then briefly on the ball,
  then elsewhere again.

:func:`scans_simple` keeps the first, looser rule (any run of ``away`` of at
least ``SCAN_MIN_FRAMES``), documented in notebook 02 with its problems.

Each state is ``unknown`` when the angles behind it are not reliable (no
pose, joints too uncertain) — the pose exists only for players on camera.
``move`` and ``facing`` are stabilised with a minimum duration
(``MIN_STATE_FRAMES``): a state shorter than that is merged into the one
before, so states do not flicker around the thresholds.

Angles: the chest is the shoulder axis (``pose`` torso), the head is ears ->
nose; both circularly smoothed over ``SMOOTH_FRAMES``. The hips are kept as a
check (``hips_vs_run``). Thresholds are conventions, to be varied in a
sensitivity analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import match, motion, paths, pose
from .geometry import angdiff

POSE_FPS = 25
SMOOTH_FRAMES = 5          # 0.2 s
STILL_SPEED = 1.0          # m/s
SIDE_DEG = 60.0
BACK_DEG = 120.0
GAZE_DEG = 60.0
MIN_STATE_FRAMES = 5       # 0.2 s
SCAN_MIN_FRAMES = 3        # 0.12 s (loose rule of scans_simple)
ON_BALL_DEG = 45.0         # head within this of the ball = looking at it
AWAY_DEG = 60.0            # head beyond this from the ball = looking elsewhere
SCAN_PEAK_DEG = 75.0       # a look around must reach this
SCAN_MIN_BALL_M = 5.0
EVENT_MIN_FRAMES = 3       # 0.12 s
EVENT_MAX_FRAMES = 37      # 1.5 s
EVENT_CONTEXT_FRAMES = 12  # 0.5 s searched before and after an event
CHECK_MIN_AWAY_FRAMES = 5  # 0.2 s away before and after a check of the ball (strict rule)
UNKNOWN = "unknown"

MOVE_STATES = ("still", "forward", "sideways", "backward", UNKNOWN)
FACING_STATES = ("ball", "side", "back", UNKNOWN)
GAZE_STATES = ("ball", "away", UNKNOWN)


def _bands(angle: np.ndarray, labels: tuple[str, str, str], side: float, back: float) -> np.ndarray:
    a = np.abs(angle)
    out = np.full(a.shape, UNKNOWN, dtype=object)
    out[a < side] = labels[0]
    out[(a >= side) & (a <= back)] = labels[1]
    out[a > back] = labels[2]
    return out


def stabilise(states: np.ndarray, block: np.ndarray, min_frames: int) -> np.ndarray:
    """Merge runs of a known state shorter than `min_frames` into the previous known state.

    `block` identifies continuous stretches of one player (a new block whenever
    the player or the frame sequence changes); runs never cross blocks. A short
    run at the start of a block takes the next long state instead. Unknown
    runs are left untouched.
    """
    states = states.copy()
    n = len(states)
    if n == 0:
        return states
    change = np.r_[True, (states[1:] != states[:-1]) | (block[1:] != block[:-1])]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    prev_known, prev_block = None, None
    pending = []  # short runs at the start of a block, waiting for a long state
    for s, e in zip(starts, ends):
        b, st = block[s], states[s]
        if b != prev_block:
            prev_known, prev_block, pending = None, b, []
        if st == UNKNOWN:
            prev_known, pending = None, []
            continue
        if e - s >= min_frames:
            for ps, pe in pending:
                states[ps:pe] = st
            pending, prev_known = [], st
        elif prev_known is not None:
            states[s:e] = prev_known
        else:
            pending.append((s, e))
    return states


def compute(match_id: int) -> pd.DataFrame:
    """One row per player and frame on the pitch, with angles, context and the three states."""
    pl = match.pose_players(match_id)
    fr = match.pose_frames(match_id)
    run = motion.run_table(pl)
    sm = pose.smooth_headings(pl, frames=SMOOTH_FRAMES, columns=("torso", "head", "hips"))

    f = pl.frame.to_numpy()
    x, y = pl.x.to_numpy(np.float64), pl.y.to_numpy(np.float64)
    bx, by = fr.ball_x.reindex(f).to_numpy(np.float64), fr.ball_y.reindex(f).to_numpy(np.float64)
    period = fr.period.reindex(f).to_numpy(np.float64)
    in_poss = fr.possession_group.reindex(f).to_numpy()
    meta = match.meta(match_id)
    home = meta["home_team"]["id"]
    team = pl.team_id.to_numpy()
    own = np.where(team == home, "home team", "away team")
    home_ltr = np.array([meta["home_team_side"][int(p) - 1] == "left_to_right" if not np.isnan(p) else True
                         for p in period])
    attacks_pos = np.where(team == home, home_ltr, ~home_ltr)
    to_ball = np.degrees(np.arctan2(by - y, bx - x))
    torso, head, hips = (sm[c].to_numpy(np.float64) for c in ("torso", "head", "hips"))
    speed, run_deg = run.run_speed.to_numpy(np.float64), run.run_deg.to_numpy(np.float64)

    chest_vs_run = angdiff(torso, run_deg)
    move = np.where(speed < STILL_SPEED, "still", _bands(chest_vs_run, ("forward", "sideways", "backward"), SIDE_DEG, BACK_DEG))
    move = np.where(np.isnan(speed) | ((speed >= STILL_SPEED) & np.isnan(torso)), UNKNOWN, move)
    chest_vs_ball = angdiff(torso, to_ball)
    facing = _bands(chest_vs_ball, ("ball", "side", "back"), SIDE_DEG, BACK_DEG)
    head_vs_ball = angdiff(head, to_ball)
    gaze = np.full(len(pl), UNKNOWN, dtype=object)
    gaze[np.abs(head_vs_ball) <= GAZE_DEG] = "ball"
    gaze[np.abs(head_vs_ball) > GAZE_DEG] = "away"

    pid = pl.player_id.to_numpy()
    order = np.lexsort((f, pid))  # contiguous per player for stabilisation
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    block = np.cumsum(np.r_[True, (pid[order][1:] != pid[order][:-1]) | (f[order][1:] != f[order][:-1] + 1)])
    move = stabilise(move[order], block, MIN_STATE_FRAMES)[inv]
    facing = stabilise(facing[order], block, MIN_STATE_FRAMES)[inv]

    phase = np.where(pd.isna(in_poss), "unassigned", np.where(in_poss == own, "in possession", "out of possession"))
    out = pd.DataFrame({
        "match_id": np.int32(match_id), "frame": f.astype(np.int32), "period": period.astype(np.float32),
        "player_id": pid.astype(np.int32), "team_id": team.astype(np.int32),
        "name": pl.name, "role": pl.role, "group": pl.group, "is_gk": pl.is_gk.fillna(False).astype(bool),
        "x": x.astype(np.float32), "y": y.astype(np.float32), "detected": pl.detected.to_numpy(),
        "speed": speed.astype(np.float32), "run_deg": run_deg.astype(np.float32),
        "torso_deg": torso.astype(np.float32), "head_deg": head.astype(np.float32), "hips_deg": hips.astype(np.float32),
        "chest_vs_run": chest_vs_run.astype(np.float32),
        "hips_vs_run": angdiff(hips, run_deg).astype(np.float32),
        "chest_vs_ball": chest_vs_ball.astype(np.float32),
        "head_vs_ball": head_vs_ball.astype(np.float32),
        "head_vs_chest": angdiff(head, torso).astype(np.float32),
        "ball_m": np.hypot(bx - x, by - y).astype(np.float32),
        # metres the player is goal-side of the ball (>0 = between the ball and their own goal)
        "goal_side_m": ((bx - x) * np.where(attacks_pos, 1.0, -1.0)).astype(np.float32),
        "phase": pd.Categorical(phase, categories=["in possession", "out of possession", "unassigned"]),
        "move": pd.Categorical(move, categories=MOVE_STATES),
        "facing": pd.Categorical(facing, categories=FACING_STATES),
        "gaze": pd.Categorical(gaze, categories=GAZE_STATES),
    })
    return out


def move_states(states: pd.DataFrame, side: float = SIDE_DEG, back: float = BACK_DEG) -> np.ndarray:
    """The ``move`` state recomputed with other body thresholds, aligned with `states`.

    Same rules as :func:`compute` (``still`` below ``STILL_SPEED``, unknown
    without a chest or a run direction, runs shorter than ``MIN_STATE_FRAMES``
    merged): only `side` and `back` change. Used for the grid of the study.
    """
    s = states[["match_id", "player_id", "frame", "speed", "chest_vs_run"]]
    order = np.lexsort((s.frame.to_numpy(), s.player_id.to_numpy(), s.match_id.to_numpy()))
    speed = s.speed.to_numpy(np.float64)[order]
    cvr = s.chest_vs_run.to_numpy(np.float64)[order]
    f, pid, mid = s.frame.to_numpy()[order], s.player_id.to_numpy()[order], s.match_id.to_numpy()[order]
    move = np.where(speed < STILL_SPEED, "still", _bands(cvr, ("forward", "sideways", "backward"), side, back))
    move = np.where(np.isnan(speed) | ((speed >= STILL_SPEED) & np.isnan(cvr)), UNKNOWN, move).astype(object)
    block = np.cumsum(np.r_[True, (pid[1:] != pid[:-1]) | (mid[1:] != mid[:-1]) | (f[1:] != f[:-1] + 1)])
    move = stabilise(move, block, MIN_STATE_FRAMES)
    out = np.empty(len(move), dtype=object)
    out[order] = move
    return out


def states_path(match_id: int) -> Path:
    return paths.DERIVED / f"{match_id}_states.parquet"


def body_states(match_id: int, refresh: bool = False) -> pd.DataFrame:
    """States of :func:`compute`, cached in ``data/derived`` (a few seconds to read, ~1 min to compute)."""
    p = states_path(match_id)
    if refresh or not p.exists():
        compute(match_id).to_parquet(p, index=False)
    return pd.read_parquet(p)


def episodes(states: pd.DataFrame, column: str = "move", min_frames: int = 1) -> pd.DataFrame:
    """Continuous runs of one player in the same value of `column`, at least `min_frames` long.

    One row per run with its start and end frame, duration and the median of
    the main angles and context over the run (the phase is taken at the start).
    """
    s = states.sort_values(["match_id", "player_id", "frame"])
    v = s[column].astype(str).to_numpy()
    pid, f, mid = s.player_id.to_numpy(), s.frame.to_numpy(), s.match_id.to_numpy()
    new = np.r_[True, (v[1:] != v[:-1]) | (pid[1:] != pid[:-1]) | (f[1:] != f[:-1] + 1) | (mid[1:] != mid[:-1])]
    s = s.assign(run=np.cumsum(new), abs_chest_vs_run=s.chest_vs_run.abs(), abs_head_vs_ball=s.head_vs_ball.abs())
    e = s.groupby("run", sort=False, observed=True).agg(
        match_id=("match_id", "first"), player_id=("player_id", "first"), team_id=("team_id", "first"),
        period=("period", "first"), name=("name", "first"), role=("role", "first"), group=("group", "first"),
        state=(column, "first"), phase=("phase", "first"), start=("frame", "first"), end=("frame", "last"),
        frames=("frame", "size"), speed=("speed", "median"), ball_m=("ball_m", "median"),
        goal_side_m=("goal_side_m", "median"), chest_vs_run=("abs_chest_vs_run", "median"),
        head_vs_ball=("abs_head_vs_ball", "max"))
    e = e[e.frames >= min_frames].reset_index(drop=True)
    e["seconds"] = e.frames / POSE_FPS
    e["key"] = (e.match_id.astype(str) + ":" + e.player_id.astype(str) + ":" + e.start.astype(str))
    return e


def scans_simple(states: pd.DataFrame, min_frames: int = SCAN_MIN_FRAMES) -> pd.DataFrame:
    """First, loose rule: any run of ``gaze == "away"`` at least `min_frames` long.

    Kept to document its problems (notebook 02): it also counts heads held
    steadily near 60° and defenders turning after the ball has passed them.
    ``head_vs_ball`` is the peak angle between head and ball during the run.
    """
    e = episodes(states, "gaze", min_frames)
    return e[e.state == "away"].reset_index(drop=True)


def _brief_gaze_events(states: pd.DataFrame, inside, anchor, min_frames: int, max_frames: int,
                       context: int, min_anchor: int = 1) -> pd.DataFrame:
    """Runs of frames where ``inside(|head-ball|)`` holds, `min_frames`..`max_frames` long,
    with at least `min_anchor` frames satisfying ``anchor`` within `context` frames
    before **and** after. ``stable_phase`` says whether the player's phase (in or
    out of possession) is the same over the whole event and its context.

    Frames without a reliable head break the runs and the context windows. Pass
    the states of whole matches (filter the events afterwards): filtering rows
    first would cut the context around the events.
    """
    s = states[np.isfinite(states.head_vs_ball)].sort_values(["match_id", "player_id", "frame"])
    a = np.abs(s.head_vs_ball.to_numpy(np.float64))
    f, pid, mid = s.frame.to_numpy(), s.player_id.to_numpy(), s.match_id.to_numpy()
    block = np.cumsum(np.r_[True, (pid[1:] != pid[:-1]) | (mid[1:] != mid[:-1]) | (f[1:] != f[:-1] + 1)])
    ins = inside(a)
    anc = anchor(a)
    change = np.r_[True, (ins[1:] != ins[:-1]) | (block[1:] != block[:-1])]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(a)] - 1
    keep = []
    for st, en in zip(starts, ends):
        n = en - st + 1
        if not ins[st] or n < min_frames or n > max_frames:
            continue
        lo, hi = max(st - context, 0), min(en + context, len(a) - 1)
        before = np.arange(lo, st)
        after = np.arange(en + 1, hi + 1)
        before = before[block[before] == block[st]]
        after = after[block[after] == block[st]]
        if before.size and after.size and anc[before].sum() >= min_anchor and anc[after].sum() >= min_anchor:
            keep.append((st, en, lo, hi))
    rows = []
    cols = s[["match_id", "player_id", "team_id", "period", "name", "role", "group", "phase", "frame", "ball_m"]]
    phase = s.phase.to_numpy()
    for st, en, lo, hi in keep:
        win = np.arange(lo, hi + 1)
        win = win[block[win] == block[st]]
        r = cols.iloc[st]
        rows.append({"match_id": int(r.match_id), "player_id": int(r.player_id), "team_id": int(r.team_id),
                     "period": r.period, "name": r["name"], "role": r.role, "group": r.group, "phase": r.phase,
                     "start": int(f[st]), "end": int(f[en]), "frames": int(en - st + 1),
                     "peak_deg": float(a[st:en + 1].max()), "min_deg": float(a[st:en + 1].min()),
                     "ball_m": float(np.median(s.ball_m.to_numpy()[st:en + 1])),
                     "stable_phase": bool((phase[win] == phase[st]).all())})
    e = pd.DataFrame(rows)
    if e.empty:
        return e
    e["seconds"] = e.frames / POSE_FPS
    e["key"] = e.match_id.astype(str) + ":" + e.player_id.astype(str) + ":" + e.start.astype(str)
    return e


def scans(states: pd.DataFrame) -> pd.DataFrame:
    """Looks around (Jordet): on the ball, briefly away with a clear peak, back on the ball.

    The head goes beyond ``AWAY_DEG`` from the ball for ``EVENT_MIN_FRAMES``–
    ``EVENT_MAX_FRAMES`` frames, reaching at least ``SCAN_PEAK_DEG``; within
    ``EVENT_CONTEXT_FRAMES`` before and after it is within ``ON_BALL_DEG`` of the
    ball; the ball is at least ``SCAN_MIN_BALL_M`` away. Pass whole-match states.
    """
    e = _brief_gaze_events(states, lambda a: a > AWAY_DEG, lambda a: a <= ON_BALL_DEG,
                           EVENT_MIN_FRAMES, EVENT_MAX_FRAMES, EVENT_CONTEXT_FRAMES)
    if e.empty:
        return e
    return e[(e.peak_deg >= SCAN_PEAK_DEG) & (e.ball_m >= SCAN_MIN_BALL_M)].reset_index(drop=True)


def ball_checks(states: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """Checks of the ball: looking elsewhere, briefly on the ball, elsewhere again ("no-yes-no").

    The head comes within ``ON_BALL_DEG`` of the ball for ``EVENT_MIN_FRAMES``–
    ``EVENT_MAX_FRAMES`` frames; within ``EVENT_CONTEXT_FRAMES`` before and after it
    is beyond ``AWAY_DEG`` from the ball. Pass whole-match states.

    With ``strict`` (default, revised on 23 November 2026 after the second
    validation) a check also needs:

    * the head away for at least ``CHECK_MIN_AWAY_FRAMES`` frames (0.2 s, the
      shortest state the tool keeps) in the context before **and** after, not a
      single-frame flick;
    * the ball at least ``SCAN_MIN_BALL_M`` away, as for looks around (with the
      ball at the feet the horizontal head direction says little).

    Known limit: in a sequence ball-away-ball-away-ball, looks around and checks
    overlap, and only the time window decides which state is the "base". The
    column ``stable_phase`` flags events during a change of possession.
    ``strict=False`` gives the first rule, kept for comparison.
    """
    e = _brief_gaze_events(states, lambda a: a <= ON_BALL_DEG, lambda a: a > AWAY_DEG,
                           EVENT_MIN_FRAMES, EVENT_MAX_FRAMES, EVENT_CONTEXT_FRAMES,
                           CHECK_MIN_AWAY_FRAMES if strict else 1)
    if e.empty or not strict:
        return e
    return e[e.ball_m >= SCAN_MIN_BALL_M].reset_index(drop=True)


# ---------------------------------------------------------------- gaze in three numbers
# Looks around and checks of the ball are the same head movement seen from two
# different "bases" (validations v2 and v3). The tool therefore describes gaze
# with: the share of time with the head on the ball (the base), the switches
# ball <-> elsewhere per second, and the looks around of Jordet per second (the
# switches away-and-back while the base is the ball), kept for comparison with
# the scanning literature.

def gaze_track(states: pd.DataFrame) -> pd.Series:
    """Per frame, ``ball`` or ``away`` with hysteresis, aligned with `states`.

    The head is on the ball within ``ON_BALL_DEG`` and elsewhere beyond
    ``AWAY_DEG``; in between it keeps the previous state. Runs shorter than
    ``EVENT_MIN_FRAMES`` (0.12 s) are merged into the previous state. Frames
    without a reliable head are ``UNKNOWN`` and break the track.
    """
    s = states[["match_id", "player_id", "frame", "head_vs_ball"]].sort_values(["match_id", "player_id", "frame"])
    a = np.abs(s.head_vs_ball.to_numpy(np.float64))
    f, pid, mid = s.frame.to_numpy(), s.player_id.to_numpy(), s.match_id.to_numpy()
    known = np.isfinite(a)
    block = np.cumsum(np.r_[True, (pid[1:] != pid[:-1]) | (mid[1:] != mid[:-1]) | (f[1:] != f[:-1] + 1)
                            | (known[1:] != known[:-1])])
    raw = pd.Series(np.where(a <= ON_BALL_DEG, "ball", np.where(a > AWAY_DEG, "away", None)), dtype=object)
    track = raw.groupby(block).ffill().fillna(UNKNOWN).to_numpy(dtype=object, copy=True)
    track[~known] = UNKNOWN
    track = stabilise(track, block, EVENT_MIN_FRAMES)
    return pd.Series(track, index=s.index).reindex(states.index)


def gaze_switches(states: pd.DataFrame) -> pd.DataFrame:
    """Every change of :func:`gaze_track` between ``ball`` and ``away`` (one row per switch).

    ``frame`` is the first frame of the new state; ``to`` is the new state.
    Pass whole-match states (filter afterwards).
    """
    s = states.assign(track=gaze_track(states)).sort_values(["match_id", "player_id", "frame"])
    t, f = s.track.to_numpy(dtype=object), s.frame.to_numpy()
    pid, mid = s.player_id.to_numpy(), s.match_id.to_numpy()
    same = np.r_[False, (pid[1:] == pid[:-1]) & (mid[1:] == mid[:-1]) & (f[1:] == f[:-1] + 1)]
    prev = np.concatenate([np.array([UNKNOWN], dtype=object), t[:-1]])
    sw = same & (t != prev) & (t != UNKNOWN) & (prev != UNKNOWN)
    return s.loc[sw, ["match_id", "player_id", "frame"]].assign(to=t[sw]).reset_index(drop=True)


def gaze_profile(states: pd.DataFrame, mask=None, by=("match_id", "player_id")) -> pd.DataFrame:
    """Gaze in three numbers for the frames selected by `mask` (default: all), grouped by `by`.

    ``seconds``: time with a known gaze; ``on_ball_share``: share of it with the
    head on the ball; ``switches_per_s``: changes ball <-> elsewhere per second;
    ``scans_per_s``: looks around (:func:`scans`) per second. Switches and looks
    are found on the whole `states` (pass whole matches) and counted where they
    start inside `mask`.
    """
    by = list(by)
    s = states.assign(_in=True if mask is None else np.asarray(mask, dtype=bool), _track=gaze_track(states))
    sel = s[s._in & (s._track != UNKNOWN)]
    key = ["match_id", "player_id", "frame"]
    inside = s.loc[s._in, key + [c for c in by if c not in key]]

    def count(events: pd.DataFrame, frame_col: str, name: str) -> pd.DataFrame:
        if events.empty:
            return pd.DataFrame(columns=by + [name])
        e = events.rename(columns={frame_col: "frame"})[key].merge(inside, on=key)
        return e.groupby(by, observed=True).size().rename(name).reset_index()

    out = sel.groupby(by, observed=True).agg(frames=("frame", "size"), on_ball=("_track", lambda x: (x == "ball").mean()))
    out = out.reset_index()
    out = out.merge(count(gaze_switches(states), "frame", "switches"), on=by, how="left")
    out = out.merge(count(scans(states), "start", "scans"), on=by, how="left")
    out[["switches", "scans"]] = out[["switches", "scans"]].fillna(0).astype(int)
    out["seconds"] = out.frames / POSE_FPS
    out["on_ball_share"] = out.on_ball
    out["switches_per_s"] = out.switches / out.seconds
    out["scans_per_s"] = out.scans / out.seconds
    return out[by + ["seconds", "on_ball_share", "switches", "switches_per_s", "scans", "scans_per_s"]]
