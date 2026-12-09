"""Match metadata, dynamic events and the derived pose tables of one match.

Coordinates: pose and tracking are in the raw pitch frame (metres, origin at
the centre spot, teams swap sides at half-time). Dynamic events are normalised
so that the team in possession always attacks towards +x; :func:`attack_sign`
converts between the two.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import paths

POSE_PER_TRACKING = 2.5  # pose_frame = 2.5 * tracking_frame


@lru_cache(maxsize=None)
def meta(match_id: int) -> dict:
    return json.loads((paths.match_dir(match_id) / f"{match_id}_match.json").read_text())


def title(match_id: int) -> str:
    m = meta(match_id)
    return (f"{m['home_team']['short_name']} {m['home_team_score']}-{m['away_team_score']} "
            f"{m['away_team']['short_name']}")


def teams(match_id: int) -> dict[int, str]:
    m = meta(match_id)
    return {m["home_team"]["id"]: m["home_team"]["short_name"],
            m["away_team"]["id"]: m["away_team"]["short_name"]}


def players_info(match_id: int) -> pd.DataFrame:
    """One row per player who played: team, shirt number, name, role and position group."""
    rows = [{"player_id": p["id"], "team_id": p["team_id"], "number": p["number"],
             "name": p["short_name"], "role": p["player_role"]["acronym"],
             "group": p["player_role"]["position_group"],
             "is_gk": p["player_role"]["acronym"] == "GK"}
            for p in meta(match_id)["players"] if p["playing_time"]["total"] is not None]
    return pd.DataFrame(rows)


def attack_sign(match_id: int, team_id: int, period: int) -> int:
    """+1 if `team_id` attacks towards +x in `period` (raw pitch frame), else -1."""
    m = meta(match_id)
    home_side = m["home_team_side"][period - 1]
    home_ltr = home_side == "left_to_right"
    return 1 if home_ltr == (team_id == m["home_team"]["id"]) else -1


def attacks_positive(match_id: int, team_ids, periods) -> np.ndarray:
    """Vectorised :func:`attack_sign`: True where the team attacks towards +x in that period."""
    m = meta(match_id)
    home = m["home_team"]["id"]
    sides = m["home_team_side"]
    periods = np.asarray(periods, dtype=float)
    home_ltr = np.array([sides[int(p) - 1] == "left_to_right" if not np.isnan(p) else True for p in periods])
    return np.where(np.asarray(team_ids) == home, home_ltr, ~home_ltr)


@lru_cache(maxsize=None)
def events(match_id: int) -> pd.DataFrame:
    """SkillCorner dynamic events, with the pose frame of start and end added."""
    ev = pd.read_csv(paths.match_dir(match_id) / f"{match_id}_dynamic_events.csv", low_memory=False)
    pose = pd.DataFrame({"pose_start": (ev.frame_start * POSE_PER_TRACKING).round().astype(int),
                         "pose_end": (ev.frame_end * POSE_PER_TRACKING).round().astype(int)}, index=ev.index)
    return pd.concat([ev, pose], axis=1)        # in one go: column by column fragments the table (pandas 3)


def _on_pitch(players: pd.DataFrame, match_id: int) -> np.ndarray:
    """Mask of player-frames inside the player's playing time.

    The pose file lists the whole squad in every frame, substitutes included,
    so positions outside the playing time must be dropped.
    """
    mask = np.zeros(len(players), dtype=bool)
    for p in meta(match_id)["players"]:
        for per in p["playing_time"]["by_period"] or []:
            lo = per["start_frame"] * POSE_PER_TRACKING
            hi = (per["end_frame"] + 1) * POSE_PER_TRACKING
            mask |= ((players.player_id == p["id"]) & (players.frame >= lo) & (players.frame < hi)).to_numpy()
    return mask


@lru_cache(maxsize=None)
def pose_players(match_id: int) -> pd.DataFrame:
    """Players table of :mod:`bodystates.extract`, on-pitch rows only, with team info.

    Sorted by frame then player, so a frame is a contiguous block (see :func:`frame_rows`).
    """
    pl = pd.read_parquet(paths.players_table(match_id))
    pl = pl[_on_pitch(pl, match_id)]
    info = players_info(match_id).astype({"team_id": "int32", "number": "int16", "name": "category",
                                          "role": "category", "group": "category"})
    pl = pl.merge(info, on="player_id", how="left")
    return pl.sort_values(["frame", "player_id"], ignore_index=True)


@lru_cache(maxsize=None)
def pose_frames(match_id: int) -> pd.DataFrame:
    """Frames table of :mod:`bodystates.extract` (ball, possession, camera), indexed by frame."""
    return pd.read_parquet(paths.frames_table(match_id)).set_index("frame")


def pitch_size(match_id: int) -> tuple[float, float]:
    m = meta(match_id)
    return m["pitch_length"], m["pitch_width"]


def frame_rows(players: pd.DataFrame, first: int, last: int | None = None) -> pd.DataFrame:
    """Rows of a frame-sorted players table with first <= frame <= last (fast)."""
    frames = players.frame.to_numpy()
    lo = np.searchsorted(frames, first, side="left")
    hi = np.searchsorted(frames, first if last is None else last, side="right")
    return players.iloc[lo:hi]
