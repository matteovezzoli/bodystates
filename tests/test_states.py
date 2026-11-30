"""Unit tests for the body-state logic that does not need the data files."""

import numpy as np
import pandas as pd

from bodystates import states
from bodystates.geometry import angdiff

U = states.UNKNOWN


def arr(*values):
    return np.array(values, dtype=object)


def test_bands_thresholds():
    out = states._bands(np.array([0.0, 59.9, 60.0, -120.0, 120.1, -179.0, np.nan]),
                        ("a", "b", "c"), 60.0, 120.0)
    assert list(out) == ["a", "a", "b", "b", "c", "c", U]


def test_stabilise_merges_short_run_into_previous():
    s = arr("forward", "forward", "forward", "sideways", "forward", "forward")
    block = np.ones(6, dtype=int)
    assert list(states.stabilise(s, block, 2)) == ["forward"] * 6


def test_stabilise_keeps_long_runs():
    s = arr("forward", "forward", "sideways", "sideways", "sideways")
    assert list(states.stabilise(s, np.ones(5, dtype=int), 2)) == list(s)


def test_stabilise_short_start_takes_next_long_state():
    s = arr("sideways", "forward", "forward", "forward")
    assert list(states.stabilise(s, np.ones(4, dtype=int), 2)) == ["forward"] * 4


def test_stabilise_does_not_cross_blocks_or_unknown():
    s = arr("forward", "forward", "sideways", U, "sideways", "sideways")
    block = np.array([1, 1, 1, 1, 2, 2])
    out = states.stabilise(s, block, 2)
    assert list(out[:3]) == ["forward"] * 3       # short "sideways" merged into "forward"
    assert out[3] == U                          # unknown untouched
    assert list(out[4:]) == ["sideways", "sideways"]    # a new block starts fresh


def test_episodes_split_on_state_player_and_gaps():
    df = pd.DataFrame({
        "match_id": 1, "player_id": [7, 7, 7, 7, 8, 8], "team_id": 1, "period": 1.0,
        "name": "x", "role": "CB", "group": "Central Defender", "phase": "out of possession",
        "frame": [10, 11, 12, 14, 10, 11],
        "move": ["forward", "forward", "sideways", "sideways", "forward", "forward"],
        "speed": 2.0, "ball_m": 5.0, "goal_side_m": 2.0, "chest_vs_run": [0, 10, 90, 95, 5, 5],
        "head_vs_ball": 0.0,
    })
    e = states.episodes(df, "move")
    # player 7: forward (10-11), sideways (12), sideways (14, after a gap); player 8: forward (10-11)
    assert list(zip(e.player_id, e.state, e.frames)) == [(7, "forward", 2), (7, "sideways", 1), (7, "sideways", 1), (8, "forward", 2)]


def _gaze_rows(angles, ball_m=10.0):
    """A one-player states table with the given head-ball angles, one per frame."""
    n = len(angles)
    return pd.DataFrame({
        "match_id": 1, "player_id": 7, "team_id": 1, "period": 1.0, "name": "x", "role": "CB",
        "group": "Central Defender", "phase": "out of possession", "frame": np.arange(n),
        "ball_m": ball_m, "head_vs_ball": np.asarray(angles, dtype=float),
    })


def test_scan_on_ball_away_back():
    e = states.scans(_gaze_rows([10] * 12 + [80] * 5 + [10] * 12))
    assert len(e) == 1 and e.frames.iloc[0] == 5 and e.peak_deg.iloc[0] == 80


def test_no_scan_for_a_head_held_near_the_threshold():
    assert states.scans(_gaze_rows([62] * 40)).empty
    assert states.scans(_gaze_rows([50] * 12 + [65] * 5 + [50] * 12)).empty   # never truly on the ball


def test_no_scan_if_too_long_too_shallow_or_ball_too_close():
    assert states.scans(_gaze_rows([10] * 12 + [80] * 40 + [10] * 12)).empty  # 1.6 s: not brief
    assert states.scans(_gaze_rows([10] * 12 + [70] * 5 + [10] * 12)).empty   # peak below 75
    assert states.scans(_gaze_rows([10] * 12 + [80] * 5 + [10] * 12, ball_m=3.0)).empty  # ball too close


def test_ball_check_away_ball_away():
    e = states.ball_checks(_gaze_rows([90] * 12 + [20] * 4 + [90] * 12))
    assert len(e) == 1 and e.frames.iloc[0] == 4
    assert states.scans(_gaze_rows([90] * 12 + [20] * 4 + [90] * 12)).empty


def test_angdiff_wraps():
    assert angdiff(170.0, -170.0) == -20.0
    assert angdiff(-170.0, 170.0) == 20.0


def test_strict_ball_check_needs_a_real_look_away():
    # only 2 frames away before the check: a flick, not "looking elsewhere"
    angles = [30] * 10 + [90] * 2 + [20] * 6 + [90] * 12
    assert states.ball_checks(_gaze_rows(angles)).empty
    assert len(states.ball_checks(_gaze_rows(angles), strict=False)) == 1


def test_strict_ball_check_needs_the_ball_away_from_the_feet():
    angles = [90] * 12 + [20] * 4 + [90] * 12
    assert states.ball_checks(_gaze_rows(angles, ball_m=3.0)).empty
    assert len(states.ball_checks(_gaze_rows(angles, ball_m=3.0), strict=False)) == 1


def test_gaze_track_hysteresis_and_switches():
    # ball, in-between (keeps "ball"), away, in-between (keeps "away"), ball
    angles = [10] * 5 + [50] * 3 + [70] * 5 + [55] * 3 + [20] * 5
    rows = _gaze_rows(angles)
    assert list(states.gaze_track(rows)) == ["ball"] * 8 + ["away"] * 8 + ["ball"] * 5
    sw = states.gaze_switches(rows)
    assert list(zip(sw.frame, sw.to)) == [(8, "away"), (16, "ball")]


def test_gaze_flick_is_not_a_switch():
    rows = _gaze_rows([10] * 5 + [70] * 2 + [10] * 5)
    assert states.gaze_switches(rows).empty


def test_gaze_profile_counts():
    angles = [10] * 12 + [90] * 6 + [10] * 12          # one look around: 2 switches, 1 scan
    p = states.gaze_profile(_gaze_rows(angles))
    r = p.iloc[0]
    assert r.seconds == 30 / 25 and r.switches == 2 and r.scans == 1
    assert abs(r.on_ball_share - 24 / 30) < 1e-9
