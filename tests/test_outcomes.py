"""Unit tests for the chain of possessions behind the main outcome of study 3b (hand-made scenes)."""

import pandas as pd

from bodystates.outcomes import follow_chain

A, B = 1, 2   # teams: A attacks


def poss(*rows):
    """rows: (player, team, start, end, end_type, pass_outcome, pass_range)."""
    return pd.DataFrame(rows, columns=["player_id", "team_id", "pose_start", "pose_end",
                                       "end_type", "pass_outcome", "pass_range"])


def test_carrier_keeps_the_ball_beyond_the_horizon():
    c = follow_chain(poss((10, A, 0, 200, "pass", "successful", "short")), 0, 50, 75)
    assert c["stop"] == "horizon reached" and c["steps"] == [(10, 50, 125)] and c["n_passes"] == 0


def test_completed_pass_follows_the_teammate_until_the_horizon():
    p = poss((10, A, 0, 70, "pass", "successful", "short"), (11, A, 85, 300, "pass", "successful", "medium"))
    c = follow_chain(p, 0, 50, 75)
    assert c["stop"] == "horizon reached" and c["last_player"] == 11 and c["last_frame"] == 125 and c["n_passes"] == 1


def test_pass_still_in_the_air_stops_where_it_was_played():
    p = poss((10, A, 0, 110, "pass", "successful", "long"), (11, A, 140, 300, "pass", "successful", "short"))
    c = follow_chain(p, 0, 50, 75)
    assert c["stop"] == "pass in flight" and c["last_player"] == 10 and c["last_frame"] == 110
    assert c["long_pass"] and c["n_passes"] == 0


def test_lost_ball_stops_at_the_last_controlled_point_even_if_regained():
    p = poss((10, A, 0, 70, "pass", "successful", "short"), (20, B, 80, 90, "pass", "unsuccessful", "short"),
             (11, A, 95, 300, "pass", "successful", "short"))
    c = follow_chain(p, 0, 50, 75)
    assert c["stop"] == "possession lost" and c["last_player"] == 10 and c["last_frame"] == 70


def test_unsuccessful_pass_or_shot_stop_the_chain():
    p = poss((10, A, 0, 60, "pass", "unsuccessful", "short"), (11, A, 70, 300, "pass", "successful", "short"))
    c = follow_chain(p, 0, 50, 75)
    assert c["stop"] == "unsuccessful pass" and c["last_frame"] == 60
    c = follow_chain(poss((10, A, 0, 60, "shot", None, None)), 0, 50, 75)
    assert c["stop"] == "shot" and c["last_frame"] == 60


def test_two_passes_and_the_start_inside_a_possession():
    p = poss((10, A, 0, 55, "pass", "successful", "short"), (11, A, 60, 80, "pass", "successful", "short"),
             (12, A, 90, 400, "pass", "successful", "short"))
    c = follow_chain(p, 0, 50, 75)
    assert [s[0] for s in c["steps"]] == [10, 11, 12] and c["steps"][0] == (10, 50, 55) and c["n_passes"] == 2


def test_alternative_rule_follows_a_teammate_who_regains_the_ball():
    p = poss((10, A, 0, 60, "pass", "unsuccessful", "short"), (11, A, 70, 300, "pass", "successful", "short"))
    c = follow_chain(p, 0, 50, 75, keep_if_regained=True)
    assert c["stop"] == "horizon reached" and c["last_player"] == 11 and c["n_passes"] == 1
    p = poss((10, A, 0, 60, "pass", "unsuccessful", "short"), (20, B, 70, 300, "pass", "successful", "short"))
    assert follow_chain(p, 0, 50, 75, keep_if_regained=True)["stop"] == "unsuccessful pass"
