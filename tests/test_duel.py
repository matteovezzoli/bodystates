"""Unit tests for the rules of the overall picture of the duel (hand-made scenes)."""

import numpy as np
import pandas as pd

from bodystates.duel import behind_ball, first_beaten, first_in, first_line_break


def test_beaten_needs_at_least_one_metre_beyond_the_defender():
    # attack towards +x: the carrier starts 3 m in front of the defender and runs past him
    carrier = [10.0, 11.0, 12.0, 13.0, 14.0]
    defender = [13.0, 13.0, 13.0, 13.0, 13.0]
    assert first_beaten(carrier, defender) == 4          # 13 = level (not beaten), 14 = one metre beyond
    assert first_beaten(carrier[:4], defender[:4]) is None


def test_beaten_counts_the_first_frame_only():
    assert first_beaten([20.0, 15.0, 20.0], [10.0, 18.0, 18.0]) == 0


def chain(*rows):
    """rows: (pass frame, end_type, pass_outcome, first, second-last, last line broken)."""
    return pd.DataFrame(rows, columns=["pose_end", "end_type", "pass_outcome",
                                       "first_line_break", "second_last_line_break", "last_line_break"])


def test_line_break_only_completed_passes_within_the_horizon():
    c = chain((60, "pass", "unsuccessful", True, False, False),     # not completed
              (70, "pass", "successful", False, np.nan, False),     # completed, no line
              (90, "pass", "successful", True, True, False))        # completed, two lines: the furthest is reported
    assert first_line_break(c, 125) == (90, "second_last_line_break")
    assert first_line_break(c, 80) == (None, None)                    # the breaking pass comes after the horizon


def test_line_break_ignores_missing_flags_and_other_endings():
    c = chain((60, "shot", None, np.nan, np.nan, np.nan), (70, "pass", "successful", np.nan, np.nan, np.nan))
    assert first_line_break(c, 125) == (None, None)


def test_first_in_window_is_inclusive_and_sorted():
    starts = [10, 40, 75, 120]
    assert first_in(starts, 41, 100) == 75
    assert first_in(starts, 40, 100) == 40
    assert first_in(starts, 76, 119) is None


def test_behind_the_ball_is_goal_side_for_the_defending_team():
    # attack towards +x: the defending team's own goal is at +x
    assert behind_ball([5.0, 12.0, 20.0, 10.0], 10.0) == 2      # a player level with the ball is not behind it


def test_release_categories():
    from bodystates.duel import release
    assert release(3.5, "pass", "successful", True) == "still on the ball"          # still holding at 3 s
    assert release(2.0, "pass", "successful", True) == "line-breaking pass"
    assert release(2.0, "pass", "successful", False) == "other completed pass"
    assert release(2.0, "pass", "offside", True) == "unsuccessful pass"             # offside = unsuccessful
    assert release(1.0, "possession_loss", None, False) == "possession lost"
    assert release(1.0, "foul_suffered", None, False) == "other"
    assert release(3.0, "shot", None, False, t=3.0) == "other"                     # released exactly at 3 s


def test_approach_speed_towards_and_away_from_the_ball():
    from bodystates.duel import approach_speed
    assert abs(approach_speed(0, 0, 5.0, 0.0, 10, 0) - 5.0) < 1e-9        # running straight at the ball
    assert abs(approach_speed(0, 0, 5.0, 180.0, 10, 0) + 5.0) < 1e-9      # running straight away
    assert abs(approach_speed(0, 0, 4.0, 90.0, 10, 0)) < 1e-9             # running across


def test_penalty_box_for_the_attack():
    from bodystates.danger import in_box
    # pitch 105 m: the box the attack attacks starts at x = 52.5 - 16.5 = 36
    assert in_box([40, 35, 40, 53], [0, 0, 21, 0], 105.0).tolist() == [True, False, False, False]


def test_angle_between_vectors():
    from bodystates.from_tracking import angle_between
    assert abs(angle_between((1, 0), (0, 1)) - 90) < 1e-9
    assert abs(angle_between((1, 0), (-2, 0)) - 180) < 1e-9
    assert np.isnan(angle_between((0, 0), (1, 0)))
