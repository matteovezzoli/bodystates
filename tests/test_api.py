"""The front door of the package: names importable from ``bodystates`` and the data folder."""

from pathlib import Path

import pytest

import bodystates
from bodystates import paths


def test_front_door_names():
    for name in bodystates.__all__:
        assert hasattr(bodystates, name), name
    assert callable(bodystates.body_states) and callable(bodystates.prepare)
    assert bodystates.MOVE_STATES == ("still", "forward", "sideways", "backward", "unknown")


def test_set_data_dir_moves_every_path(tmp_path):
    before = paths.DATA
    try:
        out = bodystates.set_data_dir(tmp_path)
        assert out == tmp_path.resolve()
        assert paths.pose_archive(1) == tmp_path.resolve() / "bodypose" / "1.jsonl.zip"
        assert paths.players_table(1) == tmp_path.resolve() / "derived" / "1_players.parquet"
        assert paths.match_dir(1) == tmp_path.resolve() / "opendata" / "data" / "matches" / "1"
    finally:
        bodystates.set_data_dir(before)
    assert paths.DATA == Path(before).resolve()


def test_prepare_says_what_is_missing(tmp_path):
    before = paths.DATA
    try:
        bodystates.set_data_dir(tmp_path)
        with pytest.raises(FileNotFoundError, match="get_data"):
            bodystates.prepare(123, verbose=False)
    finally:
        bodystates.set_data_dir(before)
