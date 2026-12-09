"""The front door of the package: names importable from ``bodystates`` and the data folder."""

import urllib.error
import zipfile
from pathlib import Path

import pytest

import bodystates
from bodystates import fetch, paths


def test_front_door_names():
    for name in bodystates.__all__:
        assert hasattr(bodystates, name), name
    assert callable(bodystates.body_states) and callable(bodystates.prepare) and callable(bodystates.download)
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


@pytest.fixture
def data_dir(tmp_path):
    before = paths.DATA
    bodystates.set_data_dir(tmp_path)
    yield tmp_path.resolve()
    bodystates.set_data_dir(before)


def _fake_web(monkeypatch, missing=()):
    """Replace the network: write a small file (a zip for the pose archives), or answer 404 for `missing` urls."""
    calls = []

    def fake(url, out, verbose=True):
        calls.append(url)
        if any(m in url for m in missing):
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".zip":
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("x.jsonl", "{}")
        else:
            out.write_text("x")

    monkeypatch.setattr(fetch, "fetch_file", fake)
    return calls


def test_download_puts_files_where_the_package_reads_them(data_dir, monkeypatch):
    calls = _fake_web(monkeypatch)
    assert bodystates.download(123, prepare=False, verbose=False) == data_dir
    assert (paths.match_dir(123) / "123_match.json").exists()
    assert (paths.match_dir(123) / "123_dynamic_events.csv").exists()
    assert fetch.is_zip(paths.pose_archive(123))
    assert len(calls) == 3
    bodystates.download([123], prepare=False, verbose=False)      # already there: nothing downloaded again
    assert len(calls) == 3


def test_download_without_pose(data_dir, monkeypatch):
    calls = _fake_web(monkeypatch)
    bodystates.download(123, pose=False, verbose=False)
    assert len(calls) == 2 and not paths.pose_archive(123).exists()


def test_download_says_what_does_not_exist(data_dir, monkeypatch):
    _fake_web(monkeypatch, missing=["opendata-bodypose"])
    with pytest.raises(FileNotFoundError, match="no Body Pose archive for match 123"):
        bodystates.download(123, prepare=False, verbose=False)
    _fake_web(monkeypatch, missing=["456_match.json"])
    with pytest.raises(FileNotFoundError, match="not in the SkillCorner open data"):
        bodystates.download(456, prepare=False, verbose=False)
