"""Where the raw and derived data live. Nothing under data/ goes to GitHub.

The data folder is, in order of preference: the environment variable
``BODYSTATES_DATA``; the ``data/`` folder of this repository when it exists;
``data/`` in the current working directory. It can also be set from code with
:func:`set_data_dir` (before reading any match). Inside it:

* ``opendata/``: the SkillCorner open data (github.com/SkillCorner/opendata);
* ``bodypose/``: the Body Pose archives ``<match_id>.jsonl.zip`` (Hugging Face);
* ``derived/``: the tables written by :func:`bodystates.prepare` and the cached states.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

#: The only matches with Body Pose in the open data.
POSE_MATCHES = (1925299, 1996435)


def _default_data() -> Path:
    env = os.environ.get("BODYSTATES_DATA")
    if env:
        return Path(env).expanduser().resolve()
    if (ROOT / "data").exists():          # a checkout of the repository
        return ROOT / "data"
    return Path.cwd() / "data"


DATA = OPENDATA = BODYPOSE = DERIVED = Path()


def set_data_dir(path) -> Path:
    """Use `path` as the data folder (with ``opendata/``, ``bodypose/`` and ``derived/`` inside). Returns it."""
    global DATA, OPENDATA, BODYPOSE, DERIVED
    DATA = Path(path).expanduser().resolve()
    OPENDATA = DATA / "opendata"          # clone of github.com/SkillCorner/opendata
    BODYPOSE = DATA / "bodypose"          # full pose archives from Hugging Face
    DERIVED = DATA / "derived"            # parquet tables written by prepare()
    return DATA


set_data_dir(_default_data())


def match_dir(match_id: int) -> Path:
    return OPENDATA / "data" / "matches" / str(match_id)


def pose_archive(match_id: int) -> Path:
    return BODYPOSE / f"{match_id}.jsonl.zip"


def players_table(match_id: int) -> Path:
    return DERIVED / f"{match_id}_players.parquet"


def frames_table(match_id: int) -> Path:
    return DERIVED / f"{match_id}_frames.parquet"
