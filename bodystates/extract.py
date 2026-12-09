"""Stream a Body Pose archive once and keep only what the analysis needs.

A match is ~3.3 GB of JSON (29 joints x ~30 players x ~150k frames at 25 fps).
Reading it takes minutes, so it is done once and written to two parquet tables
of a few tens of MB:

* ``{match}_players.parquet``: one row per player per frame with a position:
  ``frame, player_id, x, y, detected, has_pose`` + the raw angles and errors of
  :data:`bodystates.pose.FIELDS`.
* ``{match}_frames.parquet``: one row per frame: period, ball, possession and
  the pitch area seen by the camera (``image_corners_projection``), which
  explains where pose can exist at all.

Frame numbers stay on the 25 fps pose clock: ``pose_frame = 2.5 * tracking_frame``.
"""

from __future__ import annotations

import json
import math
import re
import time
import zipfile
from array import array
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import paths, pose

CORNERS = ("x_top_left", "y_top_left", "x_bottom_left", "y_bottom_left",
           "x_bottom_right", "y_bottom_right", "x_top_right", "y_top_right")

NAN = float("nan")


def _num(v) -> float:
    return NAN if v is None else float(v)


def _member(zf: zipfile.ZipFile) -> str:
    return next(n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX"))


FRAME_RE = re.compile(rb'"frame":\s*(\d+)')


def read_frames(archive: Path, frames) -> dict[int, dict]:
    """Full pose records (all 29 joints) for the requested frames.

    Streams the archive once and decodes only the wanted lines, so the cost is
    the decompression (~15 s per match), not the JSON parsing.
    """
    wanted = {int(f) for f in frames}
    out: dict[int, dict] = {}
    with zipfile.ZipFile(archive) as zf, zf.open(_member(zf)) as fh:
        for line in fh:
            m = FRAME_RE.search(line, 0, 64)
            if m and int(m.group(1)) in wanted:
                out[int(m.group(1))] = json.loads(line)
                if len(out) == len(wanted):
                    break
    return out


def extract(archive: Path, players_out: Path, frames_out: Path, progress_every: int = 20000) -> None:
    """Write the players and frames tables for one pose archive."""
    p = {"frame": array("i"), "player_id": array("i"), "x": array("f"), "y": array("f"),
         "detected": array("b"), "has_pose": array("b")}
    p |= {f: array("f") for f in pose.FIELDS}
    f = {"frame": array("i"), "period": array("b"), "ball_x": array("f"), "ball_y": array("f"),
         "ball_z": array("f"), "ball_detected": array("b"), "possession_player_id": array("i"),
         "possession_group": []}
    f |= {c: array("f") for c in CORNERS}
    empty = (NAN, math.inf) * (len(pose.FIELDS) // 2)

    with zipfile.ZipFile(archive) as zf, zf.open(_member(zf)) as fh:
        for i, line in enumerate(fh):
            rec = json.loads(line)
            players = rec.get("player_data") or []
            if rec.get("period") is None or not players:
                continue
            frame = rec["frame"]

            ball = rec.get("ball_data") or {}
            poss = rec.get("possession") or {}
            cam = rec.get("image_corners_projection") or {}
            f["frame"].append(frame)
            f["period"].append(rec["period"])
            f["ball_x"].append(_num(ball.get("x")))
            f["ball_y"].append(_num(ball.get("y")))
            f["ball_z"].append(_num(ball.get("z")))
            f["ball_detected"].append(bool(ball.get("is_detected")))
            f["possession_player_id"].append(poss.get("player_id") or -1)
            f["possession_group"].append(poss.get("group"))
            for c in CORNERS:
                f[c].append(_num(cam.get(c)))

            for pl in players:
                if pl.get("x") is None:
                    continue
                joints = pl.get("joints")
                p["frame"].append(frame)
                p["player_id"].append(pl["player_id"])
                p["x"].append(pl["x"])
                p["y"].append(pl["y"])
                p["detected"].append(bool(pl.get("is_detected")))
                p["has_pose"].append(bool(joints))
                for name, value in zip(pose.FIELDS, pose.orientation(joints) if joints else empty):
                    p[name].append(value)

            if progress_every and i % progress_every == 0:
                print(f"  frame {frame}, {len(p['frame']):,} player-frames", flush=True)

    players_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_table(p), players_out, compression="zstd")
    pq.write_table(_table(f), frames_out, compression="zstd")


BOOLEAN = {"detected", "has_pose", "ball_detected"}


def _table(cols: dict) -> pa.Table:
    out = {}
    for name, values in cols.items():
        if isinstance(values, list):
            out[name] = pa.array(values, pa.string())
        else:
            arr = np.frombuffer(values, dtype=np.dtype(values.typecode))
            out[name] = pa.array(arr.astype(bool) if name in BOOLEAN else arr)
    return pa.table(out)


def prepare(match_id: int, refresh: bool = False, verbose: bool = True) -> Path:
    """Once per match: read the pose archive and write the two parquet tables everything else uses (~1 min).

    Needs ``<data>/bodypose/<match_id>.jsonl.zip`` (see :mod:`bodystates.paths`). Does nothing if the
    tables already exist, unless `refresh`. Returns the players table.
    """
    out = paths.players_table(match_id)
    if out.exists() and not refresh:
        if verbose:
            print(f"{match_id}: already prepared ({out})")
        return out
    archive = paths.pose_archive(match_id)
    if not archive.exists():
        raise FileNotFoundError(f"{archive} not found: download it first (bodystates.download or scripts/get_data.py)")
    if verbose:
        print(f"{match_id}: reading {archive} ...", flush=True)
    t0 = time.time()
    extract(archive, out, paths.frames_table(match_id), progress_every=20000 if verbose else 0)
    if verbose:
        print(f"{match_id}: done in {time.time() - t0:.0f} s -> {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return out
