"""3D viewer of clips: every player's body and body states, with optional annotations.

The viewer is a static page (``viewer_template.html``, three.js) that loads one
small JavaScript file per clip, so any number of clips can be exported without a
heavy page. A clip is a window of frames of a match with pose:

* every player's position at every frame, his full body (29 joints) where the pose
  is known and he is near the ball, and his body states (move, chest, head) from
  :mod:`bodystates.states`;
* the ball;
* optionally a ``story``: annotations added by a study (roles of some players,
  events on the time line, a short text and a card of numbers).

Coordinates are rotated so that the defending team defends the goal at +x.
Usage: build the clips with :func:`build_clips` (one match at a time, reading the
pose archive once) and write the page with :func:`write`.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import extract, match, paths, states

JOINTS = ["nose", "neck", "lEar", "rEar", "lEye", "rEye", "lShoulder", "rShoulder", "lElbow", "rElbow",
          "lWrist", "rWrist", "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle",
          "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe", "lThumb", "lPinky", "rThumb", "rPinky"]
FEET = [JOINTS.index(n) for n in ("lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe", "rBigToe", "lSmallToe", "rSmallToe")]
FOOT_Z = 0.04
FPS = 25
MOVE = {"still": "s", "forward": "f", "sideways": "l", "backward": "b"}
FACE = {"ball": "b", "side": "s", "back": "k"}
GAZE = {"ball": "b", "away": "a"}
TEMPLATE = Path(__file__).with_name("viewer_template.html")


def smooth_and_ground(J: np.ndarray) -> np.ndarray:
    """Centred 3-frame mean of each joint (only where the frame has a pose), then feet on the ground.

    `J` has shape (frames, joints, 3). The height of the pose is reliable only
    relative to the body, so the lowest foot joint is put at ``FOOT_Z``.
    """
    have = np.isfinite(J).any(axis=(1, 2))
    pad = np.pad(J, ((1, 1), (0, 0), (0, 0)), constant_values=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S = np.nanmean(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
        S[~have] = np.nan
        low = np.nanmin(S[:, FEET, 2], axis=1)
    S[:, :, 2] -= (low - FOOT_Z)[:, None]
    return S


def _r(v, nd=2):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _clip(match_id: int, spec: dict, records: dict, info: pd.DataFrame, sti: pd.DataFrame, near_m: float) -> dict:
    frames = list(range(int(spec["start"]), int(spec["end"]) + 1))
    team_of = dict(zip(info.player_id, info.team_id))
    defending = int(spec["defending_team"])
    attacking = next(t for t in match.teams(match_id) if int(t) != defending)
    period = next(records[f]["period"] for f in frames if f in records)
    s = match.attack_sign(match_id, int(attacking), int(period))       # the attack goes towards +x
    ball, players = [], {}
    for i, f in enumerate(frames):
        rec = records.get(f, {})
        bd = rec.get("ball_data") or {}
        b = [_r(s * bd["x"]), _r(s * bd["y"]), _r(bd.get("z") if bd.get("z") is not None else 0.11)] if bd.get("x") is not None else None
        ball.append(b)
        for p in rec.get("player_data") or []:
            pid = p["player_id"]
            if pid not in team_of or p.get("x") is None:
                continue
            P = players.setdefault(pid, {"pos": [None] * len(frames), "J": np.full((len(frames), len(JOINTS), 3), np.nan)})
            P["pos"][i] = [_r(s * p["x"]), _r(s * p["y"])]
            near = b is None or np.hypot(s * p["x"] - b[0], s * p["y"] - b[1]) <= near_m
            if near and p.get("joints"):
                for k, n in enumerate(JOINTS):
                    if n in p["joints"]:
                        P["J"][i, k] = p["joints"][n]["xyz"]
    out = []
    for pid, P in players.items():
        J = P["J"]
        J[:, :, :2] *= s
        J = smooth_and_ground(J)
        joints = [None if not np.isfinite(J[i]).any() else [_r(v) for v in J[i].ravel()] for i in range(len(frames))]
        sub = sti.reindex(pd.MultiIndex.from_arrays([np.full(len(frames), pid), frames]))
        code = lambda col, mp: "".join(mp.get(str(v), "u") for v in sub[col].astype(str))  # noqa: E731
        row = info[info.player_id == pid].iloc[0]
        out.append({"pid": int(pid), "team": "def" if team_of[pid] == defending else "att",
                    "number": int(row.number) if pd.notna(row.number) else None, "name": row["name"], "role": row.role,
                    "pos": P["pos"], "joints": joints, "move": code("move", MOVE), "face": code("facing", FACE),
                    "gaze": code("gaze", GAZE), "speed": [_r(v, 1) for v in sub.speed.to_numpy(float)]})
    return {"id": spec["id"], "title": spec["title"], "section": spec["section"], "kind": spec.get("kind", ""),
            "match": int(match_id), "matchTitle": match.title(match_id), "pitch": [float(v) for v in match.pitch_size(match_id)],
            "t0": int(spec["t0"]) - int(spec["start"]), "ball": ball, "players": out, "story": spec.get("story")}


def build_clips(match_id: int, specs: list[dict], near_m: float = 25.0) -> list[dict]:
    """Clips of one match. Each spec: ``id``, ``title``, ``section``, ``start`` and ``end`` (pose frames),
    ``t0`` (the frame shown as time zero), ``defending_team``, and optionally ``kind`` and ``story``."""
    if not specs:
        return []
    frames = sorted({f for sp in specs for f in range(int(sp["start"]), int(sp["end"]) + 1)})
    records = extract.read_frames(paths.pose_archive(match_id), frames)
    info = match.players_info(match_id)
    st = states.body_states(match_id)
    sti = st[st.frame.isin(frames)][["player_id", "frame", "move", "facing", "gaze", "speed"]].set_index(["player_id", "frame"])
    return [_clip(match_id, sp, records, info, sti, near_m) for sp in specs]


def write(clips: list[dict], out_dir: Path, title: str = "The defender's body · viewer",
          results: dict | None = None, assets: dict | None = None) -> Path:
    """Write the page (``index.html``), the list of clips (``manifest.js``) and one file per clip (``clips/``).

    `results`: optional study results, keyed by measure, that a clip's ``story["result"]["measure"]``
    refers to (raw curves by group and estimates, drawn under the 3D view). `assets`: optional
    files copied next to the page, {name: source path} (e.g. ``summary.png``, the overview figure).
    """
    out_dir = Path(out_dir)
    cdir = out_dir / "clips"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    for c in clips:
        payload = json.dumps(c, separators=(",", ":"))
        (cdir / f"{c['id']}.js").write_text(f"window.CLIPS=window.CLIPS||{{}};window.CLIPS[{json.dumps(c['id'])}]={payload};")
    manifest = {"title": title, "joints": JOINTS, "fps": FPS, "results": results or {},
                "overview": "summary.png" if assets and "summary.png" in assets else None,
                "clips": [{"id": c["id"], "title": c["title"], "section": c["section"], "kind": c["kind"]} for c in clips]}
    (out_dir / "manifest.js").write_text("window.MANIFEST=" + json.dumps(manifest, separators=(",", ":")) + ";")
    for name, src in (assets or {}).items():
        shutil.copy(src, out_dir / name)
    shutil.copy(TEMPLATE, out_dir / "index.html")
    return out_dir / "index.html"
