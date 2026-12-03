"""Labelling page with the animated 3D body for validation v2 (23 November 2026).

Same 105 cases and ids as ``validation/labelling_page.html``, but instead of the
tool's arrows each case is a short clip of the defender's full body (29 joints),
the ball, the other players as simple figures and the defender's path on the
ground. Nothing on the page tells what the tool decided: ``key.csv`` is read
without its ``state`` column.

Clips: gaze cases from 0.5 s before to 0.5 s after the window (as in the
images); movement episodes whole, or their middle 3 s when longer. Joints are
shown as recorded except for a centred 3-frame mean (0.12 s) to remove jitter,
and are put on the ground (lowest foot joint at 4 cm) because the height of the
pose is reliable only relative to the body. Coordinates are rotated so that the
defender's own goal is always towards +x.

If ``proposed_reading.csv`` (id, answer, confidence, reason: a proposed reading made
without the key) is next to the key, it is shown beside each case.

Output: ``labelling_page_3d.html`` next to the key (needs internet for three.js).
Duels (validation v4, ``tipo == "duello"``, key from ``scripts/make_validation_duels.py``):
from 0.5 s before to 1.2 s after the start of the retreat, with the marks "inizio" and
"fine" on the 0.4 s that decide the study's group.

Usage: .venv/bin/python scripts/make_validation_3d.py [set]   (no set: validation/, "v3" or "v4": that folder)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import extract, match, paths  # noqa: E402
from bodystates.viewer import JOINTS, smooth_and_ground  # noqa: E402

OUT = ROOT / "validation"
CTX = 12          # 0.5 s around gaze windows
MAX_MOVE = 75     # 3 s at most for movement clips
DUEL_PRE, DUEL_POST = 12, 30      # duels (v4): 0.48 s before and 1.2 s after the start


def clip(r) -> tuple[int, int, list[int] | None]:
    """First and last frame of the clip and, for gaze and duels, the clip indices of window start and end."""
    if r.tipo == "sguardo":
        a, b = int(r.start) - CTX, int(r.end) + CTX
        return a, b, [CTX, b - a - CTX]
    if r.tipo == "duello":           # validation v4: the first 0.4 s of a duel, from 0.5 s before to 1.2 s after
        a, b = int(r.start) - DUEL_PRE, int(r.start) + DUEL_POST
        return a, b, [DUEL_PRE, DUEL_PRE + int(r.end) - int(r.start) + 1]
    a, b = int(r.start), int(r.end)
    if b - a + 1 > MAX_MOVE:
        a = (a + b) // 2 - MAX_MOVE // 2
        b = a + MAX_MOVE - 1
    return a, b, None


def r2(v) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), 2)


def build_case(r, records: dict, team_of: dict, teams: list[int], pitch) -> dict:
    a, b, marks = clip(r)
    pid = int(r.player_id)
    own = team_of[pid]
    opp = next(t for t in teams if t != own)
    period = next(records[f]["period"] for f in range(a, b + 1) if f in records)
    s = match.attack_sign(int(r.match_id), opp, int(period))      # attack towards +x after rotating by s
    F = b - a + 1
    J = np.full((F, len(JOINTS), 3), np.nan)
    pos, ball, others = [], [], []
    for i, f in enumerate(range(a, b + 1)):
        rec = records.get(f, {})
        pl = rec.get("player_data") or []
        me = next((p for p in pl if p["player_id"] == pid), None)
        if me and me.get("joints"):
            for k, n in enumerate(JOINTS):
                if n in me["joints"]:
                    J[i, k] = me["joints"][n]["xyz"]
        pos.append([r2(s * me["x"]), r2(s * me["y"])] if me and me.get("x") is not None else None)
        bd = rec.get("ball_data") or {}
        ball.append([r2(s * bd["x"]), r2(s * bd["y"]), r2(bd.get("z") if bd.get("z") is not None else 0.11)]
                    if bd.get("x") is not None else None)
        o = []
        for p in pl:
            if p["player_id"] != pid and p.get("x") is not None and p["player_id"] in team_of:
                o += [r2(s * p["x"]), r2(s * p["y"]), int(team_of[p["player_id"]] == own)]
        others.append(o)
    J[:, :, :2] *= s
    J = smooth_and_ground(J)
    joints = [None if not np.isfinite(J[i]).any() else
              [None if not np.isfinite(v) else round(float(v), 3) for v in J[i].ravel()] for i in range(F)]
    # fill the defender's position from the hips when the tracking position is missing
    for i in range(F):
        if pos[i] is None and joints[i] is not None:
            mh = J[i, JOINTS.index("midHip")]
            pos[i] = [r2(mh[0]), r2(mh[1])]
    return {"id": r.id, "tipo": r.tipo, "marks": marks, "pitch": [float(pitch[0]), float(pitch[1])],
            "pos": pos, "ball": ball, "others": others, "joints": joints}


def build_all(base: Path = OUT) -> dict:
    """The clips of all cases (no answers of the tool: only these columns of the key are read)."""
    key = pd.read_csv(base / "key.csv", usecols=["id", "tipo", "match_id", "player_id", "start", "end"])
    cases = {}
    for m in paths.POSE_MATCHES:
        sub = key[key.match_id == m]
        frames = sorted({f for r in sub.itertuples() for f in range(clip(r)[0], clip(r)[1] + 1)})
        records = extract.read_frames(paths.pose_archive(m), frames)
        info = match.players_info(m)
        team_of = dict(zip(info.player_id, info.team_id))
        teams = list(match.teams(m))
        for r in sub.itertuples():
            cases[r.id] = build_case(r, records, team_of, teams, match.pitch_size(m))
        print(f"match {m}: {len(sub)} cases")
    return {"joints": JOINTS, "cases": [cases[i] for i in sorted(cases)]}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "v2"
    base = OUT if name == "v2" else OUT / name
    data = build_all(base)
    notes = base / "proposed_reading.csv"
    if notes.exists():
        proposed = pd.read_csv(notes, dtype=str).fillna("").set_index("id")
        for c in data["cases"]:
            if c["id"] in proposed.index:
                row = proposed.loc[c["id"]]
                c["proposed"] = {"risposta": row.answer, "sicurezza": row.confidence, "motivo": row.reason}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    template = (Path(__file__).with_name("etichetta3d_template.html")).read_text()
    out = base / "labelling_page_3d.html"
    out.write_text(template.replace("/*DATA*/", payload).replace("__SET__", name))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
