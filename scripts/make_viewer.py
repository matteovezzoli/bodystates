"""Build the 3D viewer (``viewer/index.html``): the tool on every player, with the study's duels as chapters.

Five sections:

* **Same run, different body**: the two duels of figure 1 side by side and in sync
  (``scripts/make_figure1.py`` chooses them by a rule), to switch between what the
  tracking sees and what the body shows.
* **Chapters**: one duel for each situation of the study, chosen by a rule written
  here (the duel of that situation in which the first defender, and the teammate who
  double-teams when there is one, have a known pose for the largest share of the
  clip). They carry the study's annotations. They illustrate; the evidence is in
  notebooks 05–06.
* **Explore the duels**: the 541 duels in a 2×2 table (facing / runs back × a teammate steps in on the
  carrier within 3 s or not), with the study's counts and five duels drawn at random per cell (seed 2027).
* **The tool on every player**: for each match, the 5 s before a shot, every player with his body states.
  (Until 2 December: twelve random examples and one moment.)

Scalable: ``--all-duels`` exports every duel of the study (instead of the table), and
``--clip MATCH:START:END`` adds any window of pose frames of a pose match.

Usage: PYTHONPATH=. .venv/bin/python scripts/make_viewer.py [--all-duels] [--clip 1925299:30000:30200 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import duel, from_tracking, match, paths, retreat, states, viewer  # noqa: E402

OUT = ROOT / "viewer"
RES = ROOT / "results"
PRE, POST = 25, 75          # duels: 1 s before to 3 s after the start
NO_HELP_M = 3.0             # the "no help" chapter: no teammate this close to the carrier within 3 s (illustration only)
OPEN_PLAY = "in open play (the first defender in his own half and outside the box, the carrier at least 25 m from goal)"


def open_play(d: pd.DataFrame) -> pd.Series:
    """Chapters show typical duels: the same rule as figure 1 (``scripts/make_figure1.py``)."""
    in_box = (d.goal_dist <= 16.5) & (d.abs_y <= 20.16)
    return ~in_box & (d.goal_dist <= 52.5) & (d.c_dist_to_goal_m >= 25)
SEED = 2027
ORD = {1: "nearest", 2: "2nd nearest", 3: "3rd nearest"}

# the study's results shown under the 3D view: measure → (column of the time of the event, title,
# saved estimates (notebook, section, measure), grid row or None, verdict override or None)
MEASURES = {
    "double": ("t_double", "Double-team on the carrier", ("05", "7", "double"), ("05", "12", "double"), None),
    "by_other": ("t_by_other", "Double-team by a teammate other than the nearest one", ("06", "8", "by_other"), None, "holds, at the limit"),
    "line": ("t_line", "A pass breaks a line", ("05", "7", "line"), ("05", "14", "line"), None),
    "beaten": ("t_beaten", "First defender beaten", ("05", "7", "beaten"), None, None),
    "hold": ("t_hold", "The carrier still has the ball", ("05", "10", "hold"), None, "holds, at the limit"),
}
STILL = {"hold"}            # measures drawn as "still not happened by t" (the carrier still has the ball)
STEP = 0.04                 # the raw curves, one point per pose frame


def study_results(d: pd.DataFrame) -> dict:
    """For each measure: raw curves by group (share of duels in which the event has happened by t) and the
    saved estimates of notebooks 05–06 (facing − runs back in the same situation), with a short text."""
    R = pd.concat([pd.read_csv(f, dtype={"notebook": str, "section": str}) for f in sorted(RES.glob("0*.csv"))], ignore_index=True)

    def est(nb, sec, meas, version="with carrier speed"):
        return R[(R.notebook == nb) & (R.section == sec) & (R.measure == meas) & (R.version == version)].sort_values("t")

    f1 = lambda x: f"{x:+.1f}".replace("-", "−")  # noqa: E731
    grid_t = np.round(np.arange(0, 3 + 1e-9, STEP), 2)
    out = {}
    for key, (col, title, src, grid, override) in MEASURES.items():
        e = est(*src)
        last = e.iloc[-1]
        joint_at = [float(t) for t in e[(e.joint_low > 0) | (e.joint_high < 0)].t]
        point = bool((last.low > 0) or (last.high < 0))
        verdict = override or ("holds" if joint_at else ("signal" if point else "no difference"))
        text = (f"In the same situation (context 1 s before the start, carrier acceleration, match): "
                f"<b>{f1(last.tau)} points</b> at 3 s (95% interval {f1(last.low)} to {f1(last.high)}). ")
        text += (f"The joint band over the six instants excludes zero at {', '.join(f'{t:g}' for t in joint_at)} s"
                 + (", by a thin margin. " if override else ". ") if joint_at else "The joint band includes zero at every instant. ")
        if grid is not None:
            g = R[(R.notebook == grid[0]) & (R.section == grid[1]) & (R.measure == grid[2]) & (R.version == "grid")].iloc[0]
            text += (f"Over 1,215 combinations of thresholds {g.grid_positive:.0%} are positive (median at H = 3 s {f1(g.grid_median_H3)}); "
                     f"placebo: {int(g.placebo_beyond)} of 1,000 shuffles as far from zero. "
                     f"<b>Typical value: about {f1(round(g.grid_median_H3)).replace('.0', '')} points.</b>")
        if key == "by_other":
            m = est("06", "8", "by_mate").iloc[-1]
            text += f" Double-teams by the nearest teammate: {f1(m.tau)} ({f1(m.low)} to {f1(m.high)}), no difference."
        if key == "line":
            c = est("05", "11", "line-breaking pass").iloc[-1]
            text += f" The carrier's own line-breaking pass: {f1(c.tau)} ({f1(c.low)} to {f1(c.high)})."
        still = key in STILL
        curves = {g: [round(100 * float(((d.loc[d.group == g, col] > t) if still else (d.loc[d.group == g, col] <= t)).mean()), 2)
                      for t in grid_t] for g in ("facing", "runs back")}
        if key == "hold":
            text += (f" Raw: at 3 s the carrier still has the ball in {curves['facing'][-1]:.0f}% of the duels facing the play and "
                     f"{curves['runs back'][-1]:.0f}% of those running back; up to 1.5 s there is no difference.")
        out[key] = {"title": title, "verdict": verdict, "text": text, "t": grid_t.tolist(), **curves, "still": still,
                    "n": {g: int((d.group == g).sum()) for g in ("facing", "runs back")},
                    "est": [{"t": float(r.t), "tau": round(float(r.tau), 2), "low": round(float(r.low), 2), "high": round(float(r.high), 2),
                             "jl": round(float(r.joint_low), 2), "jh": round(float(r.joint_high), 2)} for r in e.itertuples()],
                    "source": f"notebook {src[0]} § {src[1]}" + (f", grid § {grid[1]}" if grid else "")}
    return out


def duels() -> pd.DataFrame:
    """The duels of the main specification with their record, second defender and context at −1 s."""
    eps = pd.concat([retreat.episodes(m) for m in paths.POSE_MATCHES], ignore_index=True)
    eps = eps[eps.group != "unknown"]
    rec = pd.concat([duel.duel_record(m, eps[eps.match_id == m]) for m in paths.POSE_MATCHES], ignore_index=True)
    sec = pd.concat([duel.second_defender(m, eps[eps.match_id == m], times=(0.0,)) for m in paths.POSE_MATCHES], ignore_index=True)
    ctx = pd.concat([retreat.context_at(m, eps[eps.match_id == m]) for m in paths.POSE_MATCHES], ignore_index=True)
    d = (eps.merge(rec, on="key").merge(sec[["key", "mate_id"]], on="key")
         .merge(ctx.rename(columns=lambda c: c if c == "key" else c + "_pre"), on="key"))
    split = pd.concat([duel.double_team_split(m, d[d.match_id == m], d.loc[d.match_id == m, "mate_id"]) for m in paths.POSE_MATCHES],
                      ignore_index=True)
    d = d.merge(split, on="key")
    # where the duel is played: distance of the first defender from his goal line and from the middle of the pitch
    where = pd.concat([from_tracking.features(m, d[d.match_id == m]) for m in paths.POSE_MATCHES], ignore_index=True)
    d = d.merge(where[["key", "goal_dist", "abs_y"]], on="key")
    d["kind"] = d.group + np.where(d.t_double <= 3, " · double-team", " · no double-team")
    # share of the clip with a known chest, for the first defender and for the teammate who double-teams
    for m in paths.POSE_MATCHES:
        st = states.body_states(m)[["player_id", "frame", "facing"]]
        known = st[st.facing.astype(str) != "unknown"].set_index(["player_id", "frame"]).index
        for col, out in [("defender_id", "cov_defender"), ("double_player", "cov_doubler")]:
            s = d.match_id == m
            d.loc[s, out] = [np.mean(pd.MultiIndex.from_arrays([np.full(PRE + POST + 1, p), np.arange(f - PRE, f + POST + 1)]).isin(known))
                             if np.isfinite(p) else np.nan for p, f in zip(d.loc[s, col], d.loc[s, "start"])]
    return d


CHAPTERS = [   # title, kind, rule, selection, pose coverage of whom, result shown under the view
    ("Delaying, and help arrives from farther away", "facing · double-team",
     "facing the play, and a teammate other than the nearest one engages the carrier within 2 s",
     lambda d: (d.group == "facing") & (d.t_double <= 2) & (d.double_player != d.mate_id), "both", "by_other"),
    ("Running back: no help", "runs back · no double-team",
     "runs back, no teammate engaging the carrier at the start or within 3 s (SkillCorner engagements on anyone), "
     f"and no teammate within {NO_HELP_M:g} m of the carrier in those 3 s",
     lambda d: (d.group == "runs back") & ~(d.t_double <= 3) & ~(d.t_double_any <= 3) & ~d.engaged_at_start.astype(bool),
     "defender", "double"),
    ("Delaying: the carrier has to let the ball go early", "facing · early release",
     "facing the play, a teammate engages the carrier within 2 s and the carrier lets the ball go within 2.5 s, "
     "not with a pass that breaks a line (that is the next chapter)",
     lambda d: (d.group == "facing") & (d.t_double <= 2) & (d.t_hold <= 2.5) & (d.release != "line-breaking pass"), "both", "hold"),
    ("Delaying, and the carrier passes through the lines", "facing · line-breaking pass",
     "facing the play, and the carrier's own pass breaks a line within 3 s",
     lambda d: (d.group == "facing") & (d.release == "line-breaking pass"), "defender", "line"),
]


def closest_mate_m(r: pd.Series) -> float:
    """Smallest distance (m) between the carrier and a teammate of the first defender, from 0 to 3 s."""
    st = states.body_states(int(r.match_id))
    w = st[st.frame.between(int(r.start), int(r.start) + POST)][["player_id", "frame", "team_id", "x", "y"]]
    car = w[w.player_id == int(r.carrier_id)].set_index("frame")[["x", "y"]].add_suffix("_c")
    mates = w[(w.team_id == int(r.team_id)) & (w.player_id != int(r.defender_id))].join(car, on="frame")
    dist = np.hypot(mates.x - mates.x_c, mates.y - mates.y_c)
    return float(dist.min()) if dist.notna().any() else np.inf


def pick_chapters(d: pd.DataFrame) -> list[tuple]:
    out, used = {}, set()
    order = sorted(range(len(CHAPTERS)), key=lambda k: CHAPTERS[k][0].endswith("no help"))   # "no help" last: the others keep their duel
    for k in order:
        title, kind, rule, sel, by, result = CHAPTERS[k]
        c = d[sel(d) & open_play(d) & ~d.key.isin(used)].copy()          # typical duels, each in one chapter only
        if c.empty:
            continue
        c["score"] = c.cov_defender if by == "defender" else c.cov_defender + c.cov_doubler.fillna(0)
        c = c.sort_values(["score", "key"], ascending=[False, True])
        if title.endswith("no help"):        # an example of no help must not show a teammate arriving on the carrier
            c = c[[closest_mate_m(r) > NO_HELP_M for r in c.head(30).itertuples()] + [False] * max(len(c) - 30, 0)]
            if c.empty:
                continue
        out[k] = (title, kind, rule, result, c.iloc[0])
        used.add(c.iloc[0].key)
    return [out[k] for k in sorted(out)]


def already_engaging(r: pd.Series) -> tuple[int, float] | None:
    """A teammate whose SkillCorner engagement on the carrier had already started when the duel started (the
    study's control ``engaged_at_start``): his id and when it started, in seconds from the start (negative)."""
    if not bool(r.engaged_at_start):
        return None
    e = duel._engagements(int(r.match_id))
    e = e[(e.team_id == r.team_id) & (e.player_id != r.defender_id) & (e.player_in_possession_id == r.carrier_id)
          & (e.pose_start < r.start) & (e.pose_end >= r.start)].sort_values("pose_start")
    return (int(e.player_id.iat[-1]), (int(e.pose_start.iat[-1]) - int(r.start)) / 25) if len(e) else None


def duel_spec(r: pd.Series, cid: str, title: str, section: str, kind: str, note: str, result: str = "double") -> dict:
    yesno = lambda t: "no" if not np.isfinite(t) else f"yes, at {t:.1f} s"  # noqa: E731
    events = [{"t": 0.0, "kind": "start", "text": "the first defender starts retreating"}]
    helper = already_engaging(r)
    if helper:
        events.append({"t": helper[1], "kind": "helper", "text": "a teammate is already going for the carrier"})
    if np.isfinite(r.t_double):
        events.append({"t": float(r.t_double), "kind": "double", "text": f"a teammate engages the carrier ({str(r.double_subtype).replace('_', ' ')})"})
    if r.t_hold <= 3:
        events.append({"t": float(r.t_hold), "kind": "release", "text": f"the carrier releases the ball: {r.release}"})
    if np.isfinite(r.t_line):
        events.append({"t": float(r.t_line), "kind": "line", "text": "a pass breaks a line"})
    if np.isfinite(r.t_beaten):
        events.append({"t": float(r.t_beaten), "kind": "beaten", "text": f"the first defender is beaten ({r.beaten_via})"})
    if np.isfinite(r.t_recovered):
        events.append({"t": float(r.t_recovered), "kind": "recovered", "text": "the defence recovers the ball"})
    share = 100 * (r.share_sideways + r.share_backward)
    story = {"group": r.group, "defender": int(r.defender_id), "carrier": int(r.carrier_id),
             "mate": int(r.mate_id) if np.isfinite(r.mate_id) else None,
             "doubler": int(r.double_player) if np.isfinite(r.t_double) else None,
             "helper": helper[0] if helper else None,
             "events": sorted(events, key=lambda e: e["t"]), "note": note,
             "card": {"choice": "facing the play (delays)" if r.group == "facing" else "runs back",
                      "first 0.4 s": f"{share:.0f}% sideways or backward",
                      "1 s before": f"{r.dist_m_pre:.1f} m from the carrier, carrier at {r.c_speed_to_goal_pre:.1f} m/s towards goal",
                      "metres gained by 3 s": f"{r.gain_3:+.1f} m",
                      "double-team on the carrier": yesno(r.t_double) + (" (a teammate was already going for him at the start)" if helper else ""),
                      "line broken": yesno(r.t_line), "first defender beaten": yesno(r.t_beaten),
                      "carrier still on the ball at 3 s": "yes" if r.t_hold > 3 else "no", "ball recovered": yesno(r.t_recovered)},
             "result": {"measure": result, "t": float(r[MEASURES[result][0]]) if r[MEASURES[result][0]] <= 3 else None},
             "_row": r}
    return {"id": cid, "title": title, "section": section, "kind": kind, "start": int(r.start) - PRE, "end": int(r.start) + POST,
            "t0": int(r.start), "defending_team": int(r.team_id), "story": story}


def narrate(clip: dict) -> None:
    """A short, data-driven text for a duel clip (uses the positions 1 s before the start for the ranks)."""
    S = clip["story"]
    r = S.pop("_row")
    P = {p["pid"]: p for p in clip["players"]}
    who = lambda pid: f"#{P[pid]['number']}" if pid in P and P[pid]["number"] else "a teammate"  # noqa: E731
    share = 100 * (r.share_sideways + r.share_backward)
    txt = (f"The first defender ({r.role}) <b>faces the play</b>: in the first 0.4 s he is {share:.0f}% sideways or backward."
           if r.group == "facing" else
           f"The first defender ({r.role}) <b>runs back</b>: in the first 0.4 s he runs forward, the chest where he runs, {100 - share:.0f}% of the time.")
    if S["doubler"] is not None:
        car = P.get(S["carrier"], {}).get("pos", [None])[0]
        mates = [(np.hypot(p["pos"][0][0] - car[0], p["pos"][0][1] - car[1]), pid) for pid, p in P.items()
                 if p["team"] == "def" and pid != S["defender"] and p["pos"][0] and car] if car else []
        order = [pid for _, pid in sorted(mates)]
        rank = order.index(S["doubler"]) + 1 if S["doubler"] in order else None
        where = f"; 1 s before he was the {ORD.get(rank, f'{rank}th nearest')} teammate" if rank else ""
        txt += f" At {r.t_double:.1f} s {who(S['doubler'])} engages the carrier{where}."
    elif S.get("helper") is not None:
        txt += (f" {who(S['helper']).capitalize()} was already going for the carrier when the duel started: in the study this is help "
                "already there at the start (a control), not a double-team.")
    else:
        txt += " No teammate engages the carrier within 3 s."
    txt += (f" The carrier releases the ball at {r.t_hold:.1f} s ({r.release})." if r.t_hold <= 3 else " The carrier still has the ball at 3 s.")
    S["narration"] = txt


def figure1_pair(d: pd.DataFrame) -> tuple[list[tuple[int, dict]], dict]:
    """The two duels of figure 1 (same rule as ``make_figure1.py``) as clips shown side by side."""
    import make_figure1                     # the rule that chooses the pair lives there

    f, t, dist = make_figure1.best_pair(make_figure1.candidates())
    rows = [d.set_index("key").loc[r.key].copy() for r in (f, t)]
    specs = []
    for r, side in zip(rows, ("facing", "runs-back")):
        r["key"] = r.name
        sp = duel_spec(r, f"pair-{side}", f"{'Facing the play' if side == 'facing' else 'Runs back'}: {r.defender}",
                       "pairs", r.kind, "One of the two duels of figure 1.")
        sp["story"]["result"] = None
        sp["_key"] = r["key"]
        specs.append((int(r.match_id), sp))
    v = lambda r, k: float(r[k])  # noqa: E731
    text = (f"Two duels chosen by a rule, not by eye: clear cases in open play (own half, outside the box, the first defender in "
            f"front of the carrier; in the first 0.4 s the chest never turned away from the ball and, at one instant, the chest at "
            f"the ball (facing the play) or where he runs (running back), with the head on the ball), and the pair whose tracking "
            f"is the most similar. They run at {v(f, 'speed_post'):.1f} and {v(t, 'speed_post'):.1f} m/s, {v(f, 'angle_to_goal'):.0f}° "
            f"and {v(t, 'angle_to_goal'):.0f}° from the line to their goal, {v(f, 'dist_carrier'):.1f} and {v(t, 'dist_carrier'):.1f} m "
            f"from the carrier. <b>For the tracking it is almost the same run; the body shows two different choices.</b> "
            f"Switch between <i>what the tracking sees</i> and <i>what the body shows</i>.")
    pair = {"id": "pair-1", "title": "Same run, different body", "kind": "the two duels of figure 1",
            "left": "pair-facing", "right": "pair-runs-back",
            "labels": [f"FACING THE PLAY (delays) · {f.role}", f"RUNS BACK · {t.role}"], "text": text}
    return specs, pair


EXPLORE_N = 5               # duels drawn at random for each cell of the table "Explore the duels"


def explore_pools(d: pd.DataFrame, exclude: set) -> tuple[list[tuple[int, dict]], dict]:
    """The table "Explore the duels": the 541 duels by group and by whether a teammate steps in on the carrier within
    3 s (the study's double-team), with the counts of the study and, for each cell, a few duels drawn at random.

    Duels in which a teammate was already going for the carrier at the start are left out of the "no" pools (for the
    study they are not a double-team, a viewer would read them as help), and so are the duels of the chapters."""
    specs, cells = [], []
    help_ = d.t_double <= 3
    for g in ("facing", "runs back"):
        n_group = int((d.group == g).sum())
        for helped in (True, False):
            cell = (d.group == g) & (help_ == helped)
            pool = d[cell & ~d.key.isin(exclude) & (helped | ~d.engaged_at_start.astype(bool))]
            pick = pool.sample(min(EXPLORE_N, len(pool)), random_state=SEED).sort_values("key")
            label = f"{'Facing the play' if g == 'facing' else 'Runs back'} · {'a teammate steps in' if helped else 'no one steps in'}"
            left_out = int((cell & d.engaged_at_start.astype(bool)).sum()) if not helped else 0
            note = (f"Drawn at random (seed {SEED}) among the {int(cell.sum())} duels of this kind: not chosen."
                    + (f" Left out: the {left_out} in which a teammate was already going for the carrier at the start." if left_out else ""))
            ids = []
            for k, (_, r) in enumerate(pick.iterrows(), 1):
                cid = f"explore-{'facing' if g == 'facing' else 'runsback'}-{'help' if helped else 'nohelp'}-{k}"
                specs.append((int(r.match_id), duel_spec(r, cid, f"{label} · {k} of {len(pick)}", "explore", r.kind, note)))
                ids.append(cid)
            cells.append({"group": g, "help": helped, "n": int(cell.sum()), "share": round(100 * int(cell.sum()) / n_group), "clips": ids})
    return specs, {"cells": cells, "total": int(len(d))}


def shot_moments() -> list[tuple[int, dict]]:
    """For each match, the 5 s before the shot with the most defending-player frames with a known chest:
    the tool on every player, not only on the duels of the study."""
    out = []
    for k, m in enumerate(paths.POSE_MATCHES, 1):
        ev = match.events(m)
        shots = ev[(ev.event_type == "player_possession") & (ev.end_type == "shot")]
        st = states.body_states(m)[["player_id", "frame", "team_id", "facing"]]
        st = st[st.facing.astype(str) != "unknown"]
        best = None
        for s in shots.itertuples():
            f = int(s.pose_end)
            w = st[(st.frame >= f - 125) & (st.frame <= f) & (st.team_id != s.team_id)]
            if best is None or len(w) > best[0]:
                best = (len(w), f, int(next(t for t in match.teams(m) if int(t) != int(s.team_id))))
        _, f, defending = best
        story = {"events": [{"t": 0.0, "kind": "shot", "text": "shot"}],
                 "narration": ("Five seconds before a shot, every player with his body states, frame by frame. The discs show where each "
                               "chest points (green: towards the ball, yellow: side-on, red: back to the ball). Click anyone to follow his body."),
                 "note": "Chosen as the shot of this match with the most defending players with a known pose in the 5 s before it."}
        out.append((m, {"id": f"tool-{k}", "title": f"Before a shot · {match.title(m)}", "section": "tool", "kind": "every player, every frame",
                        "start": f - 125, "end": f + 12, "t0": f, "defending_team": defending, "story": story}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-duels", action="store_true", help="export every duel of the study as an example")
    ap.add_argument("--clip", action="append", default=[], help="MATCH:START:END in pose frames (defending team: the one out of possession at START)")
    ap.add_argument("--out", default=str(OUT), help="output folder (default: viewer/; the published copy for GitHub Pages: docs/viewer)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    d = duels()
    specs = {m: [] for m in paths.POSE_MATCHES}
    print(f"{len(d)} duels ({(d.group == 'facing').sum()} facing, {(d.group == 'runs back').sum()} runs back)")
    results = study_results(d)
    pair_specs, pair = figure1_pair(d)
    for mm, sp in pair_specs:
        specs[mm].append(sp)
    shown = {sp["_key"] for _, sp in pair_specs}          # duels already in the pair and in the chapters stay out of the table
    for k, (title, kind, rule, result, r) in enumerate(pick_chapters(d), 1):
        shown.add(r.key)
        specs[int(r.match_id)].append(duel_spec(r, f"chapter-{k}", title, "chapters", kind,
                                                f"Chosen to illustrate: {rule}, {OPEN_PLAY}; among those, the duel with the longest known pose of the players involved. The evidence is in notebooks 05–06.",
                                                result))
    explore = None
    if args.all_duels:
        for k, (_, r) in enumerate(d.sort_values(["kind", "key"]).iterrows(), 1):
            specs[int(r.match_id)].append(duel_spec(r, f"example-{k:03d}", f"Duel {k}", "examples", r.kind, "One of all the duels of the study."))
    else:
        ex_specs, explore = explore_pools(d, shown)
        for mm, sp in ex_specs:
            specs[mm].append(sp)
    for mm, sp in shot_moments():
        specs[mm].append(sp)
    for k, c in enumerate(args.clip, 2):
        mm, a, b = (int(x) for x in c.split(":")[:3])
        st = states.body_states(mm)
        dt = st[(st.frame == a) & (st.phase.astype(str) == "out of possession")].team_id
        specs[mm].append({"id": f"moment-{k}", "title": f"Moment {k}", "section": "moments", "kind": f"frames {a}–{b}",
                          "start": a, "end": b, "t0": a, "defending_team": int(dt.iloc[0]) if len(dt) else int(next(iter(match.teams(mm)))), "story": None})
    clips = []
    for mm, sps in specs.items():
        built = viewer.build_clips(mm, sps)
        for c in built:
            if c["story"] and "_row" in c["story"]:
                narrate(c)
        clips += built
        print(f"match {mm}: {len(built)} clips")
    rank = {"pairs": 0, "chapters": 1, "explore": 2, "examples": 3, "tool": 4, "moments": 5}
    clips.sort(key=lambda c: (rank[c["section"]], c["id"]))
    summary = RES / "summary.png"          # the figure of notebook 08
    out = viewer.write(clips, out_dir, results=results, assets={"summary.png": summary} if summary.exists() else None,
                       pairs=[pair], explore=explore)
    size = sum(f.stat().st_size for f in (out_dir / "clips").glob("*.js")) / 1e6
    print(f"{out} · {len(clips)} clips, {size:.1f} MB in {out_dir / 'clips'}")


if __name__ == "__main__":
    main()
