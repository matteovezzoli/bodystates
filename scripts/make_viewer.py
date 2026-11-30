"""Build the 3D viewer (``viewer/index.html``): the tool on every player, with the study's duels as chapters.

Three sections:

* **Chapters**: one duel for each situation of the study, chosen by a rule written
  here (the duel of that situation in which the first defender, and the teammate who
  double-teams when there is one, have a known pose for the largest share of the
  clip). They carry the study's annotations. They illustrate; the evidence is in
  notebooks 05–06.
* **Random examples**: three duels for each kind (facing / turned × with / without a
  double-team), drawn at random (seed 2027), so that typical cases are shown too.
* **Moments**: a whole defensive action (the 5 s before a shot), to see the tool on
  every player.

Scalable: ``--all-duels`` exports every duel of the study as an example, and
``--clip MATCH:START:END`` adds any window of pose frames of a pose match.

Usage: PYTHONPATH=. .venv/bin/python scripts/make_viewer.py [--all-duels] [--clip 1925299:30000:30200 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import duel, match, paths, retreat, states, viewer  # noqa: E402

OUT = ROOT / "viewer"
RES = ROOT / "results"
PRE, POST = 25, 75          # duels: 1 s before to 3 s after the start
SEED = 2027
ORD = {1: "nearest", 2: "2nd nearest", 3: "3rd nearest"}

# the study's results shown under the 3D view: measure → (column of the time of the event, title,
# saved estimates (notebook, section, measure), grid row or None, verdict override or None)
MEASURES = {
    "double": ("t_double", "Double-team on the carrier", ("05", "7", "double"), ("05", "12", "double"), None),
    "by_other": ("t_by_other", "Double-team by a teammate other than the nearest one", ("06", "8", "by_other"), None, "holds, at the limit"),
    "line": ("t_line", "A pass breaks a line", ("05", "7", "line"), ("05", "14", "line"), None),
    "beaten": ("t_beaten", "First defender beaten", ("05", "7", "beaten"), None, None),
}
STEP = 0.04                 # the raw curves, one point per pose frame


def study_results(d: pd.DataFrame) -> dict:
    """For each measure: raw curves by group (share of duels in which the event has happened by t) and the
    saved estimates of notebooks 05–06 (facing − turned in the same situation), with a short text."""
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
        curves = {g: [round(100 * float((d.loc[d.group == g, col] <= t).mean()), 2) for t in grid_t] for g in ("facing", "turned")}
        out[key] = {"title": title, "verdict": verdict, "text": text, "t": grid_t.tolist(), **curves,
                    "n": {g: int((d.group == g).sum()) for g in ("facing", "turned")},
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
    ("Turning and running: no help", "turned · no double-team",
     "turned, no double-team on the carrier within 3 s",
     lambda d: (d.group == "turned") & ~(d.t_double <= 3), "defender", "double"),
    ("Delaying, and the carrier passes through the lines", "facing · line-breaking pass",
     "facing the play, and the carrier's own pass breaks a line within 3 s",
     lambda d: (d.group == "facing") & (d.release == "line-breaking pass"), "defender", "line"),
    ("Turning, and the carrier goes past", "turned · beaten",
     "turned, and the carrier himself gets at least 1 m past the first defender within 3 s",
     lambda d: (d.group == "turned") & (d.beaten_via == "carrier"), "defender", "beaten"),
]


def pick_chapters(d: pd.DataFrame) -> list[tuple]:
    out = []
    for title, kind, rule, sel, by, result in CHAPTERS:
        c = d[sel(d)].copy()
        if c.empty:
            continue
        c["score"] = c.cov_defender if by == "defender" else c.cov_defender + c.cov_doubler.fillna(0)
        out.append((title, kind, rule, result, c.sort_values(["score", "key"], ascending=[False, True]).iloc[0]))
    return out


def duel_spec(r: pd.Series, cid: str, title: str, section: str, kind: str, note: str, result: str = "double") -> dict:
    yesno = lambda t: "no" if not np.isfinite(t) else f"yes, at {t:.1f} s"  # noqa: E731
    events = [{"t": 0.0, "kind": "start", "text": "the first defender starts retreating"}]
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
             "events": sorted(events, key=lambda e: e["t"]), "note": note,
             "card": {"choice": "facing the play (delays)" if r.group == "facing" else "turned and running",
                      "first 0.4 s": f"{share:.0f}% sideways or backward",
                      "1 s before": f"{r.dist_m_pre:.1f} m from the carrier, carrier at {r.c_speed_to_goal_pre:.1f} m/s towards goal",
                      "metres gained by 3 s": f"{r.gain_3:+.1f} m", "double-team on the carrier": yesno(r.t_double),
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
           f"The first defender ({r.role}) <b>turns and runs</b>: in the first 0.4 s he is {100 - share:.0f}% running turned.")
    if S["doubler"] is not None:
        car = P.get(S["carrier"], {}).get("pos", [None])[0]
        mates = [(np.hypot(p["pos"][0][0] - car[0], p["pos"][0][1] - car[1]), pid) for pid, p in P.items()
                 if p["team"] == "def" and pid != S["defender"] and p["pos"][0] and car] if car else []
        order = [pid for _, pid in sorted(mates)]
        rank = order.index(S["doubler"]) + 1 if S["doubler"] in order else None
        where = f"; 1 s before he was the {ORD.get(rank, f'{rank}th nearest')} teammate" if rank else ""
        txt += f" At {r.t_double:.1f} s {who(S['doubler'])} engages the carrier{where}."
    else:
        txt += " No teammate engages the carrier within 3 s."
    txt += (f" The carrier releases the ball at {r.t_hold:.1f} s ({r.release})." if r.t_hold <= 3 else " The carrier still has the ball at 3 s.")
    S["narration"] = txt


def shot_moment() -> tuple[int, dict]:
    """The 5 s before a shot with the most defending-player frames with a known chest."""
    best = None
    for m in paths.POSE_MATCHES:
        ev = match.events(m)
        shots = ev[(ev.event_type == "player_possession") & (ev.end_type == "shot")]
        st = states.body_states(m)[["player_id", "frame", "team_id", "facing"]]
        st = st[st.facing.astype(str) != "unknown"]
        for s in shots.itertuples():
            f = int(s.pose_end)
            w = st[(st.frame >= f - 125) & (st.frame <= f) & (st.team_id != s.team_id)]
            if best is None or len(w) > best[0]:
                best = (len(w), m, f, int(next(t for t in match.teams(m) if int(t) != int(s.team_id))))
    _, m, f, defending = best
    story = {"events": [{"t": 0.0, "kind": "shot", "text": "shot"}],
             "narration": "The five seconds before a shot. The discs show where every player's chest points; click any player to follow his body states.",
             "note": "Chosen as the shot with the most defending players with a known pose in the 5 s before it."}
    return m, {"id": "moment-1", "title": "Before a shot: the whole defence", "section": "moments", "kind": "the tool on every player",
               "start": f - 125, "end": f + 12, "t0": f, "defending_team": defending, "story": story}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-duels", action="store_true", help="export every duel of the study as an example")
    ap.add_argument("--clip", action="append", default=[], help="MATCH:START:END in pose frames (defending team: the one out of possession at START)")
    args = ap.parse_args()
    d = duels()
    specs = {m: [] for m in paths.POSE_MATCHES}
    print(f"{len(d)} duels ({(d.group == 'facing').sum()} facing, {(d.group == 'turned').sum()} turned)")
    results = study_results(d)
    for k, (title, kind, rule, result, r) in enumerate(pick_chapters(d), 1):
        specs[int(r.match_id)].append(duel_spec(r, f"chapter-{k}", title, "chapters", kind,
                                                f"Chosen to illustrate: {rule}; among those, the duel with the longest known pose of the players involved. The evidence is in notebooks 05–06.",
                                                result))
    ex = d if args.all_duels else pd.concat([g.sample(3, random_state=SEED) for _, g in d.groupby("kind")])
    for k, (_, r) in enumerate(ex.sort_values(["kind", "key"]).iterrows(), 1):
        specs[int(r.match_id)].append(duel_spec(r, f"example-{k:03d}", f"Example {k}", "examples", r.kind,
                                                "Drawn at random among the duels of this kind (not chosen)." if not args.all_duels else "One of all the duels of the study."))
    m, sp = shot_moment()
    specs[m].append(sp)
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
    rank = {"chapters": 0, "examples": 1, "moments": 2}
    clips.sort(key=lambda c: (rank[c["section"]], c["id"]))
    summary = RES / "summary.png"          # the figure of notebook 08
    out = viewer.write(clips, OUT, results=results, assets={"summary.png": summary} if summary.exists() else None)
    size = sum(f.stat().st_size for f in (OUT / "clips").glob("*.js")) / 1e6
    print(f"{out} · {len(clips)} clips, {size:.1f} MB in viewer/clips/")


if __name__ == "__main__":
    main()
