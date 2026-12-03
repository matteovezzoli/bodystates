from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 02 · Body states: construction and validation

Part 1 of the project: a tool that turns SkillCorner body pose into **body states** an analyst can read, for every player and frame (`bodystates/states.py`). This notebook shows what it produces and checks that it makes sense. **No tactical outcome is looked at.**

| State | Values | Rule |
|---|---|---|
| `move`: how the player moves | `still`, `forward`, `sideways`, `backward` | still below 1 m/s; otherwise chest–run angle: below 60°, 60–120°, beyond 120° |
| `facing`: the chest relative to the ball | `ball`, `side`, `back` | chest–ball angle: below 60°, 60–120°, beyond 120° |
| `gaze`: where he looks | `ball`, `away` | head within / beyond 60° of the ball |

- Chest = axis of the shoulders; head = from the ears to the nose; both smoothed over 0.2 s. The hips are used as a check.
- Run = displacement over the last 0.4 s.
- `move` and `facing` are **stabilised**: a state lasting less than 0.2 s is merged into the previous one.
- Gaze is summarised in three numbers (section 4c): time on the ball, gaze switches and Jordet scans.
- Every state is `unknown` when the pose is missing or unreliable (player off camera)."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from bodystates import match, paths, states, viz

viz.style()
pd.set_option("display.precision", 2)
S = pd.concat([states.body_states(m) for m in paths.POSE_MATCHES], ignore_index=True)
outfield = S[~S.is_gk]
defenders = outfield[outfield.phase == "out of possession"]
print(f"Rows (player × frame on the pitch): {len(S):,}")
S[["match_id", "frame", "name", "speed", "chest_vs_run", "head_vs_ball", "phase", "move", "facing", "gaze"]].dropna().sample(5, random_state=1)"""))

cells.append(md("## 1. Where the tool works\nA state is known only where there is a reliable pose, i.e. for players on camera. Share of rows with a known state, by phase and by distance from the ball (outfield players)."))
cells.append(code("""known = outfield.assign(
    move_known=outfield.move != states.UNKNOWN, facing_known=outfield.facing != states.UNKNOWN,
    gaze_known=outfield.gaze != states.UNKNOWN,
    distance=pd.cut(outfield.ball_m, [0, 5, 10, 20, 30, 120], labels=["< 5 m", "5–10", "10–20", "20–30", "> 30"]))
cols = ["move_known", "facing_known", "gaze_known"]
pd.concat({"by phase": known.groupby("phase", observed=True)[cols].mean(),
           "by distance from the ball": known.groupby("distance", observed=True)[cols].mean()})"""))
cells.append(md("""**Reading.** `move` is known more often than the others because `still` depends on speed only. Chest (`facing`) and head (`gaze`) are known in about 7 cases out of 10 within 10 m of the ball and in fewer than 3 out of 10 beyond 30 m. When SkillCorner does not assign possession (ball out of play, non-game shots) the pose exists in only 1 case out of 4. The tool describes **the action around the ball** well, which is where the defensive phase we care about is played, and far-away players much less."""))

cells.append(md("## 2. How often: defenders out of possession near the ball\nOutfield defenders while their team does not have the ball, within 15 m of the ball, known states only."))
cells.append(code("""near = defenders[defenders.ball_m < 15]
def shares(col, cats):
    v = near[col][near[col] != states.UNKNOWN]
    return v.value_counts(normalize=True).reindex(cats).rename(col)
pd.concat([shares("move", ["still", "forward", "sideways", "backward"]).to_frame().T,
           shares("facing", ["ball", "side", "back"]).to_frame().T,
           shares("gaze", ["ball", "away"]).to_frame().T])"""))
cells.append(md("""**Reading.** Near the ball defenders are still in 12% of frames; otherwise they run with the chest in the direction of the run (74%), but about one frame in six is sideways (10%) or backward (5%). The chest is towards the ball in 84% of cases and the back is turned to it in only 2%; the head is on the ball in 93% of frames."""))

cells.append(md("## 3. Consistency checks\n### 3a. Speed by way of moving\nPlayers moving backwards or sideways should be slower than those running forward."))
cells.append(code("""mv = defenders[defenders.move.isin(["forward", "sideways", "backward"])]
fig, ax = plt.subplots(figsize=(7, 3.2))
for st, color in (("forward", viz.GRAY), ("sideways", viz.RED), ("backward", viz.INK)):
    ax.hist(mv.loc[mv.move == st, "speed"].clip(upper=9), bins=np.arange(1, 9.01, 0.25), density=True,
            histtype="step", lw=2, color=color, label=st)
ax.set(title="Defenders' speed by way of moving", xlabel="m/s", yticks=[])
ax.legend()
plt.show()
mv.groupby("move", observed=True).speed.describe()[["count", "25%", "50%", "75%"]]"""))
cells.append(md("""**Reading.** Consistent with physics: one runs faster forward than sideways, and faster sideways than backwards. High backward speeds are rare."""))

cells.append(md("### 3b. Shoulders against hips\nThe way of moving recomputed with the orientation of the hips instead of the shoulders: how often do they agree?"))
cells.append(code("""both = defenders[(defenders.speed >= states.STILL_SPEED)].dropna(subset=["chest_vs_run", "hips_vs_run"])
chest = states._bands(both.chest_vs_run.to_numpy(), ("forward", "sideways", "backward"), states.SIDE_DEG, states.BACK_DEG)
hips = states._bands(both.hips_vs_run.to_numpy(), ("forward", "sideways", "backward"), states.SIDE_DEG, states.BACK_DEG)
print(f"Frames with reliable shoulders and hips (moving): {len(both):,}; same state in {np.mean(chest == hips):.0%}")
pd.crosstab(pd.Series(chest, name="shoulders"), pd.Series(hips, name="hips"), normalize="index")"""))
cells.append(md("""**Reading.** Shoulders and hips give the same state in the large majority of cases; where they differ it is mostly between neighbouring states (forward ↔ sideways), i.e. near the 60° threshold, not between forward and backward. It is a good sign: the state does not depend on which part of the body is used."""))

cells.append(md("### 3c. Head relative to the chest\nThe neck rotates by about 70–80° on each side: much larger head–chest rotations would be artefacts."))
cells.append(code("""hc = defenders.head_vs_chest.abs().dropna()
fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(hc, bins=np.arange(0, 181, 5), color=viz.HEAD)
ax.set(title="Rotation of the head relative to the chest (defenders)", xlabel="degrees")
plt.show()
print("Percentiles 50/90/99:", np.percentile(hc, [50, 90, 99]).round(0), "| beyond 90°:", f"{(hc > 90).mean():.1%}")"""))
cells.append(md("""**Reading.** The median rotation is 18°, 99% stay below 51° and practically no value exceeds 90°: everything is within the limits of the neck, so no sign of grossly "inverted" heads."""))

cells.append(md("### 3d. Is stabilisation needed?\nState changes per minute and player, with the thresholds applied frame by frame (raw) and after stabilisation."))
cells.append(code("""def changes_per_minute(labels, frame, pid):
    s = pd.DataFrame({"v": labels, "f": frame, "p": pid}).sort_values(["p", "f"])
    known = s.v != states.UNKNOWN
    same_block = (s.p == s.p.shift()) & (s.f == s.f.shift() + 1) & known & known.shift(fill_value=False)
    n_changes = ((s.v != s.v.shift()) & same_block).sum()
    return n_changes / (known.sum() / 25 / 60)

d = defenders
raw = np.where(d.speed < states.STILL_SPEED, "still",
               states._bands(d.chest_vs_run.to_numpy(), ("forward", "sideways", "backward"), states.SIDE_DEG, states.BACK_DEG))
raw = np.where(d.speed.isna() | ((d.speed >= states.STILL_SPEED) & d.chest_vs_run.isna()), states.UNKNOWN, raw)
print(f"Changes of `move` per minute — raw: {changes_per_minute(raw, d.frame.to_numpy(), d.player_id.to_numpy()):.0f}, "
      f"stabilised: {changes_per_minute(d.move.astype(str).to_numpy(), d.frame.to_numpy(), d.player_id.to_numpy()):.0f}")
ep = states.episodes(d, "move")
ep[ep.state.isin(["forward", "sideways", "backward"])].groupby("state", observed=True).seconds.describe()[["count", "25%", "50%", "75%"]]"""))
cells.append(md("""**Reading.** Stabilisation reduces the changes only from 25 to 21 per minute: flicker was already limited by smoothing the angles over 0.2 s, and stabilisation removes the rest. Episodes last a median of about 2 s when running forward, 0.4 s sideways and 0.6 s backward: sideways movements are short, as expected from adjustment steps."""))

cells.append(md("## 4. Scans: the first rule and its problems\nFirst rule (`states.scans_simple`): stretches of at least 0.12 s with the head more than 60° away from the ball. Outfield defenders out of possession, ball within 30 m."))
cells.append(code("""look = states.scans_simple(defenders[defenders.ball_m < 30])
gaze_known_s = (defenders[(defenders.ball_m < 30)].gaze != states.UNKNOWN).sum() / 25
print(f"Scans: {len(look):,} in {gaze_known_s:,.0f} s of observed head → one every {gaze_known_s / len(look):.1f} s")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
axs[0].hist(look.seconds.clip(upper=2), bins=np.arange(0.1, 2.01, 0.04), color=viz.HEAD)
axs[0].set(title="Duration of the scans", xlabel="seconds (capped at 2)")
axs[1].hist(look.head_vs_ball, bins=np.arange(60, 181, 5), color=viz.HEAD)
axs[1].set(title="Largest head–ball angle", xlabel="degrees")
plt.show()
look.groupby("group", observed=True).agg(scans=("key", "size"), median_duration=("seconds", "median"))"""))
cells.append(md("""**Reading.** Scans last a median of about 0.3 s, mostly between 0.15 and 0.5 s, and the head turns away from the ball mostly by 65–100°: the expected shape of a quick look around. **Note the second peak near 180°**: a separate check shows that those cases (about 10%) last longer (~0.7 s), also have the chest turned away from the ball and the ball a few metres away. They are not scans: they are almost always moments when the ball has just passed the defender and he turns to chase it. This rule therefore had to be tightened (section 4b)."""))

cells.append(md("""### 4b. The final definition: looks around and ball checks
After validation v1 (section 7) the definitions were tightened:
- **look around** (Jordet: the face actively and temporarily directed away from the ball): on the ball (within 45°) before and after, in between 0.12–1.5 s beyond 60° with a peak of at least 75°, ball at least 5 m away (`states.scans`);
- **ball check**, the mirror event: away from the ball (beyond 60°) before and after, in between 0.12–1.5 s within 45° (`states.ball_checks`). After validation v2 (section 7c) the rule was tightened: the "away" before and after must last at least 0.2 s (the shortest state the tool keeps: not a flick) and the ball must be at least 5 m away, as for scans. The first version is still available as `ball_checks(strict=False)`.

The gap between 45° and 60° means that heads held steadily around the threshold do not count. Events are searched on whole matches and filtered afterwards (defenders out of possession, ball within 30 m)."""))
cells.append(code("""ALL = S
def def_events(e):
    return e[(e.phase == "out of possession") & (e.role != "GK") & (e.ball_m < 30)]
new_looks, checks = def_events(states.scans(ALL)), def_events(states.ball_checks(ALL))
checks_old = def_events(states.ball_checks(ALL, strict=False))
pd.DataFrame({"events": [len(look), len(new_looks), len(checks_old), len(checks)],
              "median duration (s)": [look.seconds.median(), new_looks.seconds.median(),
                                      checks_old.seconds.median(), checks.seconds.median()]},
             index=["scans, first rule", "looks around (Jordet)", "ball checks, first rule", "ball checks (revised)"])"""))
cells.append(md("""**Reading.** The final definition keeps fewer than half of the scans of the first rule: heads held side-on and defenders passed by the ball were removed. Ball checks are less frequent than scans and a little longer; the revised rule keeps about half of those of the first one."""))

cells.append(md("""### 4c. Gaze in three numbers
Validations v2 and v3 (sections 7c–7d) showed that a look around and a ball check are **the same head movement seen from two different bases**: in ball–away–ball–away–ball, only the window you look at decides. The tool therefore describes gaze with three numbers (`states.gaze_profile`):
- **time on the ball** (`on_ball_share`): share of time with the head on the ball; it tells where attention rests by default;
- **gaze switches** per second (`switches_per_s`): switches ball → away and away → ball (`states.gaze_switches`), with the 45°/60° hysteresis and without flicks shorter than 0.12 s;
- **scans** per second (`scans_per_s`): Jordet's looks around (section 4b), i.e. the away-and-back switches when the base is the ball. They are a subset of the switches: an analysis uses one measure or the other, not both as if they were independent.

The ball check stays in the code (`states.ball_checks`) only as an experimental event. Here: outfield defenders out of possession, ball within 30 m, players with at least 60 s of observed head."""))
cells.append(code("""mask = (S.phase == "out of possession") & ~S.is_gk & (S.ball_m < 30)
prof = states.gaze_profile(S, mask, by=("match_id", "player_id", "name", "group"))
prof = prof[prof.seconds >= 60]
print(f"{len(prof)} players")
display(prof[["seconds", "on_ball_share", "switches_per_s", "scans_per_s"]].describe().loc[["mean", "min", "25%", "50%", "75%", "max"]].round(3))
print(f"correlations between players: switches–scans {prof.switches_per_s.corr(prof.scans_per_s):.2f}, "
      f"time on the ball–switches {prof.on_ball_share.corr(prof.switches_per_s):.2f}")
states.gaze_profile(S, mask, by=("group",)).set_index("group")[["seconds", "on_ball_share", "switches_per_s", "scans_per_s"]].round(3)"""))
cells.append(code("""fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for g, d in prof.groupby("group", observed=True):
    axs[0].scatter(d.on_ball_share, d.switches_per_s, s=d.seconds / 20, alpha=0.7, label=g)
    axs[1].scatter(d.switches_per_s, d.scans_per_s, s=d.seconds / 20, alpha=0.7)
axs[0].set(xlabel="time on the ball", ylabel="gaze switches per second", title="each dot is a player (size = minutes)")
axs[1].set(xlabel="gaze switches per second", ylabel="scans (Jordet) per second", title="scans are a subset of the switches")
axs[1].plot([0, 0.6], [0, 0.3], color="#999", lw=0.8, ls=":")
axs[1].text(0.45, 0.235, "maximum: 1 scan every 2 switches", fontsize=8, color="#777", rotation=24)
axs[0].legend(fontsize=8, frameon=False)
plt.show()"""))
cells.append(code("""# examples: 4 windows of 10 s drawn at random, head observed throughout
track = states.gaze_track(S)
T = S.assign(track=track)[mask & (track != states.UNKNOWN)].sort_values(["match_id", "player_id", "frame"])
f, pid, mid = T.frame.to_numpy(), T.player_id.to_numpy(), T.match_id.to_numpy()
blk = np.cumsum(np.r_[True, (pid[1:] != pid[:-1]) | (mid[1:] != mid[:-1]) | (f[1:] != f[:-1] + 1)])
lens = pd.Series(blk).value_counts()
long_blocks = lens[lens >= 250].index.to_numpy()
rng = np.random.default_rng(7)
sw_all, sc_all = states.gaze_switches(S), states.scans(S)
fig, axs = plt.subplots(4, 1, figsize=(12, 8.5), layout="constrained", sharex=True)
for ax, b in zip(axs, rng.choice(long_blocks, 4, replace=False)):
    seg = T[blk == b]
    i0 = rng.integers(0, len(seg) - 250 + 1)
    seg = seg.iloc[i0:i0 + 250]
    x = (seg.frame - seg.frame.iloc[0]) / 25
    on = (seg.track == "ball").to_numpy()
    ax.fill_between(x, 0, 180, where=on, color="#e3f1e8", step="mid", lw=0)
    ax.plot(x, seg.head_vs_ball.abs(), color="#7b4fc9", lw=1.4)
    for y in (45, 60): ax.axhline(y, color="#bbb", lw=0.7, ls=":")
    m_, p_, f0, f1 = seg.match_id.iloc[0], seg.player_id.iloc[0], seg.frame.iloc[0], seg.frame.iloc[-1]
    sw = sw_all[(sw_all.match_id == m_) & (sw_all.player_id == p_) & sw_all.frame.between(f0, f1)]
    sc = sc_all[(sc_all.match_id == m_) & (sc_all.player_id == p_) & sc_all.start.between(f0, f1)]
    for fr in sw.frame: ax.axvline((fr - f0) / 25, color="#555", lw=0.8)
    for r in sc.itertuples(): ax.axvspan((r.start - f0) / 25, (r.end - f0) / 25, color="#c8323c", alpha=0.25, lw=0)
    ax.set(ylim=(0, 180), yticks=[0, 45, 90, 135, 180], ylabel="head–ball (°)")
    ax.set_title(f"{seg.name.iloc[0]} ({seg.role.iloc[0]}) · time on the ball {on.mean():.0%} · "
                 f"{len(sw)} switches · {len(sc)} scans", fontsize=9, loc="left")
axs[-1].set_xlabel("seconds")
plt.show()"""))
cells.append(md("""**How to read the example.** Purple line: angle between head and ball. Green background: head on the ball (with hysteresis). Grey vertical lines: gaze switches. Orange bands: Jordet scans.

**Reading.** Near the ball defenders watch it about 92% of the time (between about 83% and 96% depending on the player). They switch gaze on average every 3–4 seconds and make a Jordet scan every 15–20 seconds, with large differences between players (from about 0.1 to 0.6 switches per second). The three measures behave as expected: scans are a subset of the switches (high correlation between the two) and players who switch more often spend less time on the ball. Jordet's studies report higher scanning frequencies, but they concern players about to receive and count every turn of the face: with defenders out of possession and a stricter definition (peak of at least 75°) a direct comparison should be made with caution."""))

cells.append(md("## 5. Sensitivity to the thresholds\nShare of the ways of moving (moving defenders, raw states) with different thresholds. Later conclusions must hold under these variations."))
cells.append(code("""m = defenders[defenders.speed.notna() & defenders.chest_vs_run.notna()]
rows = {}
for side, back in ((45, 135), (60, 120), (75, 105)):
    for still in (0.7, 1.0, 1.5):
        lab = np.where(m.speed < still, "still", states._bands(m.chest_vs_run.to_numpy(), ("forward", "sideways", "backward"), side, back))
        rows[(f"{side}°/{back}°", f"{still} m/s")] = pd.Series(lab).value_counts(normalize=True)
pd.DataFrame(rows).T[["still", "forward", "sideways", "backward"]]"""))
cells.append(md("""**Reading.** `forward` is always by far the most frequent state and `still` depends only on the speed threshold. `sideways` and `backward` instead trade weight: with 45°/135° `sideways` is about four times `backward`, with 75°/105° it drops below it. So the shares of these two states must always be reported together with the threshold, and later comparisons must hold with all three choices. The chosen thresholds (60°/120°, 1 m/s) are in the middle."""))

cells.append(md("## 6. Examples\nDefenders out of possession within 15 m of the ball, episodes of at least 0.4 s drawn at random. Orange: chest; black: run; the opposing attack goes to the right."))
cells.append(code("""def opponent(match_id, team_id):
    return next(t for t in match.teams(match_id) if t != team_id)

ep_near = states.episodes(defenders[defenders.ball_m < 15], "move", 10)

def move_grid(seed):
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(3, 3, figsize=(12, 9.5), layout="constrained")
    for row, st in zip(axs, ("forward", "sideways", "backward")):
        sel = ep_near[ep_near.state == st]
        for ax, i in zip(row, rng.choice(sel.index, 3, replace=False)):
            e = sel.loc[i]
            viz.body_panel(ax, int(e.match_id), int(e.player_id), int(e.start), int(e.end),
                           attacking_team=opponent(int(e.match_id), int(e.team_id)), period=int(e.period),
                           title=f"{st} · {e['name']} ({e.role}) · {e.seconds:.1f} s · {e.speed:.1f} m/s")
    viz.body_legend(fig)
    plt.show()

move_grid(0)"""))
cells.append(md("Scans (first rule): purple = where the head points (every 0.12 s), with half a second before and after the scan."))
cells.append(code("""rng = np.random.default_rng(3)
fig, axs = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
for ax, i in zip(axs.flat, rng.choice(look.index, 6, replace=False)):
    e = look.loc[i]
    viz.body_panel(ax, int(e.match_id), int(e.player_id), int(e.start) - 12, int(e.end) + 12,
                   attacking_team=opponent(int(e.match_id), int(e.team_id)), period=int(e.period), every=3,
                   show_head=True, title=f"{e['name']} · scan of {e.seconds:.2f} s, up to {e.head_vs_ball:.0f}°")
viz.body_legend(fig, show_head=True)
plt.show()"""))

cells.append(md("""## 7. Blind validation, version 1 (20 November)
`validation/v1/` contains 100 samples drawn at random (`scripts/make_validation_set.py` in its first version): 60 of movement (20 each for `forward`, `sideways`, `backward`) and 40 of gaze (20 scans and 20 cases with the head on the ball), in random order. The images **do not show** the state decided by the tool; the key is in a separate file (`validation/v1/key.csv`). The labelling pages were in Italian: the labels are translated when loaded below.

**Who labelled and how.** On 20 November a **first reading** of all images was made without opening the key, with the rules: movement `forward` (chest and run in the same direction), `sideways` (side-on), `backward` (opposite); gaze `yes` if between "start" and "end" the head is turned away from the ball; `?` if unclear. We then checked the disagreements, the uncertain cases and 10 clear cases drawn at random (`validation/v1/to_check.csv`).

**Declared limits.**
- The first reading is not independent of whoever wrote the rules of the tool (hence the second check).
- Without video (not allowed by the rules of the competition) we validate that the **rules** classify sensibly what the pose shows, not that the pose itself is right.
- The samples were drawn by class with the 60°/120° thresholds: the comparison between thresholds (7b) is therefore slightly in favour of 60°/120°."""))
cells.append(code("""# the labelling pages were in Italian: labels and kinds are translated here
LAB = {"corre": "forward", "lato": "sideways", "indietro": "backward", "palla": "ball", "occhiata": "scan",
       "controllo": "ball check", "altrove": "away", "si": "yes", "no": "no", "?": "?", "": ""}
KIND = {"movimento": "movement", "sguardo": "gaze"}
sheet = pd.read_csv(ROOT / "validation" / "v1" / "samples.csv", dtype=str).fillna("")
key = pd.read_csv(ROOT / "validation" / "v1" / "key.csv", dtype={"id": str})
j = sheet.merge(key, on="id", suffixes=("", "_key"))
j["kind"] = j.tipo.map(KIND)
j["expected"] = np.where(j.kind == "gaze", np.where(j.state == "altrove", "yes", "no"), j.state.map(LAB))
j["label"] = j.etichetta.str.strip().str.lower().map(LAB)
clear = j[j.label != "?"]
print(f"Labelled: {len(j)} · uncertain: {(j.label == '?').sum()} · agreement on clear cases: "
      f"{(clear.label == clear.expected).mean():.0%} ({(clear.label == clear.expected).sum()}/{len(clear)})")
for t, g in clear.groupby("kind"):
    print(f"\\n{t}: agreement {(g.label == g.expected).mean():.0%}")
    print(pd.crosstab(g.expected.rename("tool"), g.label.rename("by eye")))
print("\\nUncertain, by state of the tool:", j[j.label == "?"].groupby(["kind", "state"]).size().rename(index=LAB).to_dict())
print("\\nDisagreements:")
clear[clear.label != clear.expected][["id", "kind", "expected", "label", "head_vs_ball", "chest_vs_run"]]"""))
cells.append(md("""**Reading.** On **movement** the agreement is complete on the clear cases (58 out of 58): when chest and run point the same way, side-on or opposite, the tool says so correctly. On **gaze** the agreement is 30 out of 31, but **9 cases out of 40 are uncertain**: in almost all of them the head stays at about 50–65° from the ball the whole time, without a look that starts and comes back. They are cases around the 60° threshold: the tool calls 6 of them "scan". The only disagreement (c095) has a peak of 58°, right at the threshold.

**What follows for scans**: besides removing the cases with the ball very close (section 4), a scan should require a **clear peak** (for example at least 75°) or the head **coming back** to the ball, so that heads held side-on do not count as scans. This led to the definition of section 4b."""))
cells.append(md("""### 7b. Which body thresholds agree most with the labels by eye
As foreseen by the 3b plan (`docs/PLAN_3B.md`): the way of moving of every movement sample is recomputed with the three threshold combinations of the grid, using the median chest–run angle of the episode, and the agreement with the labels by eye is counted."""))
cells.append(code("""m = clear[clear.kind == "movement"].copy()
a = m.chest_vs_run.astype(float).abs()
rows = []
for side, back in ((45, 135), (60, 120), (75, 105)):
    pred = np.where(a < side, "forward", np.where(a <= back, "sideways", "backward"))
    rows.append({"thresholds": f"{side}°/{back}°", "agreement": f"{(pred == m.label).mean():.0%}",
                 "agreeing cases": f"{(pred == m.label).sum()}/{len(m)}"})
pd.DataFrame(rows).set_index("thresholds")"""))
cells.append(md("""**Reading.** 60°/120° agrees in all 58 cases, 45°/135° and 75°/105° in a few fewer. As set in the plan, **60°/120° is the main threshold** for the tactical study; the other two stay in the grid of the specification curve. With the caveat already stated: the samples were drawn with 60°/120°, so the comparison is not fully neutral."""))

cells.append(md("""### 7c. Validation version 2 (23 November): the body in 3D
Labelling dots and arrows proved hard: version 2 shows the **full body**. It uses 105 new cases (`scripts/make_validation_set.py`, 15 each for `forward`, `sideways`, `backward` and 15 each for gaze `ball`, `scan`, `ball check`, `away`) shown as a **3D animation of the whole body** (`scripts/make_validation_3d.py` → `validation/labelling_page_3d.html`), with no hint of the tool's answer.

**Who labelled and how.** The labels are **the author's**, who watched every case in the 3D animation. Next to each case there was a **proposed reading** (`validation/proposed_reading.csv`: answer, confidence, reason), made without opening the key by looking at the body from above, the path on the ground and, for gaze, the curve of the nose–ball angle. The author confirmed or corrected it (`validation/author_labels.csv`) and changed it in 4 cases out of 105: the labels are therefore **not fully independent** of the proposed reading. This is why the revised ball-check rule was checked on new cases, labelled without any proposed reading (version 3)."""))
cells.append(code("""k2 = pd.read_csv(ROOT / "validation" / "key.csv", dtype={"id": str})
p2 = pd.read_csv(ROOT / "validation" / "proposed_reading.csv", dtype=str)
a2 = pd.read_csv(ROOT / "validation" / "author_labels.csv", dtype=str)
v2 = k2.merge(p2, on="id").merge(a2, on="id")
v2 = v2.assign(kind=v2.tipo.map(KIND), tool=v2.state.map(LAB), proposed=v2.answer.map(LAB), author=v2.label.map(LAB))
print(f"Author's label equal to the proposed reading: {(v2.proposed == v2.author).sum()}/{len(v2)}")
rows = []
for t, g in v2.groupby("kind"):
    for a, b in (("tool", "author"), ("tool", "proposed"), ("proposed", "author")):
        ok = g[(g[a] != "?") & (g[b] != "?")]
        rows.append({"kind": t, "comparison": f"{a} – {b}", "agreement": f"{(ok[a] == ok[b]).sum()}/{len(ok)}"})
pd.DataFrame(rows).pivot(index="comparison", columns="kind", values="agreement")"""))
cells.append(code("""for t, g in v2.groupby("kind"):
    print(f"\\n{t}: rows = tool, columns = author")
    print(pd.crosstab(g.tool, g.author))"""))
cells.append(code("""# body thresholds: median chest–run angle of each episode, recomputed with the three combinations
mv = v2[v2.kind == "movement"].copy()
def episode_median(r, col):
    s = S[(S.match_id == r.match_id) & (S.player_id == r.player_id) & S.frame.between(r.start, r.end)]
    return np.nanmedian(np.abs(s[col].to_numpy(float)))
mv["chest_run"] = mv.apply(episode_median, axis=1, col="chest_vs_run")
mv["head_chest"] = mv.apply(episode_median, axis=1, col="head_vs_chest")
rows = []
for side, back in ((45, 135), (60, 120), (75, 105)):
    pred = np.where(mv.chest_run < side, "forward", np.where(mv.chest_run <= back, "sideways", "backward"))
    rows.append({"thresholds": f"{side}°/{back}°", "agreement with the author": f"{(pred == mv.author).sum()}/{len(mv)}",
                 "agreement with the proposed reading": f"{(pred == mv.proposed).sum()}/{len(mv)}"})
display(pd.DataFrame(rows).set_index("thresholds"))
mv[mv.tool != mv.author][["id", "tool", "proposed", "author", "chest_run", "head_chest"]].round(0)"""))
cells.append(md("""**Reading of movement.** The tool agrees with the author in 42 cases out of 45 (with the proposed reading in 43). **60°/120° is still the combination that agrees most** (42 against 40 for 45°/135° and 37 for 75°/105°): as set in the plan, it is the main threshold. Of the three disagreements, two (v095, v096) are cases in which head and chest point in directions about 30° apart: the tool follows the shoulders, while the eye follows the face. The third (v043) is a 0.4 s episode with the chest at 70° from the run, just above the threshold."""))
cells.append(code("""g = v2[(v2.kind == "gaze") & (v2.tool == "ball check")]
g[["id", "tool", "proposed", "author"]]"""))
cells.append(md("""**Reading of gaze.** "Ball", "away" and **Jordet scans agree in all 45 cases**. The weak point is the **ball check**: only 8 of the 15 ball checks of the tool are ball checks for the author too (7 in the proposed reading). The 7 disagreements are of three kinds:
- the head goes on the ball and **stays there**, or was already there: the "away" before or after is only a flick (v002, v010, v072);
- the head is on the ball **between two scans** ("yes-no-yes-no-yes"; a real check is "no-yes-no", like v077) (v015, v028, v051);
- the defender **wins the ball** during the clip (v062): halfway through the clip possession passes to him, so it is no longer a case of defensive gaze.

**What follows.** The definitions of movement and of scans are confirmed. The ball-check rule was tightened (section 4b) only with conditions already used elsewhere in the tool, and it has to be checked on new cases: measured on these same 15 cases it would look better than it is."""))

cells.append(md("""### 7d. Validation version 3 (23 November): the revised ball-check rule, blind
25 new cases, never seen before (`scripts/make_validation_checks.py`): 15 ball checks **kept** by the revised rule and 10 ball checks of the first rule **dropped** by the revised one, mixed. The author labelled them in the 3D animation **without any proposed reading** (`validation/v3/author_labels.csv`)."""))
cells.append(code("""k3 = pd.read_csv(ROOT / "validation" / "v3" / "key.csv", dtype={"id": str})
v3 = k3.merge(pd.read_csv(ROOT / "validation" / "v3" / "author_labels.csv", dtype=str), on="id")
v3 = v3.assign(group=v3.gruppo.map({"tenuto": "kept", "tolto": "dropped"}), author=v3.label.map(LAB))
display(pd.crosstab(v3.group, v3.author))
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} ({100 * (c - h):.0f}–{100 * (c + h):.0f}%)"
ok = v3[v3.author != "?"]
share = {g: (d.author == "ball check").mean() for g, d in ok.groupby("group")}
for g, d in ok.groupby("group"):
    print(f"{g}: ball checks for the author {wilson((d.author == 'ball check').sum(), len(d))}")
# the first rule = kept + dropped, weighted as in the two matches
near = lambda e: e[(e.phase == "out of possession") & (e.role != "GK") & (e.ball_m < 30)]
n_new, n_old = len(near(states.ball_checks(S))), len(near(states.ball_checks(S, strict=False)))
first = (n_new * share["kept"] + (n_old - n_new) * share["dropped"]) / n_old
print(f"Estimate for the first rule: {first:.0%} of its ball checks are ball checks (v2, with a proposed reading: 8/15)")"""))
cells.append(md("""**Reading.** Of the 15 ball checks kept by the revised rule, **9 are ball checks for the author too** (60%, interval 36–80%); 5 are seen as scans and 1 as "ball". Of the 9 dropped cases that could be classified, 7 are not ball checks. The revised rule therefore drops mostly wrong cases and improves on the first one (about 40–50% of true ball checks), but **remains weak**.

The remaining error is almost always the same: **ball check against scan**. In a ball–away–ball–away–ball sequence the two events overlap, and what decides is which state is the "base", which half a second before and after is not enough to establish. In the cases with the ball very close (w010) or with the pose missing for a while (w014) it is hard to tell even by eye.

**What follows.** The ball check stays in the tool as an **experimental** event, with these numbers declared, and does not enter the tactical study. Gaze is described with the three numbers of section 4c. A possible future improvement: classify each gaze switch by the prevailing state over a longer window (for example ±1 s)."""))

cells.append(md("""### 7e. Validation version 4 (1 December): the groups of the tactical study, blind
The tactical study (notebooks 03–07) splits the duels by what the first defender does in the **first 0.4 s** of his retreat: `runs back` (he runs with his chest where he runs) or `facing` (he moves sideways or backwards, facing the play). Validation v2 checked the way of moving on episodes of any player, with a proposed reading next to each case; this check is on **the duels of the study themselves, blind**.

`scripts/make_validation_duels.py` drew 40 of the 541 duels, **20 per group** (seed 2027), leaving out the 18 duels the author had already seen (the chapters and the random examples of the 3D viewer, the two duels of figure 1). Each duel is shown in 3D from 0.5 s before to 1.2 s after the start, with the marks "inizio" and "fine" on the 0.4 s that decide the group (`validation/v4/labelling_page_3d.html`). The author said how the defender moves between the marks (runs, sideways, backwards, or `?`), **without any proposed reading and without the key** (`validation/v4/author_labels.csv`). Runs = `runs back`; sideways or backwards = `facing`.

Because the duels were drawn 20 per group of the tool, the share of agreement within each group estimates directly how often the tool's group is right when it says `facing` and when it says `runs back` (the PPV and NPV of notebook 09, with the author's eye as the reference)."""))
cells.append(code("""k4 = pd.read_csv(ROOT / "validation" / "v4" / "key.csv", dtype={"id": str})
v4 = k4.merge(pd.read_csv(ROOT / "validation" / "v4" / "author_labels.csv", dtype=str, keep_default_na=False), on="id")
v4 = v4.assign(tool=v4.gruppo, way=v4.label.map(LAB))
v4["author"] = v4.way.map({"forward": "runs back", "sideways": "facing", "backward": "facing", "?": "?"})
display(pd.crosstab(v4.tool.rename("group of the tool"), v4.way.rename("the author sees")))
ok = v4[v4.author != "?"].reset_index(drop=True)
print(f"Unclear for the author: {(v4.author == '?').sum()} of {len(v4)} "
      f"({(v4[v4.author == '?'].tool == 'facing').sum()} facing, {(v4[v4.author == '?'].tool == 'runs back').sum()} runs back for the tool)")
print(f"Same group, clear cases: {wilson((ok.author == ok.tool).sum(), len(ok))}")
for g, d in ok.groupby("tool"):
    print(f"  the tool says {g}: the author agrees in {wilson((d.author == g).sum(), len(d))}")

def kappa(t, u):
    po = (t == u).mean(); pe = sum((t == v).mean() * (u == v).mean() for v in ("facing", "runs back"))
    return (po - pe) / (1 - pe)
def dilution(d):
    \"\"\"PPV + NPV − 1 with the author's eye as the reference: how much a difference between the tool's groups is diluted.\"\"\"
    return (d[d.tool == "facing"].author == "facing").mean() + (d[d.tool == "runs back"].author == "runs back").mean() - 1
rng = np.random.default_rng(2027)
boot_k, boot_f = [], []
for _ in range(4000):          # cases resampled within each group of the tool, as they were drawn
    b = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)) for _, g in ok.groupby("tool")])
    boot_k.append(kappa(b.tool.to_numpy(), b.author.to_numpy())); boot_f.append(dilution(b))
lo_k, hi_k = np.percentile(boot_k, [2.5, 97.5]); lo_f, hi_f = np.percentile(boot_f, [2.5, 97.5])
print(f"Cohen's kappa: {kappa(ok.tool.to_numpy(), ok.author.to_numpy()):.2f} (95% {lo_k:.2f} to {hi_k:.2f})")
print(f"Dilution factor PPV + NPV − 1: {dilution(ok):.2f} (95% {lo_f:.2f} to {hi_f:.2f}); "
      f"counting the unclear cases as disagreements: {dilution(v4.assign(author=v4.author.replace('?', 'unclear'))):.2f}")"""))
cells.append(code("""# the cases that do not agree, with the median angles of the tool over the 0.4 s
odd = v4[(v4.author == "?") | (v4.author != v4.tool)].copy()
odd["chest_run"] = odd.apply(episode_median, axis=1, col="chest_vs_run")
odd["head_chest"] = odd.apply(episode_median, axis=1, col="head_vs_chest")
odd["speed"] = odd.apply(lambda r: float(np.nanmedian(S[(S.match_id == r.match_id) & (S.player_id == r.player_id)
                                                        & S.frame.between(r.start, r.end)].speed)), axis=1)
odd[["id", "tool", "way", "chest_run", "head_chest", "speed"]].round(1)"""))
cells.append(md("""**Reading.** The author and the tool put the duel in the same group in **30 of the 35 clear cases** (86%, interval 71–94%; Cohen's kappa 0.72, 95% 0.49 to 0.94). The errors are not symmetric:
- when the tool says **`facing`**, the author agrees in **16 of 17** cases (94%); the one exception (d027) has the chest at 71° from the run, just above the 60° threshold;
- when the tool says **`runs back`**, the author agrees in **14 of 18** (78%). The four exceptions are all of the same kind: the tool sees the chest within 8–49° of the run (well inside "runs"), the author sees a defender moving sideways. The head–chest angle is not systematically large (9–42°), so this is not mainly the face-versus-shoulders difference found in v2. We did not look at these cases again, to keep the check blind; possible reasons are that the eye judges "sideways" from the path across the pitch or from the steps of the legs, while the shoulders stay aligned with the run.

Five duels were unclear for the author: a defender who goes backwards and then runs (d004), one who mixes backwards and sideways steps (d021), one who is walking (d020, 1.6 m/s), and two without a note.

**What follows for the study.** If the author's eye is taken as the reference and the errors do not depend on what happens later in the duel, comparing the tool's groups dilutes a true difference by the factor PPV + NPV − 1 = **0.72** (95% 0.49 to 0.94; 0.50 if the unclear cases are counted as disagreements), as derived in notebook 09. The differences estimated in the study (metres, double-team) would therefore be, if anything, **smaller in size than the true ones, not larger**: the double-team difference of about +10 points is not produced by errors of this kind. Limits: 35 clear cases, hence wide intervals; a single person labelling; and with so few cases we cannot check whether the errors depend on the outcome."""))

cells.append(md("""## 8. Summary
- The tool produces three states per player and frame in a few seconds per match, with a cache in `data/derived/`.
- It works where pose exists, i.e. **near the ball**; far from the ball the states are almost always unknown.
- The consistency checks hold: plausible speeds by way of moving (forward > sideways > backward), shoulders and hips agree in 97% of cases, head rotations within the limits of the neck, plausible episode durations.
- **Blind validation v1** (100 samples, first reading without the key): movement 58/58 on the clear cases, gaze 30/31 with 9 uncertain. Main body threshold: **60°/120°**. A second check found two problems in v1: in the images shoulders and run were both black (easy to confuse), and gaze could be read in two ways (relative to the ball or to the body). Once the images were fixed, the movement labels agree.
- The first scan rule was too loose (defenders passed by the ball, heads held side-on around 60°). **Final definition** (section 4b): Jordet look around; gaze described in three numbers (section 4c).
- **Validation v2** (section 7c, body in 3D; the author's labels on a proposed reading): movement 42/45, 60°/120° threshold confirmed; gaze 53/60, with ball, away and scans 45/45 and **ball check 8/15** → ball-check rule tightened (section 4b).
- **Validation v3** (section 7d, 25 new cases labelled blind by the author): 9 of the 15 kept ball checks are ball checks (60%, interval 36–80%), 7 of the 9 dropped ones are not. The ball check remains an **experimental** event: it is confused with a scan when the "base" state is unclear.
- The author's v2 labels are not independent of the proposed reading (changed in 4 cases out of 105): this is declared.
- **Validation v4** (section 7e, 40 duels of the tactical study labelled blind by the author, 20 per group): same group in 30 of 35 clear cases (kappa 0.72). When the tool says `facing` the author agrees in 16/17, when it says `runs back` in 14/18 (the exceptions look sideways to the eye). Dilution factor 0.72: the differences of the study are, if anything, underestimated in size."""))

nb.cells = cells
path = str(NB / "02_tool_validation.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
