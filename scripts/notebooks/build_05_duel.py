from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 05 · Delay or run back: **the whole duel** (part 3b, second part)

**Why this notebook.** Notebook 04 looked at one number: the metres the attack gains in 3 s. But a defender does not delay only to take metres away: he delays to **avoid being beaten**, to **avoid line-breaking passes**, to **wait for help** and to **give his teammates time to get back**. So we look at the duel **as a whole**, in a single analysis: what happens in the 3 seconds after the first defender starts retreating, on the **attack's side** and on his **teammates' side**, second by second.

The measures were written in the plan (`docs/PLAN_3B.md`, part two) **before** computing them.

**Two parts.**
- **Sections 1–6: checking the measures. Here the group (facing or runs back) never appears.** As in step 4a, before any comparison we check that every measure measures what it should, on all episodes together and on duels drawn at random. The open choices that emerged were fixed in the plan (section 6).
- **Sections 7–9: the comparison** between defenders who delay and defenders who run back, on the whole duel, with the model and the reading rule written in the plan beforehand."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from bodystates import duel, match, outcomes, paths, retreat, viz

viz.style()
pd.set_option("display.precision", 2)
P = paths.POSE_MATCHES"""))

cells.append(md("""## 1. The six measures of the duel
Same episodes as notebook 04 (main specification: 60°/120°, 0.4 s, 1.5 m/s, 60°, 15 m), followed **every half second from 0 to 3 s** after the start (time zero = the first defender starts retreating). Code: `bodystates/duel.py`.

| Side | Measure | Exact definition |
|---|---|---|
| attack | **Metres gained** | as in notebook 04: metres gained towards goal with the ball under the attack's control (chain of possessions) |
| attack | **Defender beaten** | in a frame in which the attack controls the ball, the player in possession is at least **1 m closer to goal** than the first defender |
| attack | **Line broken** | a **completed** pass played by the chain breaks **at least one** SkillCorner defensive line (first, second-last or last) |
| attack | **Ball recovered** | the defender's team starts a possession |
| teammates | **Teammates behind the ball** | outfield teammates of the first defender (himself and the goalkeeper excluded) between the ball and their own goal; also at −1 s, before the choice |
| teammates | **Double-team** | a teammate of the first defender starts a SkillCorner `on_ball_engagement` (any subtype: pressure, pressing, counter-press, recovery press, other) **on the first carrier**: two defenders on the same player |

Three choices differ from the first version of the plan, all fixed **before** comparing the groups: "line broken" counts **at least one** line, not only the last one (last-line breaks are too rare); the double-team uses the engagements **recorded by SkillCorner** instead of a distance threshold of our own; and it counts only engagements **on the first carrier** (decided after the check of section 4.5: the first version counted any engagement on whoever had the ball).

The yes/no measures are stored as the time of their first occurrence: "by 2 s" means "it happened within the first 2 seconds"."""))

cells.append(code("""E = pd.concat([retreat.episodes(m) for m in P], ignore_index=True)
E = E.drop(columns="group")              # the group is not used in this notebook
R = pd.concat([duel.duel_record(m, E[E.match_id == m]) for m in P], ignore_index=True)
O = pd.concat([outcomes.controlled_gain(m, E[E.match_id == m], 3.0) for m in P], ignore_index=True)
D = R.merge(O[["key", "stop", "n_passes"]], on="key").merge(E[["key", "c_dist_to_goal_m"]], on="key")
cols = [c for c in R.columns if c.startswith(("gain_", "behind_", "mates_")) and c != "mates_end"]
print(f"episodes: {len(R)} · missing values in metres and teammates: {int(R[cols].isna().sum().sum())}")
mates = [c for c in cols if c.startswith("mates_")]
print(f"teammates counted per episode (outfield, first defender excluded): {[int(v) for v in np.unique(R[mates].to_numpy())]}")"""))

cells.append(md("""## 2. Tests on hand-built scenes
`tests/test_duel.py` (all passing, with those of the other modules):
- **beaten**: level with the defender is not beaten, one metre beyond is; only the first frame counts;
- **line broken**: only **completed** passes played within the horizon count; with two lines broken the furthest is reported; missing flags and other endings (shot) do not count;
- **first event in a window**: inclusive window, events before or after ignored (used for the recovery and the double-team);
- **behind the ball**: a teammate level with the ball is not behind it."""))
cells.append(code("""import subprocess
print(subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:warnings", str(ROOT / "tests")],
                     capture_output=True, text=True, cwd=ROOT).stdout.strip().splitlines()[-1])"""))

cells.append(md("""## 3. The duel second by second, all episodes together
Each panel is one measure, on the same time axis. **One line only: all 579 episodes together**, without separating defenders who delay from those who run back. It shows how a typical duel unfolds and whether every measure behaves sensibly."""))
cells.append(code("""Lt = duel.by_time(R)
T = Lt.groupby("t")[["gain_m", "beaten", "line_broken", "recovered", "double_team", "behind_ball"]].mean()
T.loc[-1.0] = [np.nan] * 5 + [R["behind_-1"].mean()]
T = T.sort_index()
panels = [("gain_m", "metres gained (mean, m)", 1), ("beaten", "defender beaten (%)", 100),
          ("line_broken", "line broken (%)", 100), ("recovered", "ball recovered (%)", 100),
          ("behind_ball", "teammates behind the ball (mean)", 1), ("double_team", "double-team on the carrier (%)", 100)]
fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), layout="constrained", sharex=True)
for ax, (c, label, k) in zip(axs.ravel(), panels):
    s = T[c].dropna() * k
    if c == "double_team":
        a = 100 * Lt.groupby("t").double_any.mean()
        ax.plot(a.index, a.values, color=viz.GRAY, lw=1.4, ls="--", label="any engagement (first version)")
        ax.legend(fontsize=8, loc="upper left")
    ax.plot(s.index, s.values, color=viz.INK, lw=2, marker="o", ms=4)
    ax.axvline(0, color=viz.MUTED, lw=0.8, ls=":")
    ax.set_title(label, fontsize=10)
    ax.set_xlim(-1.2, 3.2)
    if c == "behind_ball":
        ax.set_ylim(0, 9)
    elif c == "double_team":
        ax.set_ylim(0, 58)
    else:
        ax.set_ylim(0, max(s.max() * 1.15, 1))
for ax in axs[1]:
    ax.set_xlabel("seconds from the start of the episode")
fig.text(0.01, 1.01, "attack side: metres, beaten, line broken, ball recovered · teammates side: behind the ball, double-team", fontsize=9, color=viz.MUTED)
plt.show()
shown = T.loc[[-1.0, 0.0, 1.0, 2.0, 3.0]].copy()
for c in ["beaten", "line_broken", "recovered", "double_team"]:
    shown[c] = (100 * shown[c]).round(1)
shown.rename(columns={"gain_m": "metres (mean)", "beaten": "beaten %", "line_broken": "line broken %",
                      "recovered": "recovered %", "double_team": "double-team %", "behind_ball": "behind the ball"}).rename_axis("t (s)")"""))
cells.append(md("""**Reading.**
- **Metres**: they grow almost in a straight line, about 2 m per second (6.3 m on average at 3 s; the median of notebook 04 was 5.2 m).
- **Beaten**: almost never in the first second (0.5%), then it accelerates: 13% of duels by 3 s. Being beaten takes time: the ball first has to move.
- **Line broken** and **ball recovered**: rare, about **7%** of duels each by 3 s.
- **Teammates behind the ball**: 5.1 on average 1 s before the start, 4.6 at the start, then stable (4.7 at 3 s). In the second before the start the ball moves forward and leaves about half a teammate behind it; after that, on average, the teammates who get back balance the ball that advances.
- **Double-team on the carrier**: frequent, **33%** of duels by 3 s, mostly within the first second and a half. Counting any engagement by a teammate, as in the first version of the plan (dashed line), it would be 50%: section 4.5 explains why we count only those on the carrier.

Every curve starts where it must (0 at time zero for the events; at time zero 1% of duels already has a teammate starting an engagement in that very frame) and grows over time."""))

cells.append(md("""## 4. Checks, one measure at a time"""))
cells.append(md("""### 4.1 Defender beaten
Who beats the first defender, and is it a real gain for the attack?"""))
cells.append(code("""b = D.t_beaten.notna()
print(f"beaten within 3 s: {b.sum()} duels ({b.mean():.0%}) · median time {D.t_beaten.median():.1f} s")
print("how:", D.beaten_via.value_counts().to_dict(), "· completed passes in the beaten duels:", D[b].n_passes.value_counts().sort_index().to_dict())
print(f"metres gained in 3 s (median): beaten {D[b].gain_3.median():.1f} m · not beaten {D[~b].gain_3.median():.1f} m")"""))
cells.append(md("""**Reading.** In 3 seconds the first defender is beaten in 13% of duels, and almost always **by a pass** (58 cases out of 76), not by the carrier who dribbles past him (18). When it happens the attack really gains ground: 13.9 m in the median against 4.2 m. The measure captures what it should: the ball that ends up behind the defender."""))

cells.append(md("""### 4.2 Line broken
Which lines, and how this measure relates to "beaten"."""))
cells.append(code("""l = D.t_line.notna()
print(f"line broken within 3 s: {l.sum()} duels ({l.mean():.0%}) · furthest line broken:", D.line.value_counts().to_dict())
pd.crosstab(l.rename("line broken"), b.rename("defender beaten"), margins=True, margins_name="all")"""))
cells.append(md("""**Reading.** 40 duels (7%): 8 break only the first line, 21 the second-last, 11 the last. More than half (24) also beat the first defender; the other 16 break a line far from him (the first defender is not always in the line that is broken). It is a different piece of information from "beaten", but **rare**: section 6 says what this means for the comparison."""))

cells.append(md("""### 4.3 Ball recovered
If the defence recovers the ball, the attack's chain must have stopped with a loss. We check it."""))
cells.append(code("""r = D.t_recovered.notna()
print(f"ball recovered within 3 s: {r.sum()} duels ({r.mean():.0%})")
pd.crosstab(D.stop.rename("why the attack's chain stops (notebook 04)"), r.rename("ball recovered"))"""))
cells.append(md("""**Reading.** All 42 recoveries (7%) come after a chain stopped by a loss: possession lost (22), unsuccessful pass (16) or a shot (4, after which the defence restarts). None when the attack still controls the ball or has a pass in the air: the two measures agree."""))

cells.append(md("""### 4.4 Teammates behind the ball
The count must be complete (9 outfield teammates), based on a reliable ball, and plausible."""))
cells.append(code("""det = []
for m in P:
    fr = match.pose_frames(m)
    s = E[E.match_id == m].start.to_numpy()
    det += [fr.ball_detected.reindex(s + o).to_numpy() for o in (-25, 0, 75)]
print(f"ball detected by the camera at −1, 0 and 3 s: {np.nanmean(np.concatenate(det)):.0%} of the instants (otherwise SkillCorner's estimate)")
show = pd.DataFrame({t: [R[f"behind_{t:g}"].mean(), R[f"behind_seen_{t:g}"].mean()] for t in (-1, 0, 3)},
                    index=["all teammates", "only teammates detected by the camera"]).rename(columns=lambda t: f"at {t:+g} s")
display(show.round(2))
band = D.groupby(pd.cut(D.c_dist_to_goal_m, [0, 30, 45, 60, 110]), observed=True)["behind_-1"].mean().round(1)
print("teammates behind the ball at −1 s, by the carrier's distance from goal (m):", {str(k): v for k, v in band.items()})
print(f"correlation: {np.corrcoef(D['behind_-1'], D.c_dist_to_goal_m)[0, 1]:.2f}")"""))
cells.append(md("""**Reading.** Nine teammates are counted in every duel (no missing players), and the ball is detected by the camera in 95% of the instants used. About three quarters of the teammates behind the ball are seen by the camera (3.7–3.9 out of 4.6–5.1): the others are estimated by SkillCorner, which is why the plan has a control with detected teammates only. The count is plausible: the farther the carrier is from goal, the more teammates are behind the ball (3.5 within 30 m, 6.9 beyond 60 m; correlation 0.58)."""))

cells.append(md("""### 4.5 Double-team: why only on the carrier
In the first version of the plan the double-team counted **any** engagement by a teammate on whoever had the ball: half of the duels by 3 s, too many for what a coach means by the word. We look at what these engagements are (the first engagement by a teammate in each duel)."""))
cells.append(code("""da = D.t_double_any.notna()
print(f"any engagement by a teammate within 3 s (first version): {da.sum()} duels ({da.mean():.0%}) · median time {D.t_double_any.median():.1f} s")
print(f"  the first one is on the first carrier: {(D.double_any_on_carrier == True).sum()} · "
      f"on another attacker after a pass: {(D.double_any_on_carrier == False).sum()} ({(D.double_any_on_carrier == False).mean():.0%} of all duels)")
print(f"double-team on the first carrier (decided measure): {D.t_double.notna().sum()} duels ({D.t_double.notna().mean():.0%}) · median time {D.t_double.median():.1f} s")
print(f"a teammate already engaging the carrier at the start (before the choice): {D.engaged_at_start.sum()} duels ({D.engaged_at_start.mean():.0%})")
pd.crosstab(D.double_any_subtype.str.replace("_", " ").rename("SkillCorner subtype of the first engagement"),
            D.double_any_on_carrier.map({True: "on the first carrier", False: "on another attacker"}), margins=True, margins_name="all")"""))
cells.append(md("""**Reading.** Counting any engagement mixes two different things:
- **on the first carrier**: two defenders on the same player, the football meaning of a double-team. It is mostly a *recovery press*, a teammate getting back and closing on the carrier (114 of the 186 first engagements on him);
- **on another attacker after a pass** (103 duels, 18%): pressure on the next receiver, not a double-team.

Moreover, in **30%** of duels a teammate is **already** engaging the carrier at the start, before the defender's choice: that is context, not an outcome.

**Decision (26 November, before the comparison):** the double-team is an engagement by a teammate **on the first carrier** (189 duels, 33%; median time 1.0 s); "a teammate already engaging the carrier at the start" enters the model as a control; the wider version remains only as a check."""))

cells.append(md("""## 5. Six duels drawn at random
Attack to the right. **Attack** in black and blue: black circle = carrier at the start, black lines = players carrying the ball, dashed blue arrows = completed passes, white star = the last point controlled within 3 s, **×** = where the first defender is beaten. **Defence** in orange: square = the first defender at the start, with his path over the 3 s; circles = his teammates at 3 s, **filled if behind the ball**. White dot = the ball at 3 s; to the right of the dotted line is "behind the ball". Above each panel, the duel's events."""))
cells.append(code("""L, W = match.pitch_size(P[0])
Oi = O.set_index("key")
ex = R.sample(6, random_state=5).reset_index(drop=True)
fig, axs = plt.subplots(2, 3, figsize=(16, 9.6), layout="constrained")
for k, ax in enumerate(axs.ravel()):
    d = ex.iloc[k]
    viz.duel_panel(ax, Oi.loc[d.key], d, length=L, width=W, title=f"{k + 1}. " + viz.duel_text(d))
plt.show()"""))
cells.append(md("""### And six duels in which the defender is beaten
The rarest events are where an error would show most clearly."""))
cells.append(code("""ex = R[R.t_beaten.notna()].sample(6, random_state=7).reset_index(drop=True)
fig, axs = plt.subplots(2, 3, figsize=(16, 9.6), layout="constrained")
for k, ax in enumerate(axs.ravel()):
    d = ex.iloc[k]
    viz.duel_panel(ax, Oi.loc[d.key], d, length=L, width=W, title=f"{k + 1}. " + viz.duel_text(d))
plt.show()"""))
cells.append(md("""**Reading of the examples.** The measures fall where they should.
- In the first figure, in duel 3 the carrier ends **level** with the first defender but not one metre beyond him: not beaten. In duels 2 and 4 the attack plays **backwards** and the teammates behind the ball increase (4 → 8, 8 → 9), as they must when the ball goes back. In duel 6 the × is on the receiver of the pass, beyond the defender.
- In the second figure, in duels 1, 2 and 6 the **carrier himself** runs past the defender; in 3, 4 and 5 the ball reaches a teammate **behind him** with a pass (in 3 and 4 that pass also breaks the second-last line).
- In every panel the filled circles match the number of teammates behind the ball written above it."""))

cells.append(md("""## 6. Decisions taken before the comparison (26 November)
The measures work. Four points emerged from the checks; they were decided **before** separating the groups and written in the plan (`docs/PLAN_3B.md`, part two, "Decisions of 26 November").

**(a) Double-team.** Only engagements by a teammate **on the first carrier** (33%), the football meaning of the word; "a teammate already engaging the carrier at the start" (30%) enters the model as a **control**, as the count at −1 s does for teammates behind the ball. The wider version (any engagement, 50%) remains only as a check.

**(b) Rare events.** "Line broken" and "ball recovered" happen in about 7% of duels, "beaten" in 13%. With 148 and 393 episodes the comparison will be imprecise. The table below gives the expected half-width of the 95% interval of a difference, computed only from the overall frequencies (no groups): roughly ±5 percentage points for the rare events, about the practical threshold of the plan. We keep them, knowing that they can show only large differences.

**(c) Teammates behind the ball.** The expected precision is about ±0.5 teammates (±0.44 taking into account the count at −1 s), larger than the practical threshold of the plan (0.25 teammates): we can see a difference of half a teammate, not of a quarter. A declared limit.

**(d) One analysis, one reading.** The six measures are estimated together at six instants, with one bootstrap and one **joint** interval for all of them (section 7), instead of separate tests with a multiple-testing correction."""))
cells.append(code("""n1, n0 = 148, 393        # facing and runs-back episodes of the main specification (notebook 03)
k = np.sqrt(1 / n1 + 1 / n0)
rows = []
for name, p in [("defender beaten", D.t_beaten.notna().mean()), ("line broken", D.t_line.notna().mean()),
                ("ball recovered", D.t_recovered.notna().mean()),
                ("double-team on the first carrier", D.t_double.notna().mean()),
                ("double-team, any engagement (check)", D.t_double_any.notna().mean())]:
    rows.append({"measure (by 3 s)": name, "overall frequency": f"{p:.0%}", "expected ± of the difference": f"{196 * np.sqrt(p * (1 - p)) * k:.1f} pp"})
sd, sd_change = D.behind_3.std(), (D.behind_3 - D["behind_-1"]).std()
rows.append({"measure (by 3 s)": "teammates behind the ball", "overall frequency": f"mean {D.behind_3.mean():.1f}",
             "expected ± of the difference": f"{1.96 * sd * k:.2f} teammates ({1.96 * sd_change * k:.2f} with the count at −1 s)"})
pd.DataFrame(rows).set_index("measure (by 3 s)")"""))
cells.append(md("""*How it is computed: 1.96 × standard deviation × √(1/148 + 1/393), the half-width of a 95% interval for a difference between two groups of those sizes; the model's controls make it a little narrower, the clustering by possession a little wider. It uses only the frequencies of all episodes together.*"""))
cells.append(md("""## 7. The comparison: delaying against running back, on the whole duel
**From here on the group is used**, for the first time in this notebook. Everything below was fixed beforehand in the plan (part two, "Decisions of 26 November").

- **Episodes**: the 541 of the main specification (148 facing, 393 runs back), as in notebook 04.
- **Model**, for every measure and every instant t = 0.5, 1, …, 3 s: *Y*(t) = α + τ(t)·facing + β·*X* + match + ε, with *X* = the context at −1 s (defender–carrier distance, carrier speed towards goal, carrier distance from goal, teammates behind the defender) and the carrier acceleration over the last 0.4 s, exactly as in notebook 04. Each measure also controls for its own starting value when it has one: teammates behind the ball at −1 s; a teammate already engaging the carrier at the start. Yes/no measures are in **percentage points**.
- **τ(t)** is the facing − runs back difference at instant t, in the same context.
- **Two versions**: with the carrier speed (main) and without it (the bracket of notebook 04).
- **Uncertainty**: one bootstrap by possession (2,000 replications) for all the estimates together; pointwise 95% intervals (percentiles) and a **joint 95% band** over the 36 estimates of each version (sup-t: the band contains all of them at once in 95% of the replications). Estimates with no variation at all (an event that never happens by that instant, e.g. "beaten" at 0.5 s) are exactly zero and do not enter the band.
- **Reading rule** (at 3 s, version with the carrier speed, joint band): favourable to delaying only if teammates behind the ball, or at least two of beaten, line broken, teammates behind and double-team, exclude zero in the expected direction, **and** no measure excludes zero in the opposite direction."""))
cells.append(code("""import time
from bodystates import stats
EP = pd.concat([retreat.episodes(m) for m in P], ignore_index=True)
K = EP[EP.group != "unknown"].copy()
K["D"] = (K.group == "facing").astype(int)
CTX = pd.concat([retreat.context_at(m, K[K.match_id == m]) for m in P], ignore_index=True)
PRE = {c: c + "_pre" for c in ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind"]}
K = K.merge(CTX.rename(columns=PRE), on="key")
X_PRE = list(PRE.values()) + ["c_accel"]
VERSIONS = {"with carrier speed": X_PRE, "without carrier speed": [c for c in X_PRE if c != "c_speed_to_goal_pre"]}
C = K[["key", "match_id", "possession_id", "D"] + X_PRE].merge(R, on="key")
C["poss"] = C.match_id.astype(str) + ":" + C.possession_id.astype(str)
C["engaged_at_start"] = C.engaged_at_start.astype(float)
print(f"episodes: {len(C)} ({C.D.sum()} facing, {(1 - C.D).sum()} runs back) in {C.poss.nunique()} possessions · "
      f"missing covariates: {int(C[X_PRE + ['behind_-1']].isna().sum().sum())}")"""))
cells.append(code("""# name: (label, unit, expected direction if delaying helps, own starting value, measure at instant t)
MEASURES = {
    "metres":    ("metres gained", "m", -1, [], lambda d, t: d[f"gain_{t:g}"]),
    "beaten":    ("defender beaten", "pp", -1, [], lambda d, t: 100.0 * (d.t_beaten <= t)),
    "line":      ("line broken", "pp", -1, [], lambda d, t: 100.0 * (d.t_line <= t)),
    "recovered": ("ball recovered", "pp", 0, [], lambda d, t: 100.0 * (d.t_recovered <= t)),
    "behind":    ("teammates behind the ball", "teammates", +1, ["behind_-1"], lambda d, t: d[f"behind_{t:g}"]),
    "double":    ("double-team on the carrier", "pp", +1, ["engaged_at_start"], lambda d, t: 100.0 * (d.t_double <= t)),
}
TT = duel.TIMES

def design(df, covs):
    M, _ = stats.design(df, covs, ["match_id"])
    return np.column_stack([M[:, :1], df.D.to_numpy(float), M[:, 1:]])

def blocks(df, covs, measures, times):
    \"\"\"Measures that share the same design go together: [(X, Y, labels)].\"\"\"
    by_extra = {}
    for name, spec in measures.items():
        by_extra.setdefault(tuple(spec[3]), []).append(name)
    out = []
    for extra, names in by_extra.items():
        labels = [(n, t) for n in names for t in times]
        Y = np.column_stack([measures[n][4](df, t).to_numpy(float) for n, t in labels])
        out.append((design(df, covs + list(extra)), Y, labels))
    return out

def taus(X, Y):
    with np.errstate(all="ignore"):           # spurious numpy warnings on macOS (see bodystates/stats.py)
        return np.linalg.lstsq(X, Y, rcond=None)[0][1]

def run(df, covs, measures=MEASURES, times=TT, B=2000, seed=2026):
    \"\"\"All the estimates and one bootstrap by possession shared by all of them.\"\"\"
    df = df.reset_index(drop=True)
    bl = blocks(df, covs, measures, times)
    index = pd.MultiIndex.from_tuples([l for *_, ls in bl for l in ls], names=["measure", "t"])
    est = np.concatenate([taus(X, Y) for X, Y, _ in bl])
    groups = list(df.groupby("poss").indices.values())
    rng = np.random.default_rng(seed)
    boots = np.empty((B, len(est)))
    for b in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots[b] = np.concatenate([taus(X[idx], Y[idx]) for X, Y, _ in bl])
    if not np.isfinite(boots).all():
        raise FloatingPointError("non-finite bootstrap estimate")
    return index, est, boots

def summarise(index, est, boots, level=0.95):
    \"\"\"Pointwise percentile intervals and the joint (sup-t) band.\"\"\"
    se = boots.std(axis=0, ddof=1)
    var = se > 1e-9
    tmax = np.max(np.abs(boots[:, var] - est[var]) / se[var], axis=1)
    c = float(np.quantile(tmax, level))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    tab = pd.DataFrame({"tau": est, "se": se, "low": lo, "high": hi,
                        "joint_low": est - c * se, "joint_high": est + c * se}, index=index)
    return tab, c

t0 = time.time()
S = {v: summarise(*run(C, covs)) for v, covs in VERSIONS.items()}
for v, (tab, c) in S.items():
    print(f"{v}: {int((tab.se > 1e-9).sum())} estimates with variation · joint critical value {c:.2f} (pointwise: 1.96)")
print(f"check: metres at 3 s, with carrier speed: τ = {S['with carrier speed'][0].loc[('metres', 3.0), 'tau']:+.2f} m (notebook 04: −0.03) · {time.time() - t0:.0f} s")"""))
cells.append(md("""### 7.1 The picture at 3 seconds"""))
cells.append(code("""main, c_main = S["with carrier speed"]
alt, _ = S["without carrier speed"]
WORD = {-1: "lower", 0: "none", 1: "higher"}
def verdict(r, expected):
    s = 1 if r.joint_low > 0 else (-1 if r.joint_high < 0 else 0)
    if s == 0:
        return "includes zero"
    if expected == 0:
        return "excludes zero (no expected direction)"
    return "excludes zero, expected direction" if s == expected else "excludes zero, OPPOSITE direction"
rows, V = [], {}
for name, (label, unit, expected, _, f) in MEASURES.items():
    r, r0 = main.loc[(name, 3.0)], alt.loc[(name, 3.0)]
    V[name] = verdict(r, expected)
    rows.append({"measure (by 3 s)": label, "unit": unit, "runs back: mean": f(C[C.D == 0], 3.0).mean(),
                 "expected if delaying helps": WORD[expected], "facing − runs back": r.tau,
                 "pointwise 95%": f"{r.low:+.2f} … {r.high:+.2f}", "joint 95%": f"{r.joint_low:+.2f} … {r.joint_high:+.2f}",
                 "reading": V[name], "without carrier speed": f"{r0.tau:+.2f} ({r0.low:+.2f} … {r0.high:+.2f})"})
display(pd.DataFrame(rows).set_index("measure (by 3 s)").round(2))
directional = ["beaten", "line", "behind", "double"]
n_exp = sum(V[n] == "excludes zero, expected direction" for n in directional)
opposite = [n for n in V if "OPPOSITE" in V[n]]
favourable = (V["behind"] == "excludes zero, expected direction" or n_exp >= 2) and not opposite
same_dir = sum(np.sign(main.loc[(n, 3.0), "tau"]) == MEASURES[n][2] for n in ["metres"] + directional)
print(f"reading rule of the plan: {'FAVOURABLE to delaying' if favourable else 'not favourable: no effect is claimed'} · "
      f"measures excluding zero in the expected direction: {n_exp} of 4 · in the opposite direction: {len(opposite)}")
print(f"profile: estimates at 3 s in the expected direction (sign only): {same_dir} of 5 (metres, beaten, line broken, behind, double-team)")"""))
cells.append(md("""### 7.2 The whole duel, second by second
Each panel is one measure. **Orange**: the facing − runs back difference with the carrier speed (main), with its **joint** band (shaded) and the pointwise intervals (thin bars). **Grey dashed**: the version without the carrier speed. Light grey band: the "small in practice" zone of the plan (1 m, 5 percentage points, 0.25 teammates)."""))
cells.append(code("""PRACT = {"m": 1.0, "pp": 5.0, "teammates": 0.25}
fig, axs = plt.subplots(2, 3, figsize=(14, 7.2), layout="constrained", sharex=True)
for ax, (name, (label, unit, expected, _, _)) in zip(axs.ravel(), MEASURES.items()):
    m, a = main.loc[name], alt.loc[name]
    t = m.index.to_numpy(float)
    ax.axhspan(-PRACT[unit], PRACT[unit], color="#eeeeee", zorder=0)
    ax.axhline(0, color=viz.INK, lw=0.8)
    ax.fill_between(t, m.joint_low, m.joint_high, color=viz.RED, alpha=0.18, lw=0)
    ax.vlines(t, m.low, m.high, color=viz.RED, lw=1.2)
    ax.plot(t, m.tau, color=viz.RED, lw=2.2, marker="o", ms=4, label="with carrier speed")
    ax.plot(t, a.tau, color=viz.GRAY, lw=1.4, ls="--", marker="o", ms=3, label="without carrier speed")
    arrow = {-1: "↓ expected if delaying helps", 1: "↑ expected if delaying helps", 0: "no expected direction"}[expected]
    ax.set_title(f"{label} ({unit})\\n{arrow}", fontsize=9.5)
for ax in axs[1]:
    ax.set_xlabel("seconds from the start of the episode")
axs[0, 0].legend(fontsize=8, loc="lower left")
fig.suptitle("facing − runs back difference in the same context", x=0.01, ha="left", fontsize=11)
plt.show()"""))
cells.append(code("""ex = main[(main.joint_low > 0) | (main.joint_high < 0)].copy()
ex["runs back: mean"] = [MEASURES[n][4](C[C.D == 0], t).mean() for n, t in ex.index]
ex.index = ex.index.set_levels([MEASURES[n][0] for n in ex.index.levels[0]], level=0, verify_integrity=False)
print("estimates whose JOINT band excludes zero (valid for all 36 estimates at once), version with the carrier speed:")
ex[["runs back: mean", "tau", "joint_low", "joint_high", "low", "high"]].round(2)"""))
cells.append(md("""### 7.3 Added after the results: is the teammates' difference already there at time zero?
*Not in the plan.* The difference in teammates behind the ball is largest at 0.5–1 s, i.e. almost immediately. If it is produced by the defender's choice it should be close to zero at time zero, when the choice has not had any effect yet (the group is decided in the first 0.4 s). Same model, same bootstrap, at 0, 0.5 and 1 s."""))
cells.append(code("""BEHIND = {"behind": MEASURES["behind"]}
pre = {v: summarise(*run(C, covs, measures=BEHIND, times=(0.0, 0.5, 1.0)))[0] for v, covs in VERSIONS.items()}
pd.DataFrame({v: [f"{r.tau:+.2f} ({r.low:+.2f} … {r.high:+.2f})" for _, r in p.iterrows()] for v, p in pre.items()},
             index=["0 s (start)", "0.5 s", "1 s"]).rename_axis("teammates behind the ball, facing − runs back")"""))
cells.append(md("""**Reading.**
- **The reading rule of the plan is not met.** At 3 s no measure excludes zero with the joint band (critical value 3.17 instead of 1.96: the band must hold for 34 estimates at once). Profile: 3 of the 5 measures with an expected direction go that way at 3 s (the metres by a negligible −0.03 m, teammates behind the ball, double-team); beaten and line broken go the other way.
- **Double-team on the carrier: the clearest difference.** From 1.5 s on, when the first defender delays, a teammate reaches the same carrier in about **15 percentage points more** duels (at 2 s: 25% of the runs-back duels, about 40% of the facing ones in the same context). It is almost zero at 0.5 s and builds up during the duel, so it is not there from the start. It survives the joint band at 1.5, 2 and 2.5 s and just misses it at 3 s (from −0.6 to +28.4). It barely changes without the carrier speed (+14.9 at 3 s), unlike the metres of notebook 04.
- **Teammates behind the ball: not a result of the duel.** The joint band excludes zero at 0.5 and 1 s (about +0.4 teammates), but section 7.3 shows that the difference is **already there at time zero** (+0.35), before the choice can have any effect, and it shrinks afterwards (+0.25 at 3 s). It describes the situations in which defenders delay (with more teammates behind the ball), not something delaying produces.
- **Line broken: a possible cost.** At 3 s line-breaking passes are about 7 percentage points more frequent when the defender delays (5% of the runs-back duels; pointwise interval +1.9 … +12.7), the opposite of what delaying is meant to do. It does not survive the joint band (−1.6 … +16.0): a signal, not a result.
- **Metres, beaten, ball recovered**: no difference, with intervals around zero."""))

cells.append(md("""## 8. Controls (decided in the plan)
All at 3 s, version with the carrier speed, pointwise 95% intervals from the same kind of bootstrap:
1. **common support**: without the episodes with propensity score outside [0.1, 0.9] (as in notebook 04);
2. **teammates behind the ball, only those detected by the camera** (with the same count at −1 s as control);
3. **double-team with any engagement** by a teammate (the first version);
4. **profile of teammates behind the ball up to 5 s** (descriptive)."""))
cells.append(code("""Z = C.copy()
for c in X_PRE:
    Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
Mz, _ = stats.design(Z, X_PRE, ["match_id"])
C["e"] = stats.predict_logit(stats.logit(Z.D, Mz), Mz)
cs = C[(C.e >= 0.1) & (C.e <= 0.9)]
tab_cs, _ = summarise(*run(cs, X_PRE, times=(3.0,)))
EXTRA = {"behind_seen": ("teammates behind the ball, detected only", "teammates", +1, ["behind_seen_-1"], lambda d, t: d[f"behind_seen_{t:g}"]),
         "double_any": ("double-team, any engagement", "pp", +1, ["engaged_at_start"], lambda d, t: 100.0 * (d.t_double_any <= t))}
tab_x, _ = summarise(*run(C, X_PRE, measures=EXTRA, times=(3.0,)))
rows = []
for name, (label, *_rest) in MEASURES.items():
    r, q = main.loc[(name, 3.0)], tab_cs.loc[(name, 3.0)]
    rows.append({"measure (by 3 s)": label, "main": f"{r.tau:+.2f} ({r.low:+.2f} … {r.high:+.2f})",
                 f"common support ({int(cs.D.sum())} facing, {int((1 - cs.D).sum())} runs back)": f"{q.tau:+.2f} ({q.low:+.2f} … {q.high:+.2f})"})
display(pd.DataFrame(rows).set_index("measure (by 3 s)"))
for name, (label, *_rest) in EXTRA.items():
    q = tab_x.loc[(name, 3.0)]
    print(f"{label}: {q.tau:+.2f} ({q.low:+.2f} … {q.high:+.2f})")"""))
cells.append(code("""R5 = pd.concat([duel.duel_record(m, E[E.match_id == m], horizon_s=5.0, times=(1.0, 2.0, 3.0, 4.0, 5.0)) for m in P], ignore_index=True)
C5 = C[["key", "match_id", "poss", "D", "behind_-1"] + X_PRE].merge(R5[["key"] + [f"behind_{t}" for t in (1, 2, 3, 4, 5)]], on="key")
prof = {v: summarise(*run(C5, covs, measures=BEHIND, times=(1.0, 2.0, 3.0, 4.0, 5.0)))[0] for v, covs in VERSIONS.items()}
pd.DataFrame({v: [f"{r.tau:+.2f} ({r.low:+.2f} … {r.high:+.2f})" for _, r in p.iterrows()] for v, p in prof.items()},
             index=[f"{t:g} s" for t in (1, 2, 3, 4, 5)]).rename_axis("teammates behind the ball, facing − runs back")"""))
cells.append(md("""**Reading of the controls.**
- **Common support**: every estimate stays where it was (double-team +13.2, line broken +7.5, metres +0.1).
- **Double-team with any engagement** (the first version): +15.2 percentage points (+6.0 … +24.3), the same as on the carrier: the choice of section 6 does not drive the result.
- **Teammates behind the ball, detected only**: +0.07 at 3 s. Counting only the teammates seen by the camera, the small difference at 3 s disappears.
- **Profile up to 5 s**: the teammates' difference fades over time (+0.45 at 1 s, +0.25 at 3 s, about +0.1 at 4–5 s), consistent with a difference that exists at the start and fades, not with teammates getting back thanks to the delay."""))
cells.append(md("""## 9. Conclusion
Following the reading rule of the plan, **the picture is not favourable to delaying**: at 3 s no measure excludes zero with the joint band, and we do not speak of an effect of delaying on the duel as a whole.

Within the picture, **one difference holds even with the joint correction**: when the first defender delays, **a teammate double-teams the same carrier more often**, about 15 percentage points more between 1.5 and 2.5 s (at 2 s from about 25% to about 40% of duels). It builds up during the duel and does not depend on the carrier speed, on the common support or on how the double-team is defined; it also survives the placebo and the grid of 1,215 combinations of thresholds (section 12, about +10 points over all the choices) and the control for the nearest teammate's distance and closing speed (section 13). The difference in teammates behind the ball is already there at the start and is not counted as an effect of the delay. On the attack's side the only signal goes the other way: more line-breaking passes (+7 points in the main specification), not robust to the joint correction; the placebo and the grid (section 14) confirm its sign but put its typical size within 3 s at about +5 points.

In football terms the tentative reading is a **trade-off**: delaying does not take metres away, but it gives a teammate time to reach the carrier; the carrier then gets rid of the ball sooner (section 10), more often with a pass that breaks a line (section 11, not robust to the joint correction). It is an association in two matches, not a cause.

**Open questions:** does the carrier keep the ball longer when the defender delays (which would link the double-team and the line-breaking passes)? Section 10, added after these results, answers **no**: from 2 s on he releases it sooner. Section 11 looks at how he releases it."""))

cells.append(md("""## 10. Added after the results: does the carrier keep the ball longer?
*Not in the first plan: suggested by section 9 and written in the plan (part two, "Added after the results") before computing it. Exploratory, reported whatever it gives.*

If the delaying defender **holds the carrier up**, the carrier should keep the ball longer. That would give a teammate time to arrive (the double-team) and could also give the carrier time to find a pass through the lines.

**Measure**: the time from the start of the episode to the end of the first carrier's possession, exactly the duel duration of notebook 04 § 2 (used to fix H). Two forms: the share of duels in which the carrier **still has the ball** at each instant, and the **time on the ball within the first 3 s** (mean of the time capped at 3 s). Same model and bootstrap as section 7, joint band over the six instants of the curve. Expected direction if delaying holds the carrier up: higher."""))
cells.append(code("""h = R.t_hold
print(f"check without groups (all {len(R)} episodes): median {h.median():.2f} s, 75th percentile {h.quantile(0.75):.2f} s (notebook 04 § 2: 1.88 and 3.08)")
HOLD = {"hold": ("carrier still on the ball", "pp", +1, [], lambda d, t: 100.0 * (d.t_hold > t))}
CAP = {"cap": ("time on the ball within 3 s", "s", +1, [], lambda d, t: np.minimum(d.t_hold, t))}
SH = {v: summarise(*run(C, covs, measures=HOLD)) for v, covs in VERSIONS.items()}
SC3 = {v: summarise(*run(C, covs, measures=CAP, times=(3.0,)))[0] for v, covs in VERSIONS.items()}
hm, c_hold = SH["with carrier speed"]
ha = SH["without carrier speed"][0]
f0, f1 = C[C.D == 0], C[C.D == 1]
rows = []
for t in TT:
    r, a = hm.loc[("hold", t)], ha.loc[("hold", t)]
    rows.append({"instant": f"{t:g} s", "runs back: still on the ball": f"{100 * (f0.t_hold > t).mean():.0f}%",
                 "facing: still on the ball": f"{100 * (f1.t_hold > t).mean():.0f}%",
                 "facing − runs back (pp)": round(r.tau, 1), "pointwise 95%": f"{r.low:+.1f} … {r.high:+.1f}",
                 "joint 95%": f"{r.joint_low:+.1f} … {r.joint_high:+.1f}", "without carrier speed": f"{a.tau:+.1f} ({a.low:+.1f} … {a.high:+.1f})"})
r, a = SC3["with carrier speed"].loc[("cap", 3.0)], SC3["without carrier speed"].loc[("cap", 3.0)]
rows.append({"instant": "time on the ball within 3 s (s)", "runs back: still on the ball": f"{np.minimum(f0.t_hold, 3).mean():.2f} s",
             "facing: still on the ball": f"{np.minimum(f1.t_hold, 3).mean():.2f} s", "facing − runs back (pp)": round(r.tau, 2),
             "pointwise 95%": f"{r.low:+.2f} … {r.high:+.2f}", "joint 95%": "", "without carrier speed": f"{a.tau:+.2f} ({a.low:+.2f} … {a.high:+.2f})"})
print(f"joint critical value over the six instants: {c_hold:.2f}")
pd.DataFrame(rows).set_index("instant")"""))
cells.append(code("""fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2), layout="constrained")
ax = axs[0]
grid = np.r_[0.0, TT]
for g, col, lab in [(0, viz.GRAY, "runs back"), (1, viz.RED, "facing (delays)")]:
    s = C[C.D == g].t_hold
    ax.plot(grid, [100 * (s > t).mean() for t in grid], color=col, lw=2.2, marker="o", ms=4, label=lab)
ax.set(xlabel="seconds from the start of the episode", ylabel="% of duels", ylim=(0, 102),
       title="the first carrier still has the ball (raw shares)")
ax.legend(fontsize=8)
ax = axs[1]
t = np.array(TT)
m, a = hm.loc["hold"], ha.loc["hold"]
ax.axhspan(-5, 5, color="#eeeeee", zorder=0)
ax.axhline(0, color=viz.INK, lw=0.8)
ax.fill_between(t, m.joint_low, m.joint_high, color=viz.RED, alpha=0.18, lw=0)
ax.vlines(t, m.low, m.high, color=viz.RED, lw=1.2)
ax.plot(t, m.tau, color=viz.RED, lw=2.2, marker="o", ms=4, label="with carrier speed")
ax.plot(t, a.tau, color=viz.GRAY, lw=1.4, ls="--", marker="o", ms=3, label="without carrier speed")
ax.set(xlabel="seconds from the start of the episode", ylabel="percentage points",
       title="facing − runs back in the same context (shaded: joint band)")
ax.legend(fontsize=8, loc="upper left")
plt.show()"""))
cells.append(md("""**Reading.** The idea is **not confirmed: the data point the other way.**
- Until 1.5 s carriers behave the same in the two kinds of duel (about 59% still have the ball at 1.5 s in both). The +3 points at 0.5 s (96% against 99%) is a small early difference.
- From 2 s on, when the defender delays, the carrier has **already released the ball more often**: at 3 s 19% still have it, against 28% when the defender runs back (−10.7 points in the same context; joint band over the six instants of this curve −20.8 … −0.6). Without the carrier speed it is the same (−9.8).
- Over the whole 3 s the time on the ball is the same (−0.10 s, from −0.26 to +0.07).

So the delaying defender does **not** hold the carrier up for longer. The order in time is different: the teammate reaches the carrier between 1 and 1.5 s (section 7), and **afterwards** the carrier gets rid of the ball sooner. This is consistent with a double-team that forces the carrier to release the ball, not with a carrier who has more time. Whether that release is the line-breaking pass of section 7 is not shown here. The next question, not computed, is how the carrier's possession ends in the two kinds of duel."""))

cells.append(md("""## 11. Added after the results: how does the carrier's possession end?
*Suggested by section 10 and written in the plan before computing it. Exploratory, reported whatever it gives.* If the carrier facing a delaying defender gets rid of the ball sooner, **how** does he get rid of it? A lost ball would make the double-team a gain for the defence; a pass through the lines would make it a hole.

**Measure** (`duel.release`, tested): how the first carrier's possession ends **within 3 s**, in six categories that sum to 100%: still on the ball; completed pass that breaks at least one line; other completed pass; unsuccessful pass (including offside); possession lost; other (shot, clearance, foul suffered, not given). Each category is a yes/no measure with the same model and bootstrap as section 7; the six differences sum to zero and show where the −10.7 points of "still on the ball" go. Joint band over the six categories. No expected direction: it is a decomposition."""))
cells.append(code("""print("check without groups (all episodes):", (100 * R.release.value_counts(normalize=True)).round(1).to_dict())
REL = {c: (c, "pp", 0, [], (lambda c: lambda d, t: 100.0 * (d.release == c))(c)) for c in duel.RELEASES}
SR = {v: summarise(*run(C, covs, measures=REL, times=(3.0,))) for v, covs in VERSIONS.items()}
rm, c_rel = SR["with carrier speed"]
ra = SR["without carrier speed"][0]
rows = []
for c in duel.RELEASES:
    r, a = rm.loc[(c, 3.0)], ra.loc[(c, 3.0)]
    rows.append({"how the carrier's possession ends (by 3 s)": c, "runs back": f"{100 * (f0.release == c).mean():.1f}%",
                 "facing": f"{100 * (f1.release == c).mean():.1f}%", "facing − runs back (pp)": round(r.tau, 1),
                 "pointwise 95%": f"{r.low:+.1f} … {r.high:+.1f}", "joint 95%": f"{r.joint_low:+.1f} … {r.joint_high:+.1f}",
                 "without carrier speed": f"{a.tau:+.1f} ({a.low:+.1f} … {a.high:+.1f})"})
print(f"joint critical value over the six categories: {c_rel:.2f} · sum of the six differences: {rm.tau.sum():+.2f} pp")
pd.DataFrame(rows).set_index("how the carrier's possession ends (by 3 s)")"""))
cells.append(code("""fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained", gridspec_kw={"width_ratios": (1.25, 1)})
ax = axs[0]
cols = ["#d9d8d0", viz.RED, viz.BLUE, "#9bbbe6", viz.INK, viz.GRAY]
for y, (g, lab) in enumerate([(0, "runs back"), (1, "facing (delays)")]):
    left = 0
    for c, col in zip(duel.RELEASES, cols):
        w = 100 * (C[C.D == g].release == c).mean()
        ax.barh(y, w, left=left, color=col, height=0.55, label=c if y == 0 else None)
        if w > 4:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=8, color="white" if col in (viz.INK, viz.BLUE, viz.RED) else viz.INK)
        left += w
ax.set_yticks([0, 1], ["runs back", "facing (delays)"])
ax.set(xlim=(0, 100), xlabel="% of duels (raw)", title="how the first carrier's possession ends within 3 s")
ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
ax = axs[1]
y = np.arange(len(duel.RELEASES))[::-1]
r = rm.xs(3.0, level="t").loc[list(duel.RELEASES)]
a = ra.xs(3.0, level="t").loc[list(duel.RELEASES)]
ax.axvspan(-5, 5, color="#eeeeee", zorder=0); ax.axvline(0, color=viz.INK, lw=0.8)
ax.hlines(y, r.joint_low, r.joint_high, color=viz.RED, alpha=0.3, lw=7)
ax.hlines(y, r.low, r.high, color=viz.RED, lw=1.5)
ax.scatter(r.tau, y, color=viz.RED, s=40, zorder=3, label="with carrier speed")
ax.scatter(a.tau, y - 0.18, color=viz.GRAY, s=22, marker="D", zorder=3, label="without carrier speed")
ax.set_yticks(y, list(duel.RELEASES), fontsize=8.5)
ax.set(xlabel="facing − runs back, percentage points (thick: joint band)", title="difference in the same context")
ax.legend(fontsize=7.5, loc="lower right")
plt.show()"""))
cells.append(md("""### The double-team and how the possession ends (all episodes together, descriptive)
How the carrier's possession ends when a teammate double-teamed him **before** he released the ball, against when not. **No groups and no model.** One caution: a carrier who keeps the ball longer has more time to be double-teamed, so the double-teamed ones are, by construction, more often still on the ball."""))
cells.append(code("""dt = (R.t_double.notna() & (R.t_double < R.t_hold)).map({True: "double-teamed before releasing", False: "not double-teamed"})
tab = pd.crosstab(dt, R.release)[list(duel.RELEASES)]
display((100 * tab.div(tab.sum(axis=1), axis=0)).round(1).assign(duels=tab.sum(axis=1)))"""))
cells.append(md("""**Reading.**
- **Where the earlier release goes.** Of the −10.7 points of "still on the ball", **+6.6 go to line-breaking passes played by the carrier himself** (5.3% of the runs-back duels, 10.8% of the facing ones), +3.8 to other completed passes, +1.2 to unsuccessful passes and +1.9 to other endings, while **possession lost goes down** (−2.8). The six differences sum to zero, as they must.
- **How solid.** The line-breaking pass excludes zero with the pointwise interval (+1.2 … +12.1) and just misses the joint band over the six categories (−0.6 … +13.7); without the carrier speed it is the same (+6.1). It is the same signal as "line broken" in section 7 (+7.2 points over the whole chain): most of it is the carrier's own pass.
- **So the defence does not win the ball.** When the defender delays, the carrier is not dispossessed more often: if anything less (−2.8, not significant). What changes is that he releases the ball sooner and more often **through the lines**.
- **The double-team and the line-breaking pass cannot be linked with these data.** In the descriptive table the double-teamed carriers break lines *less* often (3.8% against 8.1%), but this is mechanical: a carrier who passes through the lines early has no time to be double-teamed, and one who keeps the ball has more time to be. Whether the line-breaking passes of the facing duels come after a double-team, or in different duels, remains open.

**Where the picture stands.** When the first defender delays instead of running back, in the same context: the attack does not gain fewer metres; a teammate reaches the carrier more often (robust to the joint correction); the carrier gets rid of the ball sooner (robust at 3 s, by a small margin), and more often with a pass that breaks a line (not robust to the joint correction). In football terms delaying looks like a **trade-off between help and space**: it brings a second defender onto the ball, but it does not stop the ball going through the lines. Exploratory analyses (sections 10–11) in two matches, associations, not causes."""))

cells.append(md("""## 12. Added after the results: placebo and grid on the double-team
*A check of a result already seen, written in the plan before computing it.* The double-team on the carrier is the only difference robust to the joint correction. Here it faces the same tests the metres faced in notebook 04 (§ 11–12), with the same reading rules.

- **Placebo**: the facing / runs back labels are shuffled 1,000 times **within the cells** of notebook 03 (distance × carrier speed × zone, context at −1 s) and the main estimate (H = 3 s, +13.9 points) is redone. If the difference were produced by the procedure or by the composition of the cells, the shuffled estimates would look like the true one.
- **Grid**: the same 1,215 combinations of thresholds and horizons as notebook 04 § 12, each with its own episodes and a standard error clustered by possession; and 200 placebo curves to see how many combinations come out significant by chance.
- **Reading rule**: robust to the choices if at least **80%** of the combinations have the same sign **and** the share of significant combinations is above the **95th percentile** of the placebo curves."""))
cells.append(code("""def cell_of(df, s="_pre"):
    return (pd.cut(df["dist_m" + s], [-np.inf, 5, 8, np.inf]).astype(str) + "|"
            + pd.cut(df["c_speed_to_goal" + s], [-np.inf, 1.5, 3.5, np.inf]).astype(str) + "|"
            + pd.cut(df["c_dist_to_goal_m" + s], [-np.inf, 35, 60, np.inf]).astype(str))
Cp = C.assign(cell=cell_of(C)).reset_index(drop=True)
Xd = design(Cp, X_PRE + ["engaged_at_start"])
yd = 100.0 * (Cp.t_double <= 3.0).to_numpy(float)[:, None]
tau_true = float(taus(Xd, yd)[0])
rng = np.random.default_rng(2027)
cell_rows = list(Cp.groupby("cell").indices.values())
plac = np.empty(1000)
Xp = Xd.copy()
for b in range(1000):
    Dp = Cp.D.to_numpy(float).copy()
    for r in cell_rows:
        Dp[r] = rng.permutation(Dp[r])
    Xp[:, 1] = Dp
    plac[b] = taus(Xp, yd)[0]
print(f"true estimate (H = 3 s): {tau_true:+.2f} pp (section 7: {main.loc[('double', 3.0), 'tau']:+.2f})")
print(f"placebo: mean {plac.mean():+.2f} pp, standard deviation {plac.std():.2f}, 95% between {np.percentile(plac, 2.5):+.2f} and {np.percentile(plac, 97.5):+.2f}")
print(f"placebo estimates at least as far from zero as the true one: {np.sum(np.abs(plac) >= abs(tau_true))} of 1,000")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.hist(plac, bins=40, color=viz.GRAY)
ax.axvline(tau_true, color=viz.RED, lw=2.2, label=f"true estimate ({tau_true:+.1f} pp)")
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="double-team difference with shuffled labels (pp)", ylabel="replications", title="placebo: 1,000 shuffles within cells")
ax.legend(fontsize=8)
plt.show()"""))
cells.append(code("""import itertools
t0 = time.time()
GRID = list(itertools.product([(45.0, 135.0), (60.0, 120.0), (75.0, 105.0)], [5, 10, 15], [1.0, 1.5, 2.0],
                              [45.0, 60.0, 75.0], [10.0, 15.0, 20.0]))
HS = [1.0, 1.5, 2.0, 2.5, 3.0]
SETS, rows = [], {}
keep = ["key", "match_id", "possession_id", "period", "start", "carrier_id", "carrier_team", "defender_id", "team_id", "c_accel"]
for g in GRID:
    (side, back), w, sp_, ang, dist = g
    e = pd.concat([retreat.episodes(m, side=side, back=back, window=w, min_speed=sp_, max_angle=ang, max_dist=dist) for m in P])
    e = e[e.group != "unknown"]
    SETS.append((g, e.key.to_numpy(), (e.group == "facing").to_numpy(float)))
    for r in e[keep].itertuples(index=False):
        rows.setdefault(r.key, r)
U = pd.DataFrame(list(rows.values()))
U = U.merge(pd.concat([retreat.context_at(m, U[U.match_id == m]) for m in P]), on="key")       # context at −1 s
RU = pd.concat([duel.duel_record(m, U[U.match_id == m]) for m in P], ignore_index=True)
U = U.merge(RU[["key", "t_double", "engaged_at_start", "t_line"]], on="key")
U["engaged_at_start"] = U.engaged_at_start.astype(float)
U["poss"] = U.match_id.astype(str) + ":" + U.possession_id.astype(str)
U["cell"] = cell_of(U, "")
row_u = {k: i for i, k in enumerate(U.key)}
COV = ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind", "c_accel", "engaged_at_start"]
out, PREP = [], []
for g, keys, d in SETS:
    sub = U.iloc[[row_u[k] for k in keys]]
    X, _ = stats.design(sub, COV, ["match_id"])
    Y = np.column_stack([100.0 * (sub.t_double <= h).to_numpy(float) for h in HS])
    for j, h in enumerate(HS):
        tau, se = stats.ols_cluster(Y[:, j], d, X, sub.poss.to_numpy())
        out.append({"thresholds": f"{g[0][0]:.0f}/{g[0][1]:.0f}", "window (s)": g[1] / 25, "speed": g[2], "angle": g[3],
                    "distance": g[4], "H": h, "tau": tau, "se": se, "facing": int(d.sum()), "runs back": int((1 - d).sum())})
    PREP.append((X, sub, Y, d))
SC = pd.DataFrame(out)
SC["low"], SC["high"] = SC.tau - 1.96 * SC.se, SC.tau + 1.96 * SC.se
SC["significant"] = (SC.low > 0) | (SC.high < 0)
SC["main"] = ((SC.thresholds == "60/120") & np.isclose(SC["window (s)"], 0.4) & (SC.speed == 1.5)
              & (SC.angle == 60) & (SC.distance == 15) & (SC.H == 3.0))
mainrow = SC[SC["main"]].iloc[0]
share_pos, share_sig = (SC.tau > 0).mean(), SC.significant.mean()
print(f"{len(SC)} combinations · distinct episodes: {len(U)} · {time.time() - t0:.0f} s")
print(f"main specification in the curve: {mainrow.tau:+.2f} pp, clustered CI {mainrow.low:+.2f} … {mainrow.high:+.2f} · "
      f"combinations with an estimate at least as large: {(SC.tau >= mainrow.tau).mean():.0%}")
print(f"combinations with fewer than 30 in a group: {((SC.facing < 30) | (SC['runs back'] < 30)).sum()}")
print(f"positive estimates: {share_pos:.0%} · median {SC.tau.median():+.1f} pp (5th–95th percentile {SC.tau.quantile(0.05):+.1f} … {SC.tau.quantile(0.95):+.1f})")
print(f"significant combinations: {SC.significant.sum()} of {len(SC)} ({share_sig:.1%}): positive {(SC.significant & (SC.tau > 0)).sum()}, negative {(SC.significant & (SC.tau < 0)).sum()}")"""))
cells.append(code("""rng = np.random.default_rng(2028)
FAST = []
for X, sub, Y, d in PREP:
    with np.errstate(all="ignore"):           # spurious numpy warnings on macOS (see bodystates/stats.py)
        Pinv = np.linalg.pinv(X)
        Yt = Y - X @ (Pinv @ Y)
    cells_ = pd.factorize(sub.cell)[0]
    groups = [np.flatnonzero(cells_ == c) for c in range(cells_.max() + 1)]
    codes = pd.factorize(sub.poss)[0]
    G, n, k = codes.max() + 1, len(sub), np.linalg.matrix_rank(X) + 1
    FAST.append((X, Pinv, Yt, groups, codes, G, G / (G - 1) * (n - 1) / (n - k), d))
B = 200
plac_sig, plac_pos = np.empty(B), np.empty(B)
t0 = time.time()
for b in range(B):
    nsig = npos = 0
    for X, Pinv, Yt, groups, codes, G, corr, d in FAST:
        dp = d.copy()
        for gi in groups:
            dp[gi] = rng.permutation(dp[gi])
        with np.errstate(all="ignore"):
            dt = dp - X @ (Pinv @ dp)
            den = dt @ dt
            tt = (dt @ Yt) / den
            E_ = Yt - np.outer(dt, tt)
        Sg = np.vstack([np.bincount(codes, weights=dt * E_[:, j], minlength=G) for j in range(Yt.shape[1])])
        ses = np.sqrt(corr * (Sg ** 2).sum(axis=1)) / den
        nsig += int(np.sum(np.abs(tt / ses) > 1.96)); npos += int(np.sum(tt > 0))
    plac_sig[b], plac_pos[b] = nsig / len(SC), npos / len(SC)
p95 = np.percentile(plac_sig, 95)
print(f"placebo ({B} curves, {time.time() - t0:.0f} s): significant by chance on average {plac_sig.mean():.1%}, 95th percentile {p95:.1%} · positive on average {plac_pos.mean():.0%}")
print(f"true curve: significant {share_sig:.1%} → {'above' if share_sig > p95 else 'not above'} the 95th percentile of chance; "
      f"same sign: {max(share_pos, 1 - share_pos):.0%} ({'at least' if max(share_pos, 1 - share_pos) >= 0.8 else 'less than'} 80%)")
print(f"placebo curves with at least as many significant combinations as the true one: {np.mean(plac_sig >= share_sig):.0%}")"""))
cells.append(code("""SCs = SC.sort_values("tau").reset_index(drop=True)
x = np.arange(len(SCs))
fig = plt.figure(figsize=(15, 10), layout="constrained")
gsp = fig.add_gridspec(2, 2, height_ratios=(1, 1.5), width_ratios=(5, 1))
ax = fig.add_subplot(gsp[0, 0])
colors = np.where(SCs.significant, viz.RED, viz.GRAY)
ax.axhspan(-5, 5, color="#eeeeee", zorder=0)
ax.vlines(x, SCs.low, SCs.high, color=colors, lw=0.5, alpha=0.35)
ax.scatter(x, SCs.tau, c=colors, s=5, zorder=3)
mi = SCs.index[SCs["main"]][0]
ax.scatter([mi], [SCs.tau[mi]], s=90, color=viz.INK, marker="D", zorder=5, label="main specification")
ax.axhline(0, color=viz.INK, lw=0.8)
ax.set(ylabel="double-team on the carrier,\\nfacing − runs back (pp)", xlim=(-8, len(SCs) + 8), xticks=[],
       title="1,215 sorted estimates (orange = interval excluding zero; grey band = ±5 pp)")
ax.title.set_size(10); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax2 = fig.add_subplot(gsp[1, 0], sharex=ax)
dims = [("thresholds", ["45/135", "60/120", "75/105"]), ("window (s)", [0.2, 0.4, 0.6]), ("speed", [1.0, 1.5, 2.0]),
        ("angle", [45.0, 60.0, 75.0]), ("distance", [10.0, 15.0, 20.0]), ("H", [1.0, 1.5, 2.0, 2.5, 3.0])]
MAINV = {"thresholds": "60/120", "window (s)": 0.4, "speed": 1.5, "angle": 60.0, "distance": 15.0, "H": 3.0}
yrow, yt, yl = 0, [], []
for dim, levels in dims:
    for lv in levels:
        sel = (SCs[dim] == lv).to_numpy() if dim == "thresholds" else np.isclose(SCs[dim].astype(float), float(lv))
        ax2.scatter(x[sel], np.full(sel.sum(), yrow), s=3, marker="|", color=viz.RED if lv == MAINV[dim] else viz.INK)
        yt.append(yrow); yl.append(f"{dim} = {lv}")
        yrow -= 1
    yrow -= 0.7
ax2.set_yticks(yt, yl, fontsize=7)
ax2.set_xlabel("the combinations, from the lowest to the highest estimate (in orange the values of the main specification)")
ax3 = fig.add_subplot(gsp[:, 1])
ax3.hist(100 * plac_sig, bins=20, color=viz.GRAY, orientation="horizontal")
ax3.axhline(100 * p95, color=viz.INK, ls="--", lw=1, label="95th percentile of chance")
ax3.axhline(100 * share_sig, color=viz.RED, lw=2.5, label="true curve")
ax3.set(ylabel="% of significant combinations", xlabel="placebo curves", title="how many are significant by chance")
ax3.title.set_size(10); ax3.legend(frameon=False, fontsize=8)
plt.show()
med = pd.concat({dim: SC.groupby(dim).tau.median() for dim, _ in dims}).round(1).rename("median estimate (pp)")
display(med.to_frame().T)
sig = SC[SC.significant]
print("significant combinations by choice:")
for dim, _ in dims:
    print(f"  {dim}: {sig.groupby(dim).size().to_dict()}")"""))
cells.append(md("""**Reading.**
- **Placebo**: with shuffled labels the estimates average +1.4 points (95% between −7.4 and +9.7); **none of the 1,000** is as far from zero as the true one (+13.9). The procedure has a slight upward offset (about one point), small compared with the difference.
- **Grid**: **all 1,215 combinations are positive** (median +9.5 points, 90% between +3.9 and +20.0) and 722 (59%) are significant, against 5.6% on average and 7.9% at the 95th percentile of the placebo curves: no placebo curve comes close. **Reading rule: robust to the choices** (100% with the same sign; significant combinations far above chance). For comparison, the metres in notebook 04 had 31% of the estimates with the other sign and fewer significant combinations than chance.
- **How large**: the main specification (+13.9) is in the upper part of the curve (only 22% of the combinations give at least as much); the typical value over all the choices is **about +10 points**, and that is the number to quote.
- **Where it is weaker**: with the loosest body thresholds (45°/135°, median +6.5) and the shortest window (0.2 s, +7.3), i.e. when "facing the play" is defined most loosely; it is larger with the stricter thresholds (60°/120°: +11.4; 75°/105°: +12.0). The clearer the posture, the larger the difference. That is what one expects if the posture matters, but in two matches it is a description, not a proof."""))

cells.append(md("""## 13. Added after the results: is the help already on its way?
*A threat to the double-team result, noticed after it and written in the plan before computing this check.* A teammate is **already** engaging the carrier at the start in 43.9% of the facing duels against 26.5% of the runs-back ones. Defenders may delay **because** they see help coming, and then the double-team would not be produced by delaying. The model of section 7 removes the teammates already engaging, not those still **arriving**.

**Two new controls**, for the first defender's teammate **nearest to the carrier** (outfield, the first defender excluded), at −1 s: his **distance** from the carrier and his **closing speed** (how fast that distance shrank over the previous 0.4 s; positive = approaching). As a check, the same two measured at time zero, the latest moment before the group is decided (they may already contain part of the teammates' reaction). Code: `duel.nearest_mate`.

**Reading rule (plan)**: the double-team difference survives if, with the controls at −1 s, the estimate at 3 s stays positive with its pointwise interval excluding zero **and** the joint band still excludes zero at least at one instant between 1.5 and 3 s."""))
cells.append(code("""NM = {}
for off, lab in [(-25, "_m1"), (0, "_0")]:
    N = pd.concat([duel.nearest_mate(m, K[K.match_id == m], offset=off) for m in P], ignore_index=True)
    NM[lab] = N.drop(columns="mate_id").rename(columns={"mate_dist": "mate_dist" + lab, "mate_closing": "mate_closing" + lab})
C2 = C.merge(NM["_m1"], on="key").merge(NM["_0"], on="key")
g1, g0 = C2[C2.D == 1], C2[C2.D == 0]
LAB2 = {"mate_dist_m1": "nearest teammate: distance from the carrier at −1 s (m)",
        "mate_closing_m1": "nearest teammate: closing speed at −1 s (m/s)",
        "mate_dist_0": "nearest teammate: distance at time zero (m)",
        "mate_closing_0": "nearest teammate: closing speed at time zero (m/s)",
        "engaged_at_start": "a teammate already engaging the carrier at the start (share)"}
print(f"episodes: {len(C2)} · missing: {int(C2[list(LAB2)].isna().sum().sum())}")
pd.DataFrame({"facing (mean)": [g1[c].mean() for c in LAB2], "runs back (mean)": [g0[c].mean() for c in LAB2],
              "SMD": [stats.smd(g1[c], g0[c]) for c in LAB2]}, index=list(LAB2.values())).round(2)"""))
cells.append(code("""DBL = {"double": MEASURES["double"]}
MODELS = {"model of section 7": [], "+ nearest teammate at −1 s": ["mate_dist_m1", "mate_closing_m1"],
          "+ nearest teammate at 0 s (check)": ["mate_dist_0", "mate_closing_0"]}
NMR = {(name, v): summarise(*run(C2, covs + extra, measures=DBL)) for name, extra in MODELS.items() for v, covs in VERSIONS.items()}
rows = []
for name in MODELS:
    tab, c = NMR[(name, "with carrier speed")]
    tab = tab.loc["double"]
    a = NMR[(name, "without carrier speed")][0].loc["double"]
    joint = [f"{t:g}" for t, r in tab.iterrows() if r.joint_low > 0 or r.joint_high < 0]
    rows.append({"model": name, "at 2 s": f"{tab.loc[2.0].tau:+.1f} ({tab.loc[2.0].low:+.1f} … {tab.loc[2.0].high:+.1f})",
                 "at 3 s": f"{tab.loc[3.0].tau:+.1f} ({tab.loc[3.0].low:+.1f} … {tab.loc[3.0].high:+.1f})",
                 "joint band excludes zero at (s)": ", ".join(joint) or "none",
                 "at 3 s, without carrier speed": f"{a.loc[3.0].tau:+.1f} ({a.loc[3.0].low:+.1f} … {a.loc[3.0].high:+.1f})"})
display(pd.DataFrame(rows).set_index("model"))
t1 = NMR[("+ nearest teammate at −1 s", "with carrier speed")][0].loc["double"]
ok = (t1.loc[3.0].tau > 0) and (t1.loc[3.0].low > 0) and any(t1.loc[t].joint_low > 0 for t in (1.5, 2.0, 2.5, 3.0))
print(f"reading rule: the double-team difference {'SURVIVES' if ok else 'does NOT survive'} the nearest teammate at −1 s")
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for (name, col, dx) in [("model of section 7", viz.GRAY, -0.04), ("+ nearest teammate at −1 s", viz.RED, 0.0), ("+ nearest teammate at 0 s (check)", viz.INK, 0.04)]:
    m = NMR[(name, "with carrier speed")][0].loc["double"]
    t = m.index.to_numpy(float) + dx
    ax.vlines(t, m.low, m.high, color=col, lw=1.2)
    ax.plot(t, m.tau, color=col, lw=2, marker="o", ms=4, label=name)
ax.axhspan(-5, 5, color="#eeeeee", zorder=0); ax.axhline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="seconds from the start of the episode", ylabel="facing − runs back (pp)",
       title="double-team on the carrier, with and without the nearest teammate (pointwise 95%)")
ax.legend(fontsize=8, loc="upper left")
plt.show()"""))
cells.append(md("""**Reading.**
- **The concern was justified.** In the facing duels the nearest teammate is closer to the carrier: 7.0 m against 8.7 m at −1 s (SMD −0.35), 5.9 m against 7.9 m at time zero (SMD −0.45). His closing speed is similar (SMD 0.08 and 0.12). Defenders delay more when help is nearer.
- **But it does not explain the double-team.** With the nearest teammate's distance and closing speed at −1 s, the difference at 3 s goes from +13.9 to **+13.5** points (+4.8 … +22.7); measuring them at time zero, the latest moment, to **+11.9** (+3.7 … +20.4). Without the carrier speed: +14.6 and +12.1. The curve keeps its shape: almost zero at 0.5 s, then about +12–14 points from 1.5 s.
- **Reading rule of the plan: the difference survives.** Here the joint band covers only the six instants of the double-team curve, so it is narrower than the band over the 36 estimates of section 7; with it the difference excludes zero from 1.5 to 3 s in all three models.

So help **is** nearer when defenders delay, but with the nearest teammate at the same distance and speed, a teammate still reaches the carrier about 12–14 points more often when the first defender delays. What these two numbers cannot capture (a second teammate arriving, where the teammates are looking, what they intend) remains unmeasured: in two matches it is still an association."""))

cells.append(md("""## 14. Added after the results: placebo and grid on the line-breaking pass
*The other half of the trade-off, written in the plan before computing it.* "Line broken" (section 7: +7.2 points at 3 s, pointwise interval +1.9 … +12.7) did not survive the joint band; most of it is the carrier's own pass (section 11). Here it faces the same placebo and grid as the double-team, with the same reading rule, using the measure of section 7 (any completed pass of the chain that breaks at least one line by H) and its model (context at −1 s, carrier acceleration, match).

*Note written before computing:* the event is rare (7% of duels by 3 s, about 2% by 1 s), so the combinations with short horizons rest on very few events."""))
cells.append(code("""yl = 100.0 * (Cp.t_line <= 3.0).to_numpy(float)[:, None]
Xl = design(Cp, X_PRE)
tau_line = float(taus(Xl, yl)[0])
rng = np.random.default_rng(2027)
plac_line = np.empty(1000)
Xp = Xl.copy()
for b in range(1000):
    Dp = Cp.D.to_numpy(float).copy()
    for r in cell_rows:
        Dp[r] = rng.permutation(Dp[r])
    Xp[:, 1] = Dp
    plac_line[b] = taus(Xp, yl)[0]
print(f"true estimate (H = 3 s): {tau_line:+.2f} pp (section 7: {main.loc[('line', 3.0), 'tau']:+.2f})")
print(f"placebo: mean {plac_line.mean():+.2f} pp, standard deviation {plac_line.std():.2f}, 95% between {np.percentile(plac_line, 2.5):+.2f} and {np.percentile(plac_line, 97.5):+.2f}")
print(f"placebo estimates at least as far from zero as the true one: {np.sum(np.abs(plac_line) >= abs(tau_line))} of 1,000")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.hist(plac_line, bins=40, color=viz.GRAY)
ax.axvline(tau_line, color=viz.RED, lw=2.2, label=f"true estimate ({tau_line:+.1f} pp)")
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="line-broken difference with shuffled labels (pp)", ylabel="replications", title="placebo: 1,000 shuffles within cells")
ax.legend(fontsize=8)
plt.show()"""))
cells.append(code("""def grid_curve(cov, outcome):
    \"\"\"The 1,215 estimates of one yes/no outcome (percentage points), with CR1 by possession.\"\"\"
    out, prep = [], []
    for g, keys, d in SETS:
        sub = U.iloc[[row_u[k] for k in keys]]
        X, _ = stats.design(sub, cov, ["match_id"])
        Y = np.column_stack([100.0 * outcome(sub, h) for h in HS])
        for j, h in enumerate(HS):
            tau, se = stats.ols_cluster(Y[:, j], d, X, sub.poss.to_numpy())
            out.append({"thresholds": f"{g[0][0]:.0f}/{g[0][1]:.0f}", "window (s)": g[1] / 25, "speed": g[2], "angle": g[3],
                        "distance": g[4], "H": h, "tau": tau, "se": se, "facing": int(d.sum()), "runs back": int((1 - d).sum())})
        prep.append((X, sub, Y, d))
    sc = pd.DataFrame(out)
    sc["low"], sc["high"] = sc.tau - 1.96 * sc.se, sc.tau + 1.96 * sc.se
    sc["significant"] = (sc.low > 0) | (sc.high < 0)
    sc["main"] = ((sc.thresholds == "60/120") & np.isclose(sc["window (s)"], 0.4) & (sc.speed == 1.5)
                  & (sc.angle == 60) & (sc.distance == 15) & (sc.H == 3.0))
    return sc, prep

def placebo_curves(prep, n_comb, B=200, seed=2028):
    \"\"\"Share of significant and of positive combinations in B curves with labels shuffled within cells.\"\"\"
    rng = np.random.default_rng(seed)
    fast = []
    for X, sub, Y, d in prep:
        with np.errstate(all="ignore"):
            Pinv = np.linalg.pinv(X)
            Yt = Y - X @ (Pinv @ Y)
        cells_ = pd.factorize(sub.cell)[0]
        groups = [np.flatnonzero(cells_ == c) for c in range(cells_.max() + 1)]
        codes = pd.factorize(sub.poss)[0]
        G, n, k = codes.max() + 1, len(sub), np.linalg.matrix_rank(X) + 1
        fast.append((X, Pinv, Yt, groups, codes, G, G / (G - 1) * (n - 1) / (n - k), d))
    sig, pos = np.empty(B), np.empty(B)
    for b in range(B):
        nsig = npos = 0
        for X, Pinv, Yt, groups, codes, G, corr, d in fast:
            dp = d.copy()
            for gi in groups:
                dp[gi] = rng.permutation(dp[gi])
            with np.errstate(all="ignore"):
                dt = dp - X @ (Pinv @ dp)
                den = dt @ dt
                tt = (dt @ Yt) / den
                E_ = Yt - np.outer(dt, tt)
                Sg = np.vstack([np.bincount(codes, weights=dt * E_[:, j], minlength=G) for j in range(Yt.shape[1])])
                ses = np.sqrt(corr * (Sg ** 2).sum(axis=1)) / den
                nsig += int(np.sum(np.abs(tt / ses) > 1.96)); npos += int(np.sum(tt > 0))
        sig[b], pos[b] = nsig / n_comb, npos / n_comb
    return sig, pos

SL, PREPL = grid_curve(["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind", "c_accel"],
                       lambda d, h: (d.t_line <= h).to_numpy(float))
ml = SL[SL["main"]].iloc[0]
pos_l, sig_l = (SL.tau > 0).mean(), SL.significant.mean()
print(f"{len(SL)} combinations · main specification in the curve: {ml.tau:+.2f} pp, clustered CI {ml.low:+.2f} … {ml.high:+.2f} · "
      f"combinations with an estimate at least as large: {(SL.tau >= ml.tau).mean():.0%}")
print(f"positive estimates: {pos_l:.0%} · median {SL.tau.median():+.1f} pp (5th–95th percentile {SL.tau.quantile(0.05):+.1f} … {SL.tau.quantile(0.95):+.1f})")
print(f"significant combinations: {SL.significant.sum()} of {len(SL)} ({sig_l:.1%}): positive {(SL.significant & (SL.tau > 0)).sum()}, negative {(SL.significant & (SL.tau < 0)).sum()}")
plac_sig_l, plac_pos_l = placebo_curves(PREPL, len(SL))
p95_l = np.percentile(plac_sig_l, 95)
print(f"placebo (200 curves): significant by chance on average {plac_sig_l.mean():.1%}, 95th percentile {p95_l:.1%} · positive on average {plac_pos_l.mean():.0%}")
print(f"true curve: significant {sig_l:.1%} → {'above' if sig_l > p95_l else 'not above'} the 95th percentile of chance; "
      f"same sign: {max(pos_l, 1 - pos_l):.0%} ({'at least' if max(pos_l, 1 - pos_l) >= 0.8 else 'less than'} 80%)")
print(f"placebo curves with at least as many significant combinations as the true one: {np.mean(plac_sig_l >= sig_l):.0%}")
print("median estimate by horizon:", SL.groupby("H").tau.median().round(1).to_dict(),
      "· significant by horizon:", SL[SL.significant].groupby("H").size().to_dict())
print("median estimate by body thresholds:", SL.groupby("thresholds").tau.median().round(1).to_dict())"""))
cells.append(code("""SLs = SL.sort_values("tau").reset_index(drop=True)
x = np.arange(len(SLs))
fig, (ax, ax3) = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained", gridspec_kw={"width_ratios": (5, 1)})
colors = np.where(SLs.significant, viz.RED, viz.GRAY)
ax.axhspan(-5, 5, color="#eeeeee", zorder=0)
ax.vlines(x, SLs.low, SLs.high, color=colors, lw=0.5, alpha=0.35)
ax.scatter(x, SLs.tau, c=colors, s=5, zorder=3)
mi = SLs.index[SLs["main"]][0]
ax.scatter([mi], [SLs.tau[mi]], s=90, color=viz.INK, marker="D", zorder=5, label="main specification")
ax.axhline(0, color=viz.INK, lw=0.8)
ax.set(ylabel="line broken,\\nfacing − runs back (pp)", xlim=(-8, len(SLs) + 8), xticks=[],
       xlabel="the 1,215 combinations, from the lowest to the highest estimate",
       title="line broken: 1,215 sorted estimates (orange = interval excluding zero; grey band = ±5 pp)")
ax.title.set_size(10); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax3.hist(100 * plac_sig_l, bins=20, color=viz.GRAY, orientation="horizontal")
ax3.axhline(100 * p95_l, color=viz.INK, ls="--", lw=1, label="95th percentile of chance")
ax3.axhline(100 * sig_l, color=viz.RED, lw=2.5, label="true curve")
ax3.set(ylabel="% of significant combinations", xlabel="placebo curves", title="significant by chance")
ax3.title.set_size(10); ax3.legend(frameon=False, fontsize=8)
plt.show()"""))
cells.append(md("""**Reading.**
- **Placebo**: with shuffled labels the estimates average +0.5 points (95% between −4.1 and +5.2); only **2 of 1,000** are as far from zero as the true one (+7.2).
- **Grid**: 93% of the combinations are positive and 193 (15.9%) are significant (190 positive, 3 negative), against 5.5% on average and 7.2% at the 95th percentile of the placebo curves; no placebo curve reaches it. **Reading rule: robust to the choices**, in its sign.
- **But smaller than it looked.** The main specification (+7.2) is near the top of the curve: only 6% of the combinations give at least as much. "Line broken" is cumulative (passes **by** H), so short horizons give small differences for a mechanical reason (by 1 s only about 2% of duels have one): the median over all 1,215 combinations (+3.1) mixes 1 s and 3 s. The fair comparison with the main specification is with the 243 combinations that also look at **3 s**: their median is **+4.8 points**. So within 3 s the typical value is **about +5 points**, from about 5% to about 10% of duels; most estimates over all horizons are inside the "small in practice" band of 5 points, and the significant combinations are almost all at 2–3 s.
- Same pattern as the double-team: larger with stricter definitions of "facing" (45°/135°: +2.3; 60°/120°: +3.1; 75°/105°: +4.9).
- **Caution.** We put this measure (and the double-team) through the placebo and the grid because it looked strong in section 7. These tests say that its sign depends neither on the thresholds nor on chance within the cells; they do not undo the fact that, among the six measures, it did not survive the joint band.

**So the trade-off holds, with very different weights.** The help side is large and robust: a teammate reaches the carrier about 10 points more often. The space side is real in sign but smaller: a line-breaking pass about 5 points more often within 3 s, starting from about 5% of duels."""))

cells.append(md("""## 15. Check by match
*Written in the plan before computing it.* With two matches, a result could be carried by one of them. The model of section 7 is estimated separately in each match (the match dummy drops out), for the double-team on the carrier, the line-breaking passes and the metres, with a bootstrap by possession inside each match. The difference between the matches gets an interval from the two independent bootstraps.

**Reading rule (plan):** a result "holds in both matches" if its estimate at 3 s has the same sign as the pooled one in both; the matches are "consistent" if the interval of their difference includes zero. Each match has about half the episodes, so the intervals are wide: the check is about direction and consistency."""))
cells.append(code("""SUB = {k: MEASURES[k] for k in ["double", "line", "metres"]}
TB = (1.0, 2.0, 3.0)
BYM, BOOTS = {}, {}
for m in P:
    Cm = C[C.match_id == m]
    for v, covs in VERSIONS.items():
        idx, est, boots = run(Cm, covs, measures=SUB, times=TB)
        BYM[(m, v)] = summarise(idx, est, boots)[0]
        BOOTS[(m, v)] = (idx, est, boots)
for m in P:
    Cm = C[C.match_id == m]
    print(f"match {m}: {int(Cm.D.sum())} facing, {int((1 - Cm.D).sum())} runs back, {Cm.poss.nunique()} possessions")
fmt = lambda u, x: f"{x:+.2f}" if u == "m" else f"{x:+.1f}"
rows = []
for v in VERSIONS:
    (i1, e1, b1), (i2, e2, b2) = BOOTS[(P[0], v)], BOOTS[(P[1], v)]
    pooled_tab = main if v == "with carrier speed" else alt
    for j, (name, t) in enumerate(i1):
        if t != 3.0:
            continue
        u = SUB[name][1]
        r1, r2, pooled = BYM[(P[0], v)].loc[(name, t)], BYM[(P[1], v)].loc[(name, t)], pooled_tab.loc[(name, t)]
        diff = b1[:, j] - b2[:, j]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        same = np.sign(r1.tau) == np.sign(pooled.tau) == np.sign(r2.tau)
        rows.append({"measure (by 3 s)": SUB[name][0], "version": v, "pooled": fmt(u, pooled.tau),
                     f"match {P[0]}": f"{fmt(u, r1.tau)} ({fmt(u, r1.low)} … {fmt(u, r1.high)})",
                     f"match {P[1]}": f"{fmt(u, r2.tau)} ({fmt(u, r2.low)} … {fmt(u, r2.high)})",
                     "difference between matches": f"{fmt(u, e1[j] - e2[j])} ({fmt(u, lo)} … {fmt(u, hi)})",
                     "same sign in both": "yes" if same else "no", "consistent": "yes" if lo <= 0 <= hi else "no"})
display(pd.DataFrame(rows).set_index(["measure (by 3 s)", "version"]))
print("all instants, with carrier speed:")
display(pd.concat({f"match {m}": BYM[(m, "with carrier speed")][["tau", "low", "high"]] for m in P}, axis=1).round(2))"""))
cells.append(md("""**Descriptive, by defending team** (raw shares, no model; the team of the first defender)."""))
cells.append(code("""Ct = C.merge(K[["key", "team_id"]], on="key")
rows = []
for (m, tm), g in Ct.groupby(["match_id", "team_id"]):
    f1, f0 = g[g.D == 1], g[g.D == 0]
    rows.append({"match": m, "defending team": match.teams(m).get(tm, tm), "facing": len(f1), "runs back": len(f0),
                 "double-team by 3 s, facing (%)": 100 * (f1.t_double <= 3).mean(), "double-team by 3 s, runs back (%)": 100 * (f0.t_double <= 3).mean(),
                 "line broken by 3 s, facing (%)": 100 * (f1.t_line <= 3).mean(), "line broken by 3 s, runs back (%)": 100 * (f0.t_line <= 3).mean()})
pd.DataFrame(rows).set_index(["match", "defending team"]).round(1)"""))
cells.append(md("""**Reading.**
- **Double-team: same direction in both matches.** +11.1 points in match 1925299 and +17.1 in match 1996435 (pooled +13.9). The difference between the matches (−6.0, from −25.7 to +12.6) is compatible with zero. With half the episodes, the interval includes zero in the first match (−1.8 … +23.5) and excludes it in the second; at 2 s the pattern is the same (+11.1 and +18.4). The result is not carried by a single match.
- **Line broken**: +6.1 and +8.2, same direction, consistent.
- **Metres**: −0.64 and +0.49, around zero in both matches, like the pooled estimate.
- **By defending team (raw shares, no model)**: the double-team gap appears in three of the four teams (Brisbane +23 points, Adelaide +21, Sydney +12) and not in Perth Glory (35% in both groups). With 31–49 facing duels per team these are descriptions, not estimates: they suggest that the double-team after a delay is not a feature of every team's defending, and a larger sample would be needed to say which teams do it. Line-breaking passes: a gap for Perth and Adelaide, none for Brisbane and Sydney.

**Reading rule of the plan:** the double-team and the line-breaking passes hold in both matches (same sign) and the matches are consistent; the metres stay around zero in both."""))

cells.append(md("""## Results saved for the summary (notebook 08)"""))
cells.append(code("""RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
def tidy(tab, section, version, labels, units):
    d = tab.reset_index()[["measure", "t", "tau", "low", "high", "joint_low", "joint_high"]].copy()
    d.insert(0, "section", section); d.insert(0, "notebook", "05")
    d["label"], d["unit"], d["version"] = d.measure.map(labels), d.measure.map(units), version
    return d
LAB = {k: v[0] for k, v in MEASURES.items()}; UNI = {k: v[1] for k, v in MEASURES.items()}
parts = [tidy(main, "7", "with carrier speed", LAB, UNI), tidy(alt, "7", "without carrier speed", LAB, UNI),
         tidy(hm, "10", "with carrier speed", {"hold": "carrier still on the ball"}, {"hold": "pp"}),
         tidy(ha, "10", "without carrier speed", {"hold": "carrier still on the ball"}, {"hold": "pp"}),
         tidy(rm, "11", "with carrier speed", {c: c for c in duel.RELEASES}, {c: "pp" for c in duel.RELEASES}),
         tidy(ra, "11", "without carrier speed", {c: c for c in duel.RELEASES}, {c: "pp" for c in duel.RELEASES})]
for m in P:
    for v in VERSIONS:
        parts.append(tidy(BYM[(m, v)], "15", f"{v}, match {m}", LAB, UNI))
for name in MODELS:
    if name != "model of section 7":
        parts.append(tidy(NMR[(name, "with carrier speed")][0], "13", f"with carrier speed, {name}", {"double": "double-team on the carrier"}, {"double": "pp"}))
grids = pd.DataFrame([
    {"notebook": "05", "section": "12", "measure": "double", "label": "double-team on the carrier", "unit": "pp", "t": 3.0, "version": "grid",
     "grid_median": SC.tau.median(), "grid_median_H3": SC[SC.H == 3].tau.median(), "grid_positive": share_pos, "grid_significant": share_sig,
     "placebo_p95": p95, "placebo_beyond": int(np.sum(np.abs(plac) >= abs(tau_true)))},
    {"notebook": "05", "section": "14", "measure": "line", "label": "line broken", "unit": "pp", "t": 3.0, "version": "grid",
     "grid_median": SL.tau.median(), "grid_median_H3": SL[SL.H == 3].tau.median(), "grid_positive": pos_l, "grid_significant": sig_l,
     "placebo_p95": p95_l, "placebo_beyond": int(np.sum(np.abs(plac_line) >= abs(tau_line)))}])
out = pd.concat(parts + [grids], ignore_index=True)
out.to_csv(RESULTS / "05_duel.csv", index=False)
print(f"{len(out)} rows saved to results/05_duel.csv")"""))

nb.cells = cells
path = str(NB / "05_duel_picture.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
