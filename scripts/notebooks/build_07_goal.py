from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 07 · Does delaying protect the goal?

**Why.** Notebooks 04–06 look at the first 3 s of the duel. Here we follow the attack **until the end of its possession** (at most 10 s) to see whether delaying is associated with less danger: fewer shots, less often in the box, a lower value of the possession, more recoveries.

The measures were written in the plan (`docs/PLAN_3B.md`, "does delaying protect the goal?") before computing them.

**Two parts.**
- **Sections 1–6: checking the measures. Here the group (facing or runs back) never appears**: we check the measures on all episodes together and on possessions drawn at random.
- **Section 7: the comparison** between delaying and running back, with the decisions written in the plan beforehand."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from IPython.display import display

from bodystates import danger, match, outcomes, paths, retreat, viz

viz.style()
pd.set_option("display.precision", 3)
P = paths.POSE_MATCHES
E = pd.concat([retreat.episodes(m) for m in P], ignore_index=True).drop(columns="group")   # the group is not used here
G = pd.concat([danger.possession_record(m, E[E.match_id == m]) for m in P], ignore_index=True)
print(f"episodes: {len(G)} · EPV at the start of the carrier's possession missing: {G.epv_start.isna().sum()} · carrier already in the box at the start: {int(G.box_at_start.sum())}")"""))

cells.append(md("""## 1. The measures
| Measure | Definition |
|---|---|
| **Window** | from the start of the episode to the end of the attacking team's possession (consecutive SkillCorner possessions of the same team), at most 10 s |
| **Shot** | a possession of the attack ends with a shot |
| **Ball in the box** | a player of the attack has the ball inside the penalty area he attacks (tracking positions of the player in possession, frame by frame) |
| **EPV gain** | the highest SkillCorner EPV (`possession_epv_for_end`) reached by the attack's possessions ended by t, minus the EPV at the start of the carrier's possession |
| **Ball recovered** | the defending team starts a possession |

Test on a hand-built scene for the penalty area in `tests/test_duel.py`."""))

cells.append(md("""## 2. How long the attack goes on, and how often each thing happens"""))
cells.append(code("""print("remaining team possession after the start (s, capped at 10):", G.poss_left_s.describe()[["25%", "50%", "75%"]].round(1).to_dict(),
      f"· still going at 10 s: {(G.poss_left_s >= 10).mean():.0%}")
T = pd.DataFrame({t: {"shot (%)": 100 * (G.t_shot <= t).mean(), "ball in the box (%)": 100 * (G.t_box <= t).mean(),
                      "ball recovered (%)": 100 * (G.t_recovered <= t).mean(), "EPV gain (mean)": G[f"epv_gain_{t:g}"].mean(),
                      "EPV gain missing (%)": 100 * G[f"epv_gain_{t:g}"].isna().mean()} for t in danger.TIMES}).T
T.index.name = "t (s)"
display(T.round(3))
fig, axs = plt.subplots(1, 4, figsize=(15, 3.3), layout="constrained", sharex=True)
for ax, c in zip(axs, ["shot (%)", "ball in the box (%)", "ball recovered (%)", "EPV gain (mean)"]):
    ax.plot(T.index, T[c], color=viz.INK, lw=2, marker="o", ms=4)
    ax.set_title(c, fontsize=10); ax.set_xlabel("seconds from the start"); ax.set_ylim(0, T[c].max() * 1.2)
plt.show()"""))
cells.append(md("""**Reading.** The attack still has the ball after 10 s in more than half of the episodes (54%); a quarter of the possessions end within about 4 s. By 10 s: a **shot** in 15% of the episodes, the **ball in the box** in 23% (of which 5.5% already at the start), the **ball recovered** by the defence in 32%. All grow steadily over the 10 s."""))

cells.append(md("""## 3. The EPV before the first possession ends
The EPV of SkillCorner is given at the start and at the end of each player's possession. While the carrier still has the ball there is no new value: the gain is missing, not zero."""))
cells.append(code("""print("share of episodes in which no possession of the attack has ended yet:",
      {f"{t:g} s": f"{G[f'epv_gain_{t:g}'].isna().mean():.0%}" for t in danger.TIMES})
print(f"EPV at the start of the carrier's possession: mean {G.epv_start.mean():.3f}, median {G.epv_start.median():.3f} · "
      f"EPV gain at 10 s: mean {G.epv_gain_10.mean():+.3f}, standard deviation {G.epv_gain_10.std():.3f}")"""))
cells.append(md("""**Reading.** Before the first possession of the attack ends, the EPV gain does not exist: it is missing in 48% of the episodes at 2 s and in 16% at 4 s, and in at most 6% from 6 s on. Measuring it at 2 and 4 s would compare only the duels in which the carrier has already released the ball, a selected subset. By 10 s the average gain is +0.016, on a starting value of 0.037 (standard deviation of the gain 0.032)."""))

cells.append(md("""## 4. Expected precision of the comparison
Half-width of a 95% interval for a facing − runs back difference with 148 and 393 episodes, computed only from the overall frequencies at 10 s (no groups)."""))
cells.append(code("""k = np.sqrt(1 / 148 + 1 / 393)
rows = []
for name, p in [("shot", (G.t_shot <= 10).mean()), ("ball in the box", (G.t_box <= 10).mean()), ("ball recovered", (G.t_recovered <= 10).mean())]:
    rows.append({"measure (by 10 s)": name, "overall": f"{100 * p:.1f}%", "expected ± of the difference": f"{196 * np.sqrt(p * (1 - p)) * k:.1f} points"})
sd = G.epv_gain_10.std()
rows.append({"measure (by 10 s)": "EPV gain", "overall": f"mean {G.epv_gain_10.mean():+.3f}", "expected ± of the difference": f"{1.96 * sd * k:.3f} EPV"})
pd.DataFrame(rows).set_index("measure (by 10 s)")"""))
cells.append(md("""**Reading.** The comparison can see only **large** differences: about ±7 points for the shot (from a base of 15%), ±8 for the ball in the box (23%), ±9 for the recovery (32%), ±0.006 for the EPV gain (about a sixth of the starting value). A difference of 7 points in the shots would mean halving them: more plausible effects, of a few points, cannot be seen in two matches."""))

cells.append(md("""## 5. Six possessions drawn at random
Attack to the right. Black lines: the players in possession; dashed blue arrows: passes; star: a shot; grey rectangle: the penalty area the attack attacks; circle: the carrier at the start; white dot: the last point controlled within 10 s."""))
cells.append(code("""ex = G.sample(6, random_state=8).reset_index(drop=True)
fig, axs = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
for ax, r in zip(axs.ravel(), ex.itertuples()):
    m = int(r.key.split(":")[0]); e = E[E.key == r.key].iloc[0]
    s = match.attack_sign(m, int(e.carrier_team), int(e.period)); L, W = match.pitch_size(m)
    pp, row_of = danger._possessions(m); pos = outcomes._positions(m)
    start, end = int(e.start), int(e.start) + 250
    i = row_of[e.possession_id]; seq = [i]
    while seq[-1] + 1 < len(pp) and pp.team_id.iat[seq[-1] + 1] == pp.team_id.iat[i] and pp.pose_start.iat[seq[-1] + 1] <= end:
        seq.append(seq[-1] + 1)
    viz.draw_pitch(ax, L, W)
    ax.add_patch(Rectangle((L / 2 - 16.5, -20.16), 16.5, 40.32, color=viz.GRAY, alpha=0.15, lw=0))
    prev, pts = None, []
    for j in seq:
        p = pp.iloc[j]; a, b = max(int(p.pose_start), start), min(int(p.pose_end), end)
        if b < a or int(p.player_id) not in pos:
            continue
        f, x, y, _ = pos[int(p.player_id)]; k_ = (f >= a) & (f <= b)
        xs, ys = s * x[k_], s * y[k_]
        if len(xs) == 0:
            continue
        if prev is not None:
            ax.annotate("", xy=(xs[0], ys[0]), xytext=prev, arrowprops=dict(arrowstyle="-|>", color=viz.BLUE, lw=1.3, ls="--"))
        ax.plot(xs, ys, color=viz.INK, lw=2)
        if p.end_type == "shot" and int(p.pose_end) <= end:
            ax.scatter([xs[-1]], [ys[-1]], marker="*", s=260, color=viz.RED, ec=viz.INK, zorder=6)
        prev = (xs[-1], ys[-1]); pts += list(zip(xs, ys))
    pts = np.array(pts)
    ax.scatter([pts[0, 0]], [pts[0, 1]], s=70, color=viz.INK, zorder=5)
    ax.scatter([pts[-1, 0]], [pts[-1, 1]], s=50, color="white", ec=viz.INK, zorder=5)
    viz._zoom(ax, [np.r_[pts, [[L / 2, 0]]]], margin=4, min_hw=18, min_hh=12)
    w = lambda v: "no" if not np.isfinite(v) else f"{v:.1f} s"
    ax.set_title(f"shot: {w(r.t_shot)} · ball in the box: {w(r.t_box)} · recovered: {w(r.t_recovered)}\\n"
                 f"EPV {r.epv_start:.3f} at the start → gain by 10 s {r.epv_gain_10:+.3f} · possession left: {r.poss_left_s:.1f} s", fontsize=8.5, loc="left")
plt.show()"""))
cells.append(md("""**Reading.** The measures fall where they should. In possession 3 the carrier enters the box after 0.5 s and the defence recovers the ball at 1.4 s; in possession 2 a long pass reaches the byline outside the box, and it is correctly not counted as in the box; in the others the attack keeps the ball for 10 s, mostly with passes in its own half or in midfield, and the EPV barely moves."""))

cells.append(md("""## 6. What to decide before the comparison
The measures work. Three points emerged from the check; they must be decided **before** separating the groups.

**(a) EPV gain only from 6 s.** At 2 and 4 s it is missing in 48% and 16% of the episodes (no possession of the attack has ended yet), so it would be measured on a selected subset. **Proposal:** the EPV gain is estimated at 6, 8 and 10 s only (at most 6% missing). The joint band then covers 18 estimates (shot, box and recovery at 2–10 s, EPV gain at 6–10 s).

**(b) Precision: only large differences can be seen** (about 7–9 points, or a sixth of the EPV). The comparison is cheap and the answer is still part of the picture, but if nothing shows up the honest reading will be "no large difference", not "no difference".

**(c) Carrier already in the box at the start** (32 episodes, 5.5%): as planned, a yes/no control in the model of the box measure.

*Decided on 26 November, before the comparison: (a), (b) and (c) approved as proposed.*"""))

cells.append(md("""## 7. The comparison: does delaying protect the goal?
**From here on the group is used**, with the decisions above (`docs/PLAN_3B.md`).

- **Episodes**: the 541 of the main specification (148 facing, 393 runs back).
- **Measures**: shot, ball in the box and ball recovered by 2, 4, 6, 8, 10 s (percentage points); EPV gain by 6, 8, 10 s.
- **Model**: as in notebook 05 § 7 (context at −1 s, carrier acceleration, match), plus the EPV at the start of the carrier's possession for the EPV gain and "carrier already in the box" for the box. Two versions, with and without the carrier speed.
- **Uncertainty**: one bootstrap by possession (2,000) for the 18 estimates; pointwise 95% intervals and a joint band over the 18.
- **Expected direction if delaying protects the goal**: shot, box and EPV gain lower; recovery higher.
- **Reading rule**: "delaying is associated with less danger" only if, at 10 s, the joint band of at least one of shot, box and EPV gain excludes zero in the negative direction, and none of them excludes zero in the positive direction."""))
cells.append(code("""from bodystates import stats
EP = pd.concat([retreat.episodes(m) for m in P], ignore_index=True)
K = EP[EP.group != "unknown"].copy()
K["D"] = (K.group == "facing").astype(int)
CTX = pd.concat([retreat.context_at(m, K[K.match_id == m]) for m in P], ignore_index=True)
PRE = {c: c + "_pre" for c in ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind"]}
K = K.merge(CTX.rename(columns=PRE), on="key")
X_PRE = list(PRE.values()) + ["c_accel"]
VERSIONS = {"with carrier speed": X_PRE, "without carrier speed": [c for c in X_PRE if c != "c_speed_to_goal_pre"]}
C = K[["key", "match_id", "possession_id", "D"] + X_PRE].merge(G, on="key")
C["poss"] = C.match_id.astype(str) + ":" + C.possession_id.astype(str)
TALL, TEPV = danger.TIMES, (6.0, 8.0, 10.0)
SPECS = {  # name: (label, unit, expected direction if delaying protects the goal, extra controls, times, measure at t)
    "shot": ("shot", "pp", -1, [], TALL, lambda d, t: 100.0 * (d.t_shot <= t)),
    "box": ("ball in the box", "pp", -1, ["box_at_start"], TALL, lambda d, t: 100.0 * (d.t_box <= t)),
    "recovered": ("ball recovered", "pp", +1, [], TALL, lambda d, t: 100.0 * (d.t_recovered <= t)),
    "epv": ("EPV gain", "EPV", -1, ["epv_start"], TEPV, lambda d, t: d[f"epv_gain_{t:g}"]),
}
print(f"episodes: {len(C)} ({C.D.sum()} facing, {(1 - C.D).sum()} runs back) in {C.poss.nunique()} possessions")

def design(df, covs):
    M, _ = stats.design(df, covs, ["match_id"])
    return np.column_stack([M[:, :1], df.D.to_numpy(float), M[:, 1:]])

def tau(X, y):
    with np.errstate(all="ignore"):           # spurious numpy warnings on macOS (see bodystates/stats.py)
        return float(np.linalg.lstsq(X, y, rcond=None)[0][1])

def run(df, covs, specs=SPECS, B=2000, seed=2026):
    \"\"\"Every (measure, t) estimate on its complete rows, and one bootstrap by possession shared by all.\"\"\"
    df = df.reset_index(drop=True)
    items = []
    for name, (_, _, _, extra, times, f) in specs.items():
        X = design(df, covs + extra)
        for t in times:
            y = f(df, t).to_numpy(float)
            items.append(((name, t), X, y, np.isfinite(y) & np.isfinite(X).all(axis=1)))
    index = pd.MultiIndex.from_tuples([it[0] for it in items], names=["measure", "t"])
    est = np.array([tau(X[ok], y[ok]) for _, X, y, ok in items])
    groups = list(df.groupby("poss").indices.values())
    rng = np.random.default_rng(seed)
    boots = np.empty((B, len(items)))
    for b in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots[b] = [tau(X[idx][ok[idx]], y[idx][ok[idx]]) for _, X, y, ok in items]
    if not np.isfinite(boots).all():
        raise FloatingPointError("non-finite bootstrap estimate")
    se = boots.std(axis=0, ddof=1)
    var = se > 1e-12
    c = float(np.quantile(np.max(np.abs(boots[:, var] - est[var]) / se[var], axis=1), 0.95))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    n = [int(ok.sum()) for *_, ok in items]
    return pd.DataFrame({"tau": est, "low": lo, "high": hi, "joint_low": est - c * se, "joint_high": est + c * se, "n": n}, index=index), c

S = {v: run(C, covs) for v, covs in VERSIONS.items()}
for v, (tab, c) in S.items():
    print(f"{v}: joint critical value {c:.2f} over {len(tab)} estimates")
main, alt = S["with carrier speed"][0], S["without carrier speed"][0]
WORD = {-1: "lower", 1: "higher"}
rows, V = [], {}
for name, (label, unit, expected, _, times, f) in SPECS.items():
    r, a = main.loc[(name, 10.0)], alt.loc[(name, 10.0)]
    s_ = 1 if r.joint_low > 0 else (-1 if r.joint_high < 0 else 0)
    V[name] = "includes zero" if s_ == 0 else ("excludes zero, expected direction" if s_ == expected else "excludes zero, OPPOSITE direction")
    rows.append({"measure (by 10 s)": label, "unit": unit, "runs back: mean": f(C[C.D == 0], 10.0).mean(), "facing: mean": f(C[C.D == 1], 10.0).mean(),
                 "expected if delaying protects": WORD[expected], "facing − runs back": r.tau,
                 "pointwise 95%": f"{r.low:+.3f} … {r.high:+.3f}" if unit == "EPV" else f"{r.low:+.1f} … {r.high:+.1f}",
                 "joint 95%": f"{r.joint_low:+.3f} … {r.joint_high:+.3f}" if unit == "EPV" else f"{r.joint_low:+.1f} … {r.joint_high:+.1f}",
                 "reading": V[name], "duels used": int(r.n),
                 "without carrier speed": f"{a.tau:+.3f} ({a.low:+.3f} … {a.high:+.3f})" if unit == "EPV" else f"{a.tau:+.1f} ({a.low:+.1f} … {a.high:+.1f})"})
display(pd.DataFrame(rows).set_index("measure (by 10 s)").round(3))
danger_m = ["shot", "box", "epv"]
less = any(V[n] == "excludes zero, expected direction" for n in danger_m) and not any("OPPOSITE" in V[n] for n in danger_m)
print(f"reading rule: {'delaying is associated with LESS danger' if less else 'no evidence that delaying is associated with less danger'}")
ex = main[(main.joint_low > 0) | (main.joint_high < 0)]
print("estimates whose joint band excludes zero:", [(n_, t) for n_, t in ex.index] or "none")
print("all 18 estimates (with carrier speed):")
display(main.round(3))"""))
cells.append(code("""fig, axs = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
PRACT = {"pp": 5.0, "EPV": 0.005}
for ax, (name, (label, unit, expected, _, times, _)) in zip(axs, SPECS.items()):
    m, a = main.loc[name], alt.loc[name]
    t = m.index.to_numpy(float)
    ax.axhspan(-PRACT[unit], PRACT[unit], color="#eeeeee", zorder=0)
    ax.axhline(0, color=viz.INK, lw=0.8)
    ax.fill_between(t, m.joint_low, m.joint_high, color=viz.RED, alpha=0.18, lw=0)
    ax.vlines(t, m.low, m.high, color=viz.RED, lw=1.2)
    ax.plot(t, m.tau, color=viz.RED, lw=2.2, marker="o", ms=4, label="with carrier speed")
    ax.plot(t, a.tau, color=viz.GRAY, lw=1.4, ls="--", marker="o", ms=3, label="without carrier speed")
    arrow = {-1: "↓ expected if delaying protects", 1: "↑ expected if delaying protects"}[expected]
    ax.set_title(f"{label} ({unit})\\n{arrow}", fontsize=9.5); ax.set_xlabel("seconds from the start"); ax.set_xlim(1, 11)
axs[0].legend(fontsize=8, loc="lower left")
fig.suptitle("facing − runs back difference in the same context (shaded: joint band over 18 estimates)", x=0.01, ha="left", fontsize=10.5)
plt.show()"""))
cells.append(md("""**Reading.**
- **Reading rule of the plan: no evidence that delaying is associated with less danger.** No estimate excludes zero with the joint band (critical value 2.92).
- **If anything, the estimates point the other way.** By 10 s, in the same context, the facing duels have about **+6 points of shots** (14% of the runs-back duels, 19% of the facing ones), +5 of ball in the box and +0.003 of EPV: slightly *more* danger, not less. For the shots the pointwise interval touches zero at 6 and 10 s and just excludes it at 8 s (+0.3 … +11.5), but none of this survives the joint band. Without the carrier speed the estimates are smaller (+4 points of shots).
- **Recoveries**: also about +5 points (31% → 37%), with zero inside. More recoveries and slightly more shots at the same time are consistent with a more open duel.
- **Precision, as expected from section 4**: the joint intervals are wide (shots from −3.5 to +15.4 points). We can exclude that delaying halves the shots; small effects cannot be seen.

**Conclusion.** Within 10 s, delaying does not protect the goal in a measurable way: no large difference in shots, ball in the box, EPV or recoveries. The small tendencies go towards a more open duel (slightly more shots and slightly more recoveries), consistent with the line-breaking passes of notebook 05, but they are not demonstrated. Association in two matches."""))

cells.append(md("""## Results saved for the summary (notebook 08)"""))
cells.append(code("""RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
def tidy(tab, version):
    d = tab.reset_index()[["measure", "t", "tau", "low", "high", "joint_low", "joint_high"]].copy()
    d.insert(0, "section", "7"); d.insert(0, "notebook", "07")
    d["label"] = d.measure.map({k: v[0] for k, v in SPECS.items()}); d["unit"] = d.measure.map({k: v[1] for k, v in SPECS.items()})
    d["version"] = version
    return d
out = pd.concat([tidy(main, "with carrier speed"), tidy(alt, "without carrier speed")], ignore_index=True)
out.to_csv(RESULTS / "07_goal.csv", index=False)
print(f"{len(out)} rows saved to results/07_goal.csv")"""))

nb.cells = cells
path = str(NB / "07_protect_goal.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
