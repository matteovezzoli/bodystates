from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 06 · What does the second defender do?

**Why.** Notebook 05 found that when the first defender delays, a teammate reaches the carrier more often (about +10 points). Here we look at how the **nearest teammate** behaves. Related work: the principles of "delay" and "defensive coverage" of the FUT-SAT system (Costa et al.), coded by hand from video, and observational studies of defensive coordination.

The measures were written in the plan (`docs/PLAN_3B.md`, "what does the second defender do?") before computing them.

**Two parts.**
- **Sections 1–6: checking the measures. Here the group (facing or runs back) never appears**: as in notebook 05, we check that the measures measure what they should, on all episodes together and on duels drawn at random.
- **Sections 7–8: the comparison** between duels in which the first defender delays and duels in which he runs back, with the decisions written in the plan beforehand."""))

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
P = paths.POSE_MATCHES
TT = (-1.0, 0.0) + duel.TIMES
E = pd.concat([retreat.episodes(m) for m in P], ignore_index=True).drop(columns="group")   # the group is not used here
S2 = pd.concat([duel.second_defender(m, E[E.match_id == m], times=TT) for m in P], ignore_index=True)
R = pd.concat([duel.duel_record(m, E[E.match_id == m]) for m in P], ignore_index=True)
O = pd.concat([outcomes.controlled_gain(m, E[E.match_id == m], 3.0) for m in P], ignore_index=True)
D = S2.merge(R[["key", "t_double", "double_player", "engaged_at_start"]], on="key").merge(O[["key", "n_passes", "stop"]], on="key")
cols = [c for c in S2.columns if c.startswith(("dist_ball_", "approach_", "cover_"))]
print(f"episodes: {len(D)} · second defender found: {D.mate_id.notna().sum()} · missing values in distance, approach and covering: {int(D[cols].isna().sum().sum())}")"""))

cells.append(md("""## 1. The measures
| Measure | Definition |
|---|---|
| **Second defender** | the first defender's outfield teammate nearest to the carrier **1 s before** the start (fixed before the choice) |
| **Distance from the ball** | metres between him and the ball |
| **Approach speed** *(added by this check, see section 3)* | the part of his running speed that points at the ball (m/s; negative = moving away) |
| **Covering** | he is goal-side of the first defender (between him and their own goal) by more than 0.5 m |
| **Facing the ball** | his chest points at the ball (body state of notebook 02), only when his chest is known |

Tests on hand-built scenes in `tests/test_duel.py` (the nearest-teammate rule of notebook 05 and the approach speed)."""))

cells.append(md("""## 2. Who is the second defender, and what he does on average"""))
cells.append(code("""pl = pd.concat([match.players_info(m).assign(match_id=m) for m in P])[["match_id", "player_id", "group"]]
who = D.assign(match_id=D.key.str.split(":").str[0].astype(int)).merge(pl.rename(columns={"player_id": "mate_id"}), on=["match_id", "mate_id"], how="left")
print("position group of the second defender:", (100 * who.group.value_counts(normalize=True)).round(0).to_dict())
print(f"distance from the carrier at −1 s: median {D.mate_dist.median():.1f} m (25th–75th {D.mate_dist.quantile(0.25):.1f}–{D.mate_dist.quantile(0.75):.1f}) · "
      f"closing speed at −1 s: median {D.mate_closing.median():+.2f} m/s")
T = pd.DataFrame({t: {"distance from the ball (m)": D[f"dist_ball_{t:g}"].mean(), "approach speed (m/s)": D[f"approach_{t:g}"].mean(),
                      "covering (%)": 100 * D[f"cover_{t:g}"].mean(), "chest known (%)": 100 * D[f"facing_{t:g}"].notna().mean(),
                      "facing the ball, when known (%)": 100 * D[f"facing_{t:g}"].mean()} for t in TT}).T
T.index.name = "t (s)"
fig, axs = plt.subplots(1, 4, figsize=(15, 3.4), layout="constrained", sharex=True)
for ax, c in zip(axs, ["distance from the ball (m)", "approach speed (m/s)", "covering (%)", "facing the ball, when known (%)"]):
    ax.plot(T.index, T[c], color=viz.INK, lw=2, marker="o", ms=4)
    ax.axvline(0, color=viz.MUTED, lw=0.8, ls=":")
    ax.set_title(c, fontsize=10); ax.set_xlabel("seconds from the start")
    ax.set_ylim(0, max(T[c].max() * 1.2, 1))
plt.show()
T.round(2)"""))
cells.append(md("""**Reading.** The second defender is mostly a wide attacker or a midfielder (63%), rarely a central defender (7%): when the first defender retreats in front of the carrier, the nearest teammate is often a player getting back towards the ball (most double-teams in notebook 05 are a *recovery press*). He starts at a median 7.7 m from the carrier. On average he **runs towards the ball** at about 1.5 m/s throughout the 3 s; he is goal-side of the first defender in about 30% of the duels at the start and in 26–28% afterwards; his chest is known in about 9 cases out of 10 and points at the ball in about 80% of them. His distance from the ball, instead, **grows** from 8.0 to 11.5 m: section 3 explains why."""))

cells.append(md("""## 3. Why the distance from the ball is not enough
The distance changes both when the second defender moves and when **the ball** moves: after a pass the ball travels away even if he is running towards it. We compare the duels with and without a completed pass within the 3 s (notebook 04 chain)."""))
cells.append(code("""p = D.n_passes > 0
cmp = pd.DataFrame({lab: {"duels": int(s.sum()), "distance at 0 s (m)": D[s].dist_ball_0.mean(), "distance at 3 s (m)": D[s].dist_ball_3.mean(),
                          "approach speed, mean over 0.5–3 s (m/s)": D[s][[f"approach_{t:g}" for t in duel.TIMES]].mean(axis=1).mean()}
                    for lab, s in [("no completed pass", ~p), ("at least one completed pass", p)]}).T
cmp.round(2)"""))
cells.append(md("""**Reading.** In both kinds of duel the distance grows by about 3.5 m in 3 s (from 7.8 to 11.3 m without a completed pass, from 8.5 to 12.2 m with one), while the second defender runs **towards** the ball on average (1.6 and 1.3 m/s). The distance grows because the ball moves away, with the carrier running or with a pass, not because the second defender moves away from it. It mixes his movement with the attack's: to describe what **he** does, the approach speed is the right measure."""))

cells.append(md("""## 4. Who makes the double-teams?
The double-team of notebook 05 can be made by any teammate. How often is it the second defender, and when it is not, how far down the list of nearest teammates (at −1 s) is the one who makes it?"""))
cells.append(code("""rows = []
for m in P:
    pp = match.pose_players(m)
    sub = D[D.key.str.startswith(f"{m}:") & D.t_double.notna()].merge(E[["key", "start", "team_id", "carrier_id", "defender_id"]], on="key")
    frames = (sub.start - 25).unique()
    snap = pp[pp.frame.isin(frames) & ~pp.is_gk][["frame", "player_id", "team_id", "x", "y"]]
    for r in sub.itertuples():
        f = r.start - 25
        s = snap[snap.frame == f]
        c = s[s.player_id == r.carrier_id]
        mates = s[(s.team_id == r.team_id) & (s.player_id != r.defender_id)].copy()
        if c.empty or mates.empty:
            continue
        mates["d"] = np.hypot(mates.x - c.x.iat[0], mates.y - c.y.iat[0])
        order = list(mates.sort_values("d").player_id)
        rows.append(order.index(r.double_player) + 1 if r.double_player in order else np.nan)
rank = pd.Series(rows, name="rank")
print(f"double-teams on the carrier: {len(rank)} · made by the second defender (nearest teammate at −1 s): {(rank == 1).mean():.0%}")
print("rank of the teammate who makes it (1 = nearest at −1 s):", rank.value_counts().sort_index().astype(int).to_dict())"""))
cells.append(md("""**Reading.** The second defender makes **41%** of the double-teams (78 of 189); the second-nearest teammate 29%, the third 19%, the others 11%. The help comes mostly, but not only, from the nearest teammate: the analysis of the second defender describes about four double-teams out of ten, and that must be said when reading it."""))

cells.append(md("""## 5. Six duels drawn at random
Attack to the right. **Black**: the ball, from the start (circle) to 3 s (white dot). **Orange, solid**: the first defender (square at the start). **Orange, dashed**: the second defender (triangle at −1 s, path from −1 to 3 s). Above each panel: his distance from the ball, approach speed, covering and chest towards the ball at 0, 1.5 and 3 s."""))
cells.append(code("""ex = D.sample(6, random_state=3).reset_index(drop=True)
L, W = match.pitch_size(P[0])
fig, axs = plt.subplots(2, 3, figsize=(16, 9.6), layout="constrained")
for ax, r in zip(axs.ravel(), ex.itertuples()):
    m = int(r.key.split(":")[0]); e = E[E.key == r.key].iloc[0]
    s = match.attack_sign(m, int(e.carrier_team), int(e.period))
    pos = outcomes._positions(m); ball = match.pose_frames(m)[["ball_x", "ball_y"]]
    fr = np.arange(int(e.start) - 25, int(e.start) + 76)
    bx, by = s * ball.reindex(fr[25:]).ball_x.to_numpy(), s * ball.reindex(fr[25:]).ball_y.to_numpy()
    def path(pid, frames):
        xy = np.array([outcomes._xy(pos, int(pid), int(f))[:2] for f in frames])
        return s * xy[:, 0], s * xy[:, 1]
    dx, dy = path(e.defender_id, fr[25:]); mx, my = path(r.mate_id, fr)
    viz.draw_pitch(ax, L, W)
    ax.plot(bx, by, color=viz.INK, lw=1.6); ax.scatter([bx[0]], [by[0]], s=60, color=viz.INK, zorder=5)
    ax.scatter([bx[-1]], [by[-1]], s=45, color="white", ec=viz.INK, lw=1.1, zorder=5)
    ax.plot(dx, dy, color=viz.RED, lw=2); ax.scatter([dx[0]], [dy[0]], marker="s", s=55, color=viz.RED, zorder=5)
    ax.plot(mx, my, color=viz.RED, lw=2, ls="--"); ax.scatter([mx[0]], [my[0]], marker="^", s=70, color=viz.RED, zorder=5)
    pts = np.c_[np.r_[bx, dx, mx], np.r_[by, dy, my]]
    viz._zoom(ax, [pts], margin=4, min_hw=14, min_hh=9)
    f = lambda v: "?" if not np.isfinite(v) else ("yes" if v else "no")
    row = D[D.key == r.key].iloc[0]
    ax.set_title("\\n".join(f"{t:g} s: {row[f'dist_ball_{t:g}']:.1f} m from the ball, approach {row[f'approach_{t:g}']:+.1f} m/s, "
                           f"covering {f(row[f'cover_{t:g}'])}, chest to ball {f(row[f'facing_{t:g}'])}"
                           for t in (0.0, 1.5, 3.0)), fontsize=8, loc="left")
plt.show()"""))
cells.append(md("""**Reading.** The measures behave as expected. In duel 2 the second defender closes to 1.7 m from the ball by 3 s; in duel 3 he stays goal-side of the first defender (covering) throughout; in duels 4 and 6 the distance grows to more than 20 m while the ball travels away, even though he is running towards it (+2.6 and +3.8 m/s at 3 s). The chest is unknown ("?") mostly when he is far from the ball and off camera."""))

cells.append(md("""## 6. What to decide before the comparison
The measures work. Three points emerged from the check; they must be decided **before** separating the groups.

**(a) Distance from the ball → approach speed.** The distance also changes when the ball moves (section 3), so it does not describe what the second defender does. **Proposal:** the measure of "getting closer" becomes the **approach speed** (the part of his running speed that points at the ball), with its value at −1 s as starting value; the distance stays only as a description. The reading rule of the plan becomes: "the second defender runs towards the ball faster when the first delays" only if the joint band of the approach speed excludes zero, in the positive direction, at least at one instant between 1 and 3 s.

**(b) The second defender is only part of the help.** He makes 41% of the double-teams (section 4). The analysis describes the nearest teammate, fixed before the choice; it does not describe all the help. We keep it this way (choosing the helper after the fact would mean looking at the outcome) and declare it.

**(c) Facing the ball only when the chest is known** (about 9 instants out of 10): the comparison of this measure uses only the known instants; the share of known instants is reported for each group, to check that it is similar."""))

cells.append(md("""## 7. The comparison: what the second defender does when the first delays
**From here on the group is used**, with the decisions above (approved before computing, `docs/PLAN_3B.md`).

- **Episodes**: the 541 of the main specification (148 facing, 393 runs back).
- **Three measures at 0.5, 1, …, 3 s**: approach speed towards the ball (m/s), covering (percentage points), chest towards the ball (percentage points, only instants with the chest known).
- **Model**: as in notebook 05 § 7 (context at −1 s, carrier acceleration, match, teammate already engaging the carrier at the start), plus the second defender's state at −1 s (his distance from the carrier and closing speed) and the starting value of the measure (its value at −1 s). Two versions, with and without the carrier speed.
- **Uncertainty**: one bootstrap by possession (2,000) for the 18 estimates together; pointwise 95% intervals and a joint band over the 18.
- **Reading rule**: "the second defender runs towards the ball faster when the first delays" only if the joint band of the approach speed excludes zero, in the positive direction, at least at one instant between 1 and 3 s. Covering and chest towards the ball are described, with no expected direction."""))
cells.append(code("""from bodystates import stats
EP = pd.concat([retreat.episodes(m) for m in P], ignore_index=True)
K = EP[EP.group != "unknown"].copy()
K["D"] = (K.group == "facing").astype(int)
CTX = pd.concat([retreat.context_at(m, K[K.match_id == m]) for m in P], ignore_index=True)
PRE = {c: c + "_pre" for c in ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind"]}
K = K.merge(CTX.rename(columns=PRE), on="key")
X_PRE = list(PRE.values()) + ["c_accel"]
VERSIONS = {"with carrier speed": X_PRE, "without carrier speed": [c for c in X_PRE if c != "c_speed_to_goal_pre"]}
C = K[["key", "match_id", "possession_id", "D"] + X_PRE].merge(D, on="key")
C["poss"] = C.match_id.astype(str) + ":" + C.possession_id.astype(str)
C["engaged_at_start"] = C.engaged_at_start.astype(float)
BASE = ["engaged_at_start", "mate_dist", "mate_closing"]
SPECS = {  # name: (label, unit, starting value, measure at t)
    "approach": ("approach speed towards the ball", "m/s", ["approach_-1"], lambda d, t: d[f"approach_{t:g}"]),
    "cover": ("covering (goal-side of the first defender)", "pp", ["cover_-1"], lambda d, t: 100.0 * d[f"cover_{t:g}"]),
    "facing": ("chest towards the ball (known instants)", "pp", ["facing_-1"], lambda d, t: 100.0 * d[f"facing_{t:g}"]),
}
TS = duel.TIMES
print(f"episodes: {len(C)} ({C.D.sum()} facing, {(1 - C.D).sum()} runs back) in {C.poss.nunique()} possessions")
known = pd.DataFrame({g: [100 * C[C.D == d_][f"facing_{t:g}"].notna().mean() for t in (-1.0,) + TS]
                      for d_, g in [(1, "facing"), (0, "runs back")]}, index=[f"{t:g} s" for t in (-1.0,) + TS]).round(0)
print("chest of the second defender known (% of duels), by group:"); display(known.T)"""))
cells.append(code("""def design(df, covs):
    M, _ = stats.design(df, covs, ["match_id"])
    return np.column_stack([M[:, :1], df.D.to_numpy(float), M[:, 1:]])

def tau(X, y):
    with np.errstate(all="ignore"):           # spurious numpy warnings on macOS (see bodystates/stats.py)
        return float(np.linalg.lstsq(X, y, rcond=None)[0][1])

def run(df, covs, specs=SPECS, times=TS, B=2000, seed=2026):
    \"\"\"Every (measure, t) estimate on its complete rows, and one bootstrap by possession shared by all.\"\"\"
    df = df.reset_index(drop=True)
    items = []
    for name, (_, _, start, f) in specs.items():
        X = design(df, covs + BASE + start)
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
    n = pd.Series([int(ok.sum()) for *_, ok in items], index=index)
    return index, est, boots, n

def summarise(index, est, boots, n, level=0.95):
    se = boots.std(axis=0, ddof=1)
    tmax = np.max(np.abs(boots - est) / se, axis=1)
    c = float(np.quantile(tmax, level))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"tau": est, "low": lo, "high": hi, "joint_low": est - c * se, "joint_high": est + c * se, "n": n.to_numpy()}, index=index), c

S = {v: summarise(*run(C, covs)) for v, covs in VERSIONS.items()}
for v, (tab, c) in S.items():
    print(f"{v}: joint critical value {c:.2f} over {len(tab)} estimates")
main, alt = S["with carrier speed"][0], S["without carrier speed"][0]
rows = []
for name, (label, unit, _, f) in SPECS.items():
    for t in (1.0, 2.0, 3.0):
        r, a = main.loc[(name, t)], alt.loc[(name, t)]
        rows.append({"measure": label, "t (s)": t, "unit": unit,
                     "runs back: mean": f(C[C.D == 0], t).mean(), "facing: mean": f(C[C.D == 1], t).mean(),
                     "facing − runs back": r.tau, "pointwise 95%": f"{r.low:+.2f} … {r.high:+.2f}",
                     "joint 95%": f"{r.joint_low:+.2f} … {r.joint_high:+.2f}", "duels used": int(r.n),
                     "without carrier speed": f"{a.tau:+.2f} ({a.low:+.2f} … {a.high:+.2f})"})
display(pd.DataFrame(rows).set_index(["measure", "t (s)"]).round(2))
appr = main.loc["approach"]
ok = any(appr.loc[t].joint_low > 0 for t in (1.0, 1.5, 2.0, 2.5, 3.0))
print(f"reading rule: the second defender {'RUNS towards the ball faster' if ok else 'does NOT run towards the ball faster (no evidence)'} when the first delays")
ex = main[(main.joint_low > 0) | (main.joint_high < 0)]
print("estimates whose joint band excludes zero:", [(n_, t) for n_, t in ex.index] or "none")"""))
cells.append(code("""fig, axs = plt.subplots(1, 3, figsize=(15, 4), layout="constrained", sharex=True)
PRACT = {"m/s": 0.25, "pp": 5.0}
for ax, (name, (label, unit, _, _)) in zip(axs, SPECS.items()):
    m, a = main.loc[name], alt.loc[name]
    t = m.index.to_numpy(float)
    ax.axhspan(-PRACT[unit], PRACT[unit], color="#eeeeee", zorder=0)
    ax.axhline(0, color=viz.INK, lw=0.8)
    ax.fill_between(t, m.joint_low, m.joint_high, color=viz.RED, alpha=0.18, lw=0)
    ax.vlines(t, m.low, m.high, color=viz.RED, lw=1.2)
    ax.plot(t, m.tau, color=viz.RED, lw=2.2, marker="o", ms=4, label="with carrier speed")
    ax.plot(t, a.tau, color=viz.GRAY, lw=1.4, ls="--", marker="o", ms=3, label="without carrier speed")
    ax.set_title(f"{label} ({unit})", fontsize=9.5); ax.set_xlabel("seconds from the start")
axs[0].legend(fontsize=8, loc="best")
fig.suptitle("second defender: facing − runs back difference in the same context (shaded: joint band over 18 estimates)", x=0.01, ha="left", fontsize=10.5)
plt.show()"""))
cells.append(md("""### Descriptive: who makes the double-teams, by group
Not a model: among the double-teams on the carrier within 3 s, the share made by the second defender in each group."""))
cells.append(code("""dd = C[C.t_double.notna()]
pd.DataFrame({g: {"double-teams": int((dd.D == d_).sum()), "made by the second defender": int(((dd.D == d_) & (dd.double_player == dd.mate_id)).sum()),
                  "share (%)": 100 * (dd[dd.D == d_].double_player == dd[dd.D == d_].mate_id).mean(),
                  "double-teams per 100 duels": 100 * (dd.D == d_).sum() / (C.D == d_).sum(),
                  "of which by the second defender, per 100 duels": 100 * ((dd.D == d_) & (dd.double_player == dd.mate_id)).sum() / (C.D == d_).sum()}
              for d_, g in [(1, "facing"), (0, "runs back")]}).T.round(1)"""))
cells.append(md("""**Reading.**
- **Approach speed: the reading rule is not met.** In the raw means the second defender runs towards the ball faster when the first delays (1.8–1.9 against 1.4 m/s), but in the same context the difference is +0.2 to +0.4 m/s and every interval includes zero (pointwise at 2 s: −0.05 … +0.76). We cannot say that the nearest teammate runs towards the ball faster.
- **Covering: no difference.** In the raw shares the second defender covers less often in the facing duels (18–20% against about 30%), but that difference is already there 1 s before the choice: with the starting value and the context it disappears (from −0.8 to +1.4 points).
- **Chest towards the ball: a small tendency and one isolated point.** The second defender faces the ball a few points more often when the first delays (+3 to +6 points from 0.5 to 2.5 s, intervals including zero). At 3 s the difference jumps to +11.7 points and passes the joint band (+1.2 … +22.3), but it is a single instant, on fewer duels (464: the chest is less often known at 3 s), so we report it without building on it. The share of known instants is similar in the two groups (90–97%).
- **Who brings the extra help (descriptive).** The facing duels have 43.9 double-teams per 100 duels against 30.3, but the second defender makes about the same number in both groups (14.9 and 13.5 per 100). The extra double-teams come almost entirely from **other teammates** (about 29 per 100 against 17). This is not a model and not a test, but it is consistent with the rest.

**Conclusion.** The nearest teammate does not change what he does: he runs towards the ball at the same speed, covers just as often, and is at most slightly more often facing the ball. In this description, the extra help that comes with delaying is brought mostly by **teammates who were farther away**: the time gained by delaying seems to let them arrive. Association in two matches; the last point is descriptive here and is checked formally in section 8."""))

cells.append(md("""## 8. Added after the results: does the extra help come from farther teammates?
*Suggested by the descriptive table above and written in the plan before computing it; the last analysis of the study.*

Two outcomes, by each instant from 0.5 to 3 s: a double-team on the first carrier **by the second defender**, and one **by another teammate** (the first and second defenders excluded); both can happen in the same duel. Model of the double-team in notebook 05 (context at −1 s, carrier acceleration, match, teammate already engaging the carrier at the start) plus the nearest teammate's distance and closing speed at −1 s; same bootstrap; joint band over the 12 estimates.

**Reading rule (plan):** "the extra help comes from teammates who were farther away" only if the joint band of the double-team by another teammate excludes zero, in the positive direction, at least at one instant between 1.5 and 3 s."""))
cells.append(code("""split = pd.concat([duel.double_team_split(m, K[K.match_id == m], K[K.match_id == m][["key"]].merge(C[["key", "mate_id"]], on="key").mate_id.to_numpy())
                   for m in P], ignore_index=True)
C8 = C.merge(split, on="key")
print("check without groups:", f"double-team by the second defender within 3 s {C8.t_by_mate.notna().mean():.0%}, by another teammate {C8.t_by_other.notna().mean():.0%}, "
      f"by either {(C8.t_by_mate.notna() | C8.t_by_other.notna()).mean():.0%} (notebook 05, on all teammates: {C8.t_double.notna().mean():.0%})")
SPLIT = {"by_mate": ("double-team by the second defender", "pp", [], lambda d, t: 100.0 * (d.t_by_mate <= t)),
         "by_other": ("double-team by another teammate", "pp", [], lambda d, t: 100.0 * (d.t_by_other <= t))}
S8 = {v: summarise(*run(C8, covs, specs=SPLIT)) for v, covs in VERSIONS.items()}
m8, a8 = S8["with carrier speed"][0], S8["without carrier speed"][0]
print(f"joint critical value over 12 estimates: {S8['with carrier speed'][1]:.2f}")
rows = []
for name, (label, unit, _, f) in SPLIT.items():
    for t in (1.0, 2.0, 3.0):
        r, a = m8.loc[(name, t)], a8.loc[(name, t)]
        rows.append({"outcome": label, "t (s)": t, "runs back (%)": f(C8[C8.D == 0], t).mean(), "facing (%)": f(C8[C8.D == 1], t).mean(),
                     "facing − runs back (pp)": r.tau, "pointwise 95%": f"{r.low:+.1f} … {r.high:+.1f}",
                     "joint 95%": f"{r.joint_low:+.1f} … {r.joint_high:+.1f}", "without carrier speed": f"{a.tau:+.1f} ({a.low:+.1f} … {a.high:+.1f})"})
display(pd.DataFrame(rows).set_index(["outcome", "t (s)"]).round(1))
print("double-team by another teammate, every instant (with carrier speed):")
display(m8.loc["by_other"][["tau", "low", "high", "joint_low", "joint_high"]].round(2))
ok = any(m8.loc[("by_other", t)].joint_low > 0 for t in (1.5, 2.0, 2.5, 3.0))
print(f"reading rule: {'the extra help comes from teammates who were farther away' if ok else 'NOT shown that the extra help comes from farther teammates'}")
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.axhspan(-5, 5, color="#eeeeee", zorder=0); ax.axhline(0, color=viz.INK, lw=0.8)
for name, col, dx in [("by_mate", viz.GRAY, -0.03), ("by_other", viz.RED, 0.03)]:
    m = m8.loc[name]; t = m.index.to_numpy(float) + dx
    ax.fill_between(t, m.joint_low, m.joint_high, color=col, alpha=0.15, lw=0)
    ax.vlines(t, m.low, m.high, color=col, lw=1.2)
    ax.plot(t, m.tau, color=col, lw=2.2, marker="o", ms=4, label=SPLIT[name][0])
ax.set(xlabel="seconds from the start", ylabel="facing − runs back (pp)", title="who brings the extra double-teams (shaded: joint band over 12 estimates)")
ax.legend(fontsize=8, loc="upper left")
plt.show()"""))
cells.append(md("""**Reading.**
- **Check without groups**: double-team by the second defender in 15% of duels, by another teammate in 21%, by either in 34%, the same share as the double-team of notebook 05.
- **By the second defender: no difference** (from −0.1 to +3.6 points; every interval includes zero).
- **By another teammate: about +10 points from 1.5 s on** (raw shares at 3 s: 18% of the runs-back duels, 30% of the facing ones; in the same context +10.4 at 1.5 s and +9.8 at 3 s). Without the carrier speed it is the same or slightly larger (about +11 points).
- **Reading rule of the plan: met, but at the limit.** The joint band over the 12 estimates excludes zero at 1.5 s (+0.7 … +20.1) and at 2.5 s (+0.3 … +21.4) and just includes it at 2 s (−0.1) and 3 s (−1.1); the pointwise intervals exclude zero from 1 s on.

So almost all of the double-team difference of notebook 05 comes from teammates **other than the nearest one**, with a margin that is real but thin.

## Conclusion (end of the analyses)
When the first defender retreats **facing the play** instead of running back, in the same situation:
- the attack does **not** gain fewer metres (notebook 04);
- a teammate reaches the carrier about **10 points** more often (notebook 05, robust to the joint band, the placebo, the grid of thresholds and the nearest teammate);
- that help comes mostly from **teammates who were farther away**, while the nearest one behaves in the same way (this notebook, at the limit of the joint band);
- the carrier releases the ball sooner and a little more often **through the lines** (about +5 points within 3 s, robust in sign but not to the joint band of notebook 05).

All are associations in two matches. The sections of notebooks 05 and 07 marked "added after the results" were suggested by earlier results and are declared as such in the plan."""))

cells.append(md("""## Results saved for the summary (notebook 08)"""))
cells.append(code("""RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
def tidy(tab, section, version, specs):
    d = tab.reset_index()[["measure", "t", "tau", "low", "high", "joint_low", "joint_high"]].copy()
    d.insert(0, "section", section); d.insert(0, "notebook", "06")
    d["label"] = d.measure.map({k: v[0] for k, v in specs.items()}); d["unit"] = d.measure.map({k: v[1] for k, v in specs.items()})
    d["version"] = version
    return d
out = pd.concat([tidy(main, "7", "with carrier speed", SPECS), tidy(alt, "7", "without carrier speed", SPECS),
                 tidy(m8, "8", "with carrier speed", SPLIT), tidy(a8, "8", "without carrier speed", SPLIT)], ignore_index=True)
out.to_csv(RESULTS / "06_second.csv", index=False)
print(f"{len(out)} rows saved to results/06_second.csv")"""))

nb.cells = cells
path = str(NB / "06_second_defender.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
