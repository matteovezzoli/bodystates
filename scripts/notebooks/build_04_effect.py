from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 04 · Delay or run back: **the effect** (part 3b)

**The question.** When the first defender retreats in front of the ball carrier, is staying **facing the play** (delaying) instead of **running back** associated with a **slower** attack in the following seconds, in similar situations?

The plan was written and approved **before** looking at the data: `docs/PLAN_3B.md`. Order of work:
1. ~~grid of choices and reading rule~~ (plan);
2. ~~body thresholds from the validation~~ (notebook 02, section 7c: **60°/120°**);
3. ~~duel duration → horizon H~~ (sections 2–3);
4. outcomes, controls, placebo, specification curve (sections 6–13).

Sections 1–5 do not use any outcome: they only look at how long a duel lasts and at the thresholds of the plan, on all episodes together, without separating defenders who delay from those who run back."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from bodystates import match, paths, retreat, viz

viz.style()
pd.set_option("display.precision", 2)"""))

cells.append(md("""## 1. The main specification
Every choice has a main value fixed **without looking at the outcomes** (plan, section "Main specification"):

| Choice | Main value | Where it comes from |
|---|---|---|
| Body thresholds (sideways / backward) | **60° / 120°** | validation v2: the combination that agrees most with the author's labels (42 cases out of 45, against 40 and 37) |
| Window that decides the group | **0.4 s** | same as the run and chest windows of the tool |
| Minimum speed to "retreat" | **1.5 m/s** | central value |
| Angle of the run towards one's own goal | **60°** | central value |
| Maximum distance from the carrier | **15 m** | central value |
| Horizon H | **from this notebook** | 75th percentile of the duration of the duels |

The episodes are those of notebook 03, with these values."""))

cells.append(code("""eps = []
for m in paths.POSE_MATCHES:
    e = retreat.episodes(m)
    ev = match.events(m)
    pp = ev[ev.event_type == "player_possession"][["event_id", "pose_start", "pose_end", "end_type"]]
    eps.append(e.merge(pp.rename(columns={"event_id": "possession_id"}), on="possession_id", how="left"))
E = pd.concat(eps, ignore_index=True)
print(f"{len(E)} episodes · carrier's possession found for {E.pose_end.notna().sum()}")
E.group.value_counts().rename("episodes").to_frame()"""))

cells.append(md("""## 2. How long a duel lasts
**Definition (from the plan).** The duration of a duel is the time between the **start of the episode** (the first defender starts retreating) and the moment the **carrier releases the ball**, i.e. the end of his possession in the SkillCorner events: pass, shot, possession lost, clearance or foul suffered. It is measured on **all** episodes together, including those without pose at the start: the duration is used to choose the horizon and must not depend on the comparison between the groups."""))

cells.append(code("""END = {"pass": "pass", "possession_loss": "possession lost", "shot": "shot", "clearance": "clearance",
       "foul_suffered": "foul suffered", "unknown": "not given"}
E["duel_s"] = (E.pose_end - E.start + 1) / 25
E["end_label"] = E.end_type.map(END)
q = E.duel_s.quantile([0.25, 0.5, 0.75, 0.9])
print("duration of the duel (s): 25th perc. {:.2f} · median {:.2f} · 75th perc. {:.2f} · 90th perc. {:.2f}".format(*q))
print(f"under 1 s: {(E.duel_s < 1).mean():.0%} · over 3 s: {(E.duel_s > 3).mean():.0%}")
print(f"retreat: median {E.seconds.median():.2f} s · after the retreat, before the carrier releases the ball: median {(E.duel_s - E.seconds).median():.2f} s · "
      f"retreat for at least half of the duel: {(E.seconds / E.duel_s >= 0.5).mean():.0%}")
(E.groupby("end_label").duel_s.agg(episodes="size", median_s="median")
   .assign(share=lambda d: (100 * d.episodes / d.episodes.sum()).round(1).astype(str) + "%")
   .sort_values("episodes", ascending=False))"""))

cells.append(code("""fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", gridspec_kw={"width_ratios": (1, 1.25)})
ax = axs[0]
ax.hist(E.duel_s.clip(upper=8), bins=np.arange(0, 8.25, 0.25), color=viz.BLUE, alpha=0.8)
p75 = E.duel_s.quantile(0.75)
ax.axvline(p75, color=viz.RED, lw=2)
ax.text(p75 + 0.1, ax.get_ylim()[1] * 0.9, f"75th percentile\\n{p75:.2f} s", color=viz.RED, fontsize=9)
ax.set(xlabel="seconds from the start of the episode until the carrier releases the ball (8+ s at the end)",
       ylabel="episodes", title="how long a duel lasts")
ax.xaxis.label.set_size(8)

# examples: 12 episodes drawn at random
ax = axs[1]
ex = E.sample(12, random_state=11).sort_values("duel_s").reset_index(drop=True)
col = {"pass": viz.BLUE, "possession lost": viz.RED, "shot": "#2f7d4f", "clearance": viz.GRAY,
       "foul suffered": viz.GRAY, "not given": viz.GRAY}
for i, r in ex.iterrows():
    ax.barh(i, r.duel_s, color="#dcdbd3", height=0.6)
    ax.barh(i, r.seconds, color=viz.INK, height=0.25)
    ax.scatter(r.duel_s, i, color=col[r.end_label], s=40, zorder=3)
    ax.text(r.duel_s + 0.1, i, r.end_label, va="center", fontsize=8, color=col[r.end_label])
ax.axvline(3, color=viz.RED, lw=1, ls="--")
ax.set_yticks(range(len(ex)), [f"{r.defender} ({r.role})" for r in ex.itertuples()], fontsize=8)
ax.set(xlabel="seconds from the start of the episode", xlim=(0, max(6, ex.duel_s.max() + 1.2)),
       title="12 random duels: black bar = the defender retreats · end = the carrier releases the ball")
ax.title.set_size(9)
plt.show()"""))

cells.append(md("""**Reading.** A duel lasts a median of just under 2 seconds (1.88 s). The first defender retreats for a median of 1 s (black bar) and the carrier releases the ball a median of half a second after the retreat ends: in two duels out of three the defender retreats for at least half of the duel. One in five ends within 1 s, one in four lasts more than 3 s. Almost four duels out of five end with a **pass**; about one in seven with **possession lost**, few with a shot. (These numbers are on all episodes together: they say nothing about who delays and who runs back.)"""))

cells.append(md("""## 3. The horizon H
**Rule (from the plan):** the 75th percentile of the duration of the duels, rounded to the half second and bounded between 1 and 3 s. The horizon thus covers three duels out of four until their end."""))

cells.append(code("""p75 = E.duel_s.quantile(0.75)
H = float(np.clip(np.round(p75 * 2) / 2, 1, 3))
print(f"75th percentile: {p75:.2f} s  ->  H = {H:.1f} s")
print("Stability (same rule):")
print(f"  without the episodes without pose: {E[E.group != 'unknown'].duel_s.quantile(0.75):.2f} s")
for m, g in E.groupby("match_id"):
    print(f"  match {m}: {g.duel_s.quantile(0.75):.2f} s")"""))

cells.append(md("""**Reading.** The 75th percentile is 3.08 s: rounded to the half second it gives **H = 3 s**, which is also the upper bound of the rule. The value does not change when removing the episodes without pose nor when looking at the two matches separately (3.07 and 3.08 s), so it does not depend on a few particular cases.

What it means in practice: the main outcome looks at **the 3 seconds from the start of the episode**. If the carrier passes the ball earlier, we keep following the ball controlled by the attack until 3 s, as set in the plan. The other horizons of the grid (1, 1.5, 2, 2.5 s) stay in the specification curve.

**The main specification is now complete:** 60°/120°, 0.4 s, 1.5 m/s, 60°, 15 m, **H = 3 s**."""))

cells.append(md("""## 4. The thresholds of the plan, one by one
Before computing any outcome, we re-checked **all** the thresholds of the plan with new analyses. The rules of the plan still hold: **no outcome** is computed here, and there is no comparison between defenders who delay and those who run back on what happens next. We only look at the data that define the episodes: angles, speeds, distances, durations, pass lengths.

For each threshold: what it is, why it has that value, what the data say, verdict."""))
cells.append(code("""from bodystates import states
from bodystates.geometry import angdiff
P = paths.POSE_MATCHES
D = pd.concat([retreat.first_defender_frames(m) for m in P])          # first defender within 15 m, every frame
R = D[D.retreating]                                                      # ... while retreating (main specification)
EP = pd.concat([retreat.episodes(m) for m in P]).reset_index(drop=True)
fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
def lines(ax, xs, main):
    for x in xs:
        ax.axvline(x, color=viz.RED if x == main else viz.GRAY, lw=2 if x == main else 1, ls="-" if x == main else "--")
ax = axs[0, 0]; ax.hist(R.chest_vs_run.abs().dropna(), bins=np.arange(0, 185, 5), color=viz.BLUE)
lines(ax, [45, 60, 75, 105, 120, 135], None); [ax.axvline(x, color=viz.RED, lw=2) for x in (60, 120)]
ax.set(title="A · chest–run angle while retreating", xlabel="degrees (0 = runs chest first, 180 = backwards)", ylabel="frames")
ax = axs[0, 1]; ax.hist(D[D.run_vs_own_goal <= 60].speed.dropna().clip(upper=10), bins=np.arange(0, 10.25, 0.25), color=viz.BLUE)
lines(ax, [1.0, 1.5, 2.0], 1.5); ax.set(title="C · speed of the first defender towards goal", xlabel="m/s", ylabel="frames")
ax = axs[0, 2]; ax.hist(D[D.speed >= 1.5].run_vs_own_goal.dropna(), bins=np.arange(0, 185, 5), color=viz.BLUE)
lines(ax, [45, 60, 75], 60); ax.set(title="D · direction of the run relative to one's own goal", xlabel="degrees (0 = straight towards goal)", ylabel="frames")
E20 = pd.concat([retreat.episodes(m, max_dist=20.0) for m in P])
ax = axs[1, 0]; ax.hist(E20.dist_m, bins=np.arange(0, 20.5, 0.5), color=viz.BLUE)
lines(ax, [10, 15, 20], 15); ax.set(title="E · distance from the carrier at the start", xlabel="metres", ylabel="episodes")
ax = axs[1, 1]; ax.hist(E.duel_s.clip(upper=8), bins=np.arange(0, 8.25, 0.25), color=viz.BLUE)
lines(ax, [1, 1.5, 2, 2.5, 3], 3); ax.set(title="F · duration of the duel (section 2)", xlabel="seconds", ylabel="episodes")
ev = pd.concat([match.events(m) for m in P])
passes = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass")]
ax = axs[1, 2]; ax.hist(passes.pass_distance.dropna(), bins=np.arange(0, 62, 1), color=viz.BLUE)
lines(ax, [15, 25, 30], 30); ax.set(title="G · length of completed passes", xlabel="metres (orange: 30 m, SkillCorner «long»; grey: 15 m and the former 25 m)", ylabel="passes")
for a in axs.ravel(): a.title.set_size(10); a.xaxis.label.set_size(8)
plt.show()"""))

cells.append(md("""In the figures the **orange** line is the main value, the dashed grey lines the other values of the grid.

### A. Body thresholds: 60° / 120°
**What it is.** If the angle between chest and run is below 60° the defender runs **forward**, between 60° and 120° he moves **sideways**, beyond 120° **backward**.
**Why.** It splits the possible half turn into three equal parts. Validation v2 confirmed it: 42 cases out of 45 with the author's labels, against 40 with 45°/135° and 37 with 75°/105°."""))
cells.append(code("""rows = []
for side, back in ((45.0, 135.0), (75.0, 105.0)):
    alt = pd.concat([retreat.episodes(m, side=side, back=back) for m in P])
    j = EP[["key", "group"]].merge(alt[["key", "group"]], on="key", suffixes=("", "_alt"))
    k = j[(j.group != "unknown") & (j.group_alt != "unknown")]
    rows.append({"thresholds": f"{side:.0f}°/{back:.0f}°", "same episodes": f"{len(j)}/{len(EP)}",
                 "facing": int((alt.group == "facing").sum()), "runs back": int((alt.group == "runs back").sum()),
                 "same group as 60°/120°": f"{(k.group == k.group_alt).mean():.0%}",
                 "facing → runs back": int(((k.group == "facing") & (k.group_alt == "runs back")).sum()),
                 "runs back → facing": int(((k.group == "runs back") & (k.group_alt == "facing")).sum())})
display(pd.DataFrame(rows).set_index("thresholds"))
# noise: how much the chest angle oscillates in the first 0.4 s of an episode
spreads, same = [], []
for r in EP.itertuples():
    seg = D[(D.match_id == r.match_id) & (D.player_id == r.defender_id) & D.frame.between(r.start, r.end)].sort_values("frame")
    v = seg.chest_vs_run.abs().to_numpy()[:10]
    v = v[np.isfinite(v)]
    if len(v) >= 5:
        spreads.append(np.median(np.abs(v - np.median(v))))
    mv = seg.move.astype(str)
    kn = mv[mv.isin(["forward", "sideways", "backward"])]
    if r.group != "unknown" and len(kn) >= 7:
        same.append(("runs back" if (kn == "forward").mean() > 0.5 else "facing") == r.group)
print(f"oscillation of the chest in the first 0.4 s: median {np.median(spreads):.1f}°, 75th percentile {np.percentile(spreads, 75):.1f}°")"""))
cells.append(md("""**What the data say.**
- The chest–run angle **has no natural "valleys"** (figure A): it decreases steadily from 0° towards 150° with a small rise near 180° (backpedalling defenders). No threshold is "obvious" from the data: this is why the validation by eye is needed.
- The thresholds **do not change the episodes**, only the group, and always in the expected direction: with 45°/135° (easier to be "sideways") 58 runs back become facing; with 75°/105° 45 facing become runs back; never the opposite. 89–92% of the episodes stay in the same group.
- The measurement noise is small: in the first 0.4 s the chest angle oscillates by a median of about 5° (8° at the 75th percentile), much less than the 15° separating the thresholds of the grid. What moves the cases is the threshold, not the noise.

**Verdict: confirmed.**"""))

cells.append(md("""### B. Window that decides the group: 0.4 s
**What it is.** The group (facing or runs back) is decided on the first 0.4 s of the episode, which is also the minimum duration of an episode. At least 7 frames out of 10 with the body visible are needed, and the majority decides.
**Why.** It is the same window the tool uses for the direction of the run, about two steps. Deciding at the start avoids using what happens later."""))
cells.append(code("""kk = EP[EP.group != "unknown"]
fwd = 1 - kk.share_sideways - kk.share_backward
print(f"clear first 0.4 s (at least 80% of the same mode): {((fwd <= 0.2) | (fwd >= 0.8)).mean():.0%} · mixed (30–70%): {fwd.between(0.3, 0.7).mean():.0%}")
print(f"group of the first 0.4 s equal to the group over the whole episode: {np.mean(same):.0%} of {len(same)}")
print(f"without enough pose (fewer than 7 frames out of 10): {(EP.group == 'unknown').mean():.1%}")"""))
cells.append(md("""**What the data say.** In 93% of the episodes the first 0.4 s are clear-cut: the defender almost always does the same thing, and the majority rule really decides only in 7% of the cases. In 89% the group decided at the start is the same one would get by looking at the whole episode: the way of retreating usually does not change along the way. 6.6% of the episodes are left without enough pose.

**Verdict: confirmed.**"""))

cells.append(md("""### C. Minimum speed to "retreat": 1.5 m/s
**What it is.** The first defender retreats only if he moves at least at 1.5 m/s.
**Why.** Below this speed one walks: a normal walking pace is about 1.3–1.5 m/s."""))
cells.append(code("""S_all = pd.concat([states.body_states(m) for m in P])
S_all = S_all[~S_all.is_gk].sort_values(["match_id", "player_id", "frame"])
rd, sp = S_all.run_deg.to_numpy(float), S_all.speed.to_numpy(float)
f, pid = S_all.frame.to_numpy(), S_all.player_id.to_numpy()
ok = (pid[5:] == pid[:-5]) & (f[5:] == f[:-5] + 5)
jit = pd.DataFrame({"speed": sp[5:][ok], "change_of_direction": np.abs(angdiff(rd[5:], rd[:-5]))[ok]}).dropna()
jit["band"] = pd.cut(jit["speed"], [0.5, 1, 1.5, 2, 3, 5, 12])
c = D[D.run_vs_own_goal <= 60].speed.dropna()
print(f"frames of the first defender moving towards his own goal below 1.5 m/s: {(c < 1.5).mean():.0%}")
jit.groupby("band", observed=True)["change_of_direction"].median().round(1).rename("median change of direction in 0.2 s (°)").to_frame()"""))
cells.append(md("""**What the data say.** The speed of the first defender towards his own goal is distributed continuously (figure C): 15% of the frames fall below 1.5 m/s. The direction of the run **is stable even at low speed** (it changes by about 2° in 0.2 s in every band): so 1.5 m/s is **not** needed to remove measurement noise, it is a football choice, i.e. excluding players who walk. This is how it should be stated in the README.

**Verdict: confirmed, with the correct motivation** (walking ≠ retreating, not a limit of the measurement)."""))

cells.append(md("""### D. Direction of the run towards one's own goal: within 60°
**What it is.** The defender retreats if he runs in a direction within 60° of his own goal.
**Why.** At 60° at least half of the speed goes towards the goal (the cosine of 60° is 0.5): he moves more towards the goal than sideways."""))
cells.append(code("""G = pd.DataFrame([{"maximum angle": f"{a}°", **pd.concat([retreat.episodes(m, max_angle=float(a)) for m in P]).group.value_counts().to_dict()}
                  for a in (45, 60, 75)]).set_index("maximum angle")
G[["facing", "runs back", "unknown"]]"""))
cells.append(md("""**What the data say.** The directions of the defenders' runs are distributed almost uniformly (figure D): there is no natural cut, 60° remains a convention with a precise meaning. Widening the angle adds almost only **runs back** episodes (runs across, in which the chest goes where one runs), while the facing ones change little: this is the reason not to go beyond 60°, otherwise lateral covering runs, which are not "retreating in front of the carrier", come in.

**Verdict: confirmed.**"""))

cells.append(md("""### E. Maximum distance from the carrier: 15 m
**What it is.** The first defender is the defender between the carrier and his own goal closest to the carrier, if within 15 m.
**Why.** Beyond a certain distance there is no duel any more."""))
cells.append(code("""E20["band"] = pd.cut(E20.dist_m, [0, 5, 10, 15, 20])
E20.groupby("band", observed=True).agg(episodes=("key", "size"),
                                        without_pose=("group", lambda g: f"{(g == 'unknown').mean():.0%}"))"""))
cells.append(md("""**What the data say.** At the start of the episode the first defender is a median of 6.7 m from the carrier and three episodes out of four start within 10 m. Widening to 20 m, the episodes go from 579 to 614: those starting between 15 and 20 m are 53, with missing pose more often (11% against 5–9% closer). They are defenders far from the carrier and from the camera.

**Verdict: confirmed.**"""))

cells.append(md("""### F. Horizon H: 3 s
Fixed in section 3 with the rule of the plan (75th percentile of the duration of the duels). The grid from 1 to 3 s covers the central part of the distribution (figure F)."""))
cells.append(code("""pd.DataFrame({"H (s)": [1, 1.5, 2, 2.5, 3], "duels already over": [f"{(E.duel_s <= h).mean():.0%}" for h in (1, 1.5, 2, 2.5, 3)]}).set_index("H (s)")"""))
cells.append(md("""**Verdict: confirmed.**

### G. Long pass (control 3 only): 25 m
**What it is.** In control 3 the episodes with a pass longer than 25 m within H are removed, to see whether the result depends on long balls.
**Why.** It was a convention."""))
cells.append(code("""pdist = passes.pass_distance.dropna()
print(f"completed passes in the two matches: {len(pdist)} · over 25 m: {(pdist > 25).mean():.0%} · over 30 m: {(pdist > 30).mean():.0%}")
passes.groupby("pass_range").pass_distance.agg(["min", "max", "count"]).round(1).rename_axis("SkillCorner category")"""))
cells.append(md("""**What the data say.** SkillCorner already classifies passes: **short** up to 15 m, **medium** from 15 to 30 m, **long** beyond 30 m. Our 25 m falls in the middle of the "medium" ones and does not correspond to anything in the data.

**Verdict: changed (24 November, before the outcomes).** SkillCorner's definition is used, i.e. **long pass = "long" pass, beyond 30 m**: it is the same for anyone using these data and not a threshold we invented. The change is declared in the plan."""))

cells.append(md("""### H. Difference "small in practice": 1 m
**What it is.** A difference between the groups below 1 m is considered small even if it were statistically clear.
**Why.** It was a convention to be revisited: it had to be tied to a distance that matters in football."""))
cells.append(code("""v = EP.c_speed.median()
print(f"median speed of the carrier at the start of the episode: {v:.2f} m/s -> 1 m = {1 / v:.2f} s of his run")
print(f"median defender–carrier distance at the start of the episode: {EP.dist_m.median():.1f} m")"""))
cells.append(md("""**What the data say.** The carrier runs at a median of about 3.4 m/s: **1 m is about a third of a second of his run**, roughly one stride, and about a sixth of the typical distance between defender and carrier (6.7 m). As a threshold of "small" it makes sense. A difference of this size, however, is at the limit of what the sample can detect (plan: "differences of the order of one metre").

**Verdict: confirmed, with the motivation** (1 m ≈ a third of a second of the carrier's run)."""))

cells.append(md("""### I. Minimum number of episodes for the specification curve: 30 per group
**What it is.** In the specification curve, combinations with fewer than 30 episodes in one of the groups are flagged and do not count.
**What the data say.** Counting only the episodes, without outcomes, in all 243 threshold combinations (the 1,215 of the grid are these times 5 horizons, and the horizon does not change the episodes):"""))
cells.append(code("""import itertools
rows = []
for (side, back), w, sp_, ang, dist in itertools.product([(45.0, 135.0), (60.0, 120.0), (75.0, 105.0)], [5, 10, 15],
                                                         [1.0, 1.5, 2.0], [45.0, 60.0, 75.0], [10.0, 15.0, 20.0]):
    g = pd.concat([retreat.episodes(m, side=side, back=back, window=w, min_speed=sp_, max_angle=ang, max_dist=dist)
                   for m in P]).group.value_counts()
    rows.append({"facing": g.get("facing", 0), "runs back": g.get("runs back", 0)})
GR = pd.DataFrame(rows)
print(f"combinations with at least 30 episodes in both groups: {((GR.facing >= 30) & (GR['runs back'] >= 30)).sum()} of {len(GR)}")
GR.describe().loc[["min", "50%", "max"]].astype(int)"""))
cells.append(md("""**Verdict: confirmed.** Every combination passes the minimum (the smallest has 43 facing episodes), so the whole curve can be read.

## 5. Summary of the thresholds

| Threshold | Value | Verdict |
|---|---|---|
| A. Body (sideways / backward) | 60° / 120° | confirmed: validation 42/45, measurement noise ~5° |
| B. Group window | 0.4 s | confirmed: 93% clear-cut cases, 89% equal over the whole episode |
| C. Minimum speed | 1.5 m/s | confirmed, but it is a football choice (walking), not a measurement one |
| D. Direction towards goal | 60° | confirmed: beyond it, lateral runs come in |
| E. Distance from the carrier | 15 m | confirmed: median 6.7 m, beyond 15 m few cases and less pose |
| F. Horizon | 3 s | confirmed (section 3) |
| G. Long pass (control 3) | 25 m → **30 m** | **changed**: SkillCorner's "long" definition (decided on 24 November) |
| H. Small difference | 1 m | confirmed: ≈ a third of a second of the carrier's run |
| I. Minimum for the curve | 30 episodes | confirmed: all 243 combinations pass it |

None of these checks used the outcomes. **24 November: all thresholds confirmed, with the change to 30 m.** The specification is final."""))

cells.append(md("""## 6. Step 4a: the "ruler" of the main outcome
Before comparing the groups we check that the measurement is right. **Here the group (facing or runs back) never appears**: we only look at the measured metres, on all episodes together and on examples drawn at random.

**What it measures** (`bodystates/outcomes.py`, rules of the plan): starting from the carrier at the start of the episode, we follow the ball while the attack controls it, for at most **3 s**:
- if the carrier keeps the ball, we follow him;
- if he completes a pass to a teammate within the 3 s, we follow the teammate;
- if a pass is still in the air when time runs out, we stop where it was played;
- if the ball is lost (unsuccessful pass, possession lost, shot, clearance, foul suffered, or the next possession belongs to the other team), we stop at the **last controlled point**; a pass labelled unsuccessful stops the chain even if a teammate later gets the ball back.

**Outcome = metres gained towards goal** between the carrier at the start and the last controlled point. Lower = the attack was slowed down more.

**Tests on hand-built scenes** (`tests/test_outcomes.py`, all passing): the carrier keeps the ball beyond 3 s; completed pass and teammate followed until 3 s; pass still in the air; ball lost and then regained (it counts only until the loss); unsuccessful pass and shot; two passes in a row with the start in the middle of a possession; the alternative rule of the section below."""))
cells.append(code("""from bodystates import outcomes
O = pd.concat([outcomes.controlled_gain(m, retreat.episodes(m), 3.0) for m in P], ignore_index=True)
print(f"episodes: {len(O)} · missing positions: {O.gain_m.isna().sum()} · first and last player in possession seen by the camera: {O.seen.mean():.0%}")
print(f"completed passes within the 3 s: {O.n_passes.value_counts().sort_index().to_dict()} · long pass (over 30 m) within the 3 s: {O.long_pass.sum()}")
print("metres gained, all episodes together: median {:.1f} · 25th–75th percentile {:.1f}–{:.1f} · min {:.1f} · max {:.1f}".format(
      O.gain_m.median(), *O.gain_m.quantile([0.25, 0.75]), O.gain_m.min(), O.gain_m.max()))
O.stop.value_counts().rename("episodes").to_frame().assign(share=lambda d: (100 * d.episodes / d.episodes.sum()).round(0).astype(int).astype(str) + "%").rename_axis("why the chain stops")"""))
cells.append(md("""### Ten episodes drawn at random
Each panel is one episode, with the attack to the right. **Black circle**: the carrier at the start. **Black lines**: players carrying the ball. **Dashed blue arrows**: completed passes. **Orange star**: the last point where the attack controls the ball. **Grey square**: the first defender at the start (without saying how he is oriented). The orange arrow at the bottom measures the metres gained."""))
cells.append(code("""L, W = match.pitch_size(P[0])
ex = O.sample(10, random_state=24).reset_index(drop=True)
fig, axs = plt.subplots(2, 5, figsize=(16, 6.6), layout="constrained")
for k, (ax, o) in enumerate(zip(axs.ravel(), ex.itertuples())):
    viz.chain_panel(ax, o, length=L, width=W, title=f"{k + 1}. {o.stop} · {o.n_passes} pass. · until {o.last_s:.1f} s")
plt.show()"""))
cells.append(md("""### The extreme cases
The highest and lowest values are where an error would show immediately: we look at them one by one."""))
cells.append(code("""ext = pd.concat([O.nlargest(3, "gain_m"), O.nsmallest(3, "gain_m")]).reset_index(drop=True)
fig, axs = plt.subplots(2, 3, figsize=(13, 6.8), layout="constrained")
for ax, o in zip(axs.ravel(), ext.itertuples()):
    viz.chain_panel(ax, o, length=L, width=W, title=f"{o.stop} · {o.n_passes} pass. · until {o.last_s:.1f} s")
plt.show()"""))
cells.append(md("""**Reading.** No missing positions and plausible reasons for stopping: in about half of the episodes the attack still controls the ball after 3 s, in one out of four a pass is in the air when time runs out, in about one out of five the ball is lost or the pass is unsuccessful. In 3 seconds the attack gains a median of about 5 m, consistent with a carrier running at about 3.4 m/s but not always straight towards goal. In the examples the star falls where it should: on the teammate who received, on the point where a pass in flight was played, on the last touch before a loss. The extreme cases (about +30 and −20 m) are long passes completed forwards or backwards, not measurement errors."""))
cells.append(md("""### A rule to declare: unsuccessful pass, then the ball goes back to the attack
The plan says that when the ball is lost the chain stops, but it did not say what to do when SkillCorner labels a pass as **unsuccessful** (it does not reach the intended teammate) and the ball then goes back to the attack anyway. We chose to **stop** (the prudent choice). Here we measure how much this choice matters."""))
cells.append(code("""rows = []
for m in P:
    ev = match.events(m)
    poss = ev[ev.event_type == "player_possession"].sort_values("pose_start").reset_index(drop=True)
    for r in O[O.key.str.startswith(f"{m}:") & (O.stop == "unsuccessful pass")].itertuples():
        pl, a, b = r.steps[-1][:3]
        p = poss[(poss.player_id == pl) & (poss.pose_end == b)].iloc[0]
        nxt = poss[poss.pose_start > p.pose_end].head(1)
        start = int(r.key.split(":")[2])
        rows.append({"afterwards": "the attack gets it back" if nxt.team_id.iat[0] == p.team_id else "the other team takes it",
                     "within_3_s": bool(nxt.pose_start.iat[0] <= start + 75),
                     "wait_s": (nxt.pose_start.iat[0] - p.pose_end) / 25, "restart": nxt.start_type.iat[0]})
X = pd.DataFrame(rows)
print(f"chains stopped by an unsuccessful pass: {len(X)}")
print(X.groupby("afterwards").agg(cases=("within_3_s", "size"), within_the_3_s=("within_3_s", "sum"), median_wait_s=("wait_s", "median")))
print("how the attack restarts when it gets the ball back:", X[X.afterwards == "the attack gets it back"].restart.value_counts().to_dict())
O_alt = pd.concat([outcomes.controlled_gain(m, retreat.episodes(m), 3.0, keep_if_regained=True) for m in P], ignore_index=True)
cmp = O[["key", "gain_m"]].merge(O_alt[["key", "gain_m"]], on="key", suffixes=("", "_alternative"))
diff = cmp[(cmp.gain_m - cmp.gain_m_alternative).abs() > 1e-9]
print(f"\\nWith the alternative rule (continue if a teammate regains the ball within 3 s) {len(diff)} episodes out of {len(cmp)} change; "
      f"median of all: {O.gain_m.median():.1f} m against {O_alt.gain_m.median():.1f} m")
diff.round(1)"""))
cells.append(md("""**Reading.** Of the 64 unsuccessful passes that stop the chain, in 44 the ball goes to the other team: a real loss. In the other 20 the ball goes back to the attack, but mostly **several seconds later** (median wait 5 s), in 7 cases clearly after a stoppage (5 throw-ins, a corner, a goal kick): it is no longer the action of the duel, and with the ball out of play the plan already says to stop. Only in **3 cases** does a teammate get the ball back within the 3 s, as after a deflection. With the alternative rule only those 3 episodes out of 579 change, by about 4 m each, and the median does not move.

**Decision:** the prudent rule is kept (consistent with "ball out of play → stop"); the alternative rule enters the controls of step 4c (`keep_if_regained=True`) and is declared in the README.

**The ruler measures well.** Next step (4b): the main estimate, i.e. the facing − runs back difference in similar situations, with its interval."""))

cells.append(md("""## 7. Step 4b, first part: balance and overlap (no outcomes)
Before estimating the facing − runs back difference we look **only at the group *D* and the covariates *X***, never at the outcome *Y*. Two questions:
1. **Balance**: in which situations are the two groups? Measured with the standardised mean difference (SMD = difference of the means divided by the pooled standard deviation) and with the variance ratio. Rule of thumb (Rubin, 2001): regression adjustment is reliable if |SMD| < 0.25 and the variance ratio is between 0.5 and 2.
2. **Overlap**: for every episode, the probability of being facing given the situation, the *propensity score* e(X), estimated with a logistic regression of *D* on the (standardised) covariates and the match. If for some episodes e(X) is close to 0 or 1, the linear regression has to extrapolate there.

**Covariates** (plan, all measured at time zero or before): defender–carrier distance, carrier speed towards goal, carrier distance from goal, teammates behind the first defender, **carrier acceleration** towards goal between 0.4 s before and time zero (`retreat.ACCEL_FRAMES`), match. Estimators in `bodystates/stats.py` (numpy, with tests)."""))
cells.append(code("""from bodystates import stats
K = EP[EP.group != "unknown"].copy()
K["D"] = (K.group == "facing").astype(int)
XC = {"dist_m": "defender–carrier distance (m)", "c_speed_to_goal": "carrier speed towards goal (m/s)",
      "c_dist_to_goal_m": "carrier distance from goal (m)", "cover_behind": "teammates behind the defender",
      "c_accel": "carrier acceleration in the 0.4 s before (m/s²)"}
f1, f0 = K[K.D == 1], K[K.D == 0]
bal = pd.DataFrame({"facing (mean)": [f1[c].mean() for c in XC], "runs back (mean)": [f0[c].mean() for c in XC],
                    "SMD": [stats.smd(f1[c], f0[c]) for c in XC],
                    "variance ratio": [f1[c].var() / f0[c].var() for c in XC]}, index=list(XC.values()))
bal.loc["match 1925299 (share)"] = [(f1.match_id == 1925299).mean(), (f0.match_id == 1925299).mean(),
                                    stats.smd(f1.match_id == 1925299, f0.match_id == 1925299), np.nan]
print(f"episodes: {len(K)} ({K.D.sum()} facing, {(1 - K.D).sum()} runs back)")
bal.round(2)"""))
cells.append(code("""Z = K.copy()
for c in XC:
    Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
M, names = stats.design(Z, list(XC), ["match_id"])
b_ps = stats.logit(Z.D, M)
K["e"] = stats.predict_logit(b_ps, M)
display(pd.Series(b_ps, index=names).round(2).rename("coefficient (log-odds per 1 standard deviation)").to_frame())
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), layout="constrained")
for ax, (c, lab) in zip(axs.ravel(), XC.items()):
    bins = np.histogram_bin_edges(K[c], bins=20)
    ax.hist(f0[c], bins=bins, density=True, alpha=0.55, color=viz.GRAY, label="runs back")
    ax.hist(f1[c], bins=bins, density=True, alpha=0.55, color=viz.RED, label="facing")
    ax.set_title(lab, fontsize=9)
ax = axs[1, 2]
bins = np.linspace(0, 1, 41)
ax.hist(K[K.D == 0].e, bins=bins, density=True, alpha=0.55, color=viz.GRAY, label="runs back")
ax.hist(K[K.D == 1].e, bins=bins, density=True, alpha=0.55, color=viz.RED, label="facing")
for x in (0.1, 0.9): ax.axvline(x, color=viz.INK, lw=1, ls="--")
ax.set_title("propensity score e(X): probability of facing", fontsize=9); ax.legend(fontsize=8, frameon=False)
axs[0, 0].legend(fontsize=8, frameon=False)
plt.show()
out = (K.e < 0.1) | (K.e > 0.9)
print("e(X): runs back {:.2f}–{:.2f} · facing {:.2f}–{:.2f}".format(K[K.D == 0].e.min(), K[K.D == 0].e.max(), K[K.D == 1].e.min(), K[K.D == 1].e.max()))
print(f"episodes outside [0.1, 0.9]: {out.sum()} ({K[out].D.sum()} facing, {(1 - K[out].D).sum()} runs back) · on the common support {(~out & (K.D == 1)).sum()} facing and {(~out & (K.D == 0)).sum()} runs back remain")"""))
cells.append(md("""**Reading of the balance.** The two groups are in different situations, as already seen in 3a, but not very different:
- the largest imbalance is the **carrier speed**: defenders who delay face slower carriers (SMD −0.31, just above the 0.25 threshold);
- facing defenders are a little **farther** from the carrier (+0.20) and have a little **fewer teammates behind** (−0.19). The latter is the opposite of what we expected ("with cover behind it is easier to delay"): we note it;
- carrier distance from goal and acceleration are balanced (|SMD| < 0.1); the match almost (−0.15: facing defenders are a bit more frequent in the second match);
- the variance ratios are all between 0.5 and 2.

There is an imbalance, so the raw comparison of the means would be biased and the adjustment is needed. It is, however, **moderate**: regression adjustment is suitable, with attention to the carrier speed, which is also the first variable of the cells of control 1.

**Reading of the overlap.** The logistic regression confirms it: fast carriers and teammates behind make delaying less likely, distance a bit more likely. But e(X) stays **between about 0.08 and 0.71** for everyone: no situation in which one group is (almost) impossible. Only **6 episodes, all runs back,** have e(X) below 0.1, and none above 0.9. The main estimate therefore **will not need to extrapolate much**, at least as far as a linear logistic model can tell. A limit the logistic model hides, however, shows in the figure: against **very fast** carriers (over 6 m/s towards goal) there are 35 runs back and only 3 facing, so there the comparison relies on the straight line. The comparison within cells (control 1) remains the model-free check.

**Rule fixed now, before looking at *Y*** (added to the plan):
- besides the main estimate we **always** report the estimate on the **common support**: same model, without the episodes with e(X) outside [0.1, 0.9] (Crump et al., 2009). Here it removes 6 runs back: 148 facing and 387 runs back remain;
- if the two estimates differ in sign or by more than 1 m (the "small in practice" threshold), we will say that the main estimate depends on extrapolation."""))

cells.append(md("""## 8. The timing check: who reacts to whom? (no outcomes)
**The question.** Defenders who delay face slower carriers (section 7). But perhaps it is the other way round: the carrier is slow **because** the defender delays. In that case the carrier speed would be a **consequence** (a mediator), and controlling for it would remove part of the effect from the estimate. The same holds for the defender–carrier distance: keeping the distance is what a delaying defender does.

**How to check it.** We look at **when** the differences between the two groups appear, in the 2 seconds **before** time zero:
- if the carrier of the "facing" episodes is already slower well before, when the defenders of the two groups still have the same posture, the slowness comes first (a confounder);
- if the difference appears only when the defender takes his posture, it is a reaction (a mediator).

For the carrier we stop at time zero; for the defender's posture we go up to +0.4 s, the window that decides the group. No outcome."""))
cells.append(code("""offs = np.arange(-50, 11, 5)                       # from -2 s to +0.4 s, every 0.2 s
rows = []
for m in P:
    Em = EP[(EP.match_id == m) & (EP.group != "unknown")]
    st = states.body_states(m).set_index(["player_id", "frame"]).sort_index()
    v = retreat._speed_to_goal(m)
    for o in offs:
        f = Em.start.to_numpy() + o
        ic = pd.MultiIndex.from_arrays([Em.carrier_id.to_numpy(), f])
        idf = pd.MultiIndex.from_arrays([Em.defender_id.to_numpy(), f])
        c, d = st.reindex(ic), st.reindex(idf)
        chest = np.abs(d.chest_vs_ball.to_numpy())
        rows.append(pd.DataFrame({"group": Em.group.to_numpy(), "t": o / 25,
                                  "carrier speed": np.where(o <= 0, v.reindex(ic).to_numpy(), np.nan),
                                  "distance": np.where(o <= 0, np.hypot(c.x.to_numpy() - d.x.to_numpy(), c.y.to_numpy() - d.y.to_numpy()), np.nan),
                                  "chest towards the ball": np.where(np.isnan(chest), np.nan, (chest <= 60).astype(float))}))
TT = pd.concat(rows, ignore_index=True)
fig, axs = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
labels = {"carrier speed": "carrier speed towards goal (m/s)", "distance": "defender–carrier distance (m)",
          "chest towards the ball": "defenders with the chest towards the ball (share)"}
for ax, (col, lab) in zip(axs, labels.items()):
    for g, colr in (("runs back", viz.GRAY), ("facing", viz.RED)):
        s = TT[TT.group == g].groupby("t")[col].agg(["mean", "std", "count"]).dropna()
        se = 1.96 * s["std"] / np.sqrt(s["count"])
        ax.plot(s.index, s["mean"], color=colr, lw=2, label=g)
        ax.fill_between(s.index, s["mean"] - se, s["mean"] + se, color=colr, alpha=0.2, lw=0)
    ax.axvline(0, color=viz.INK, lw=1)
    if col == "chest towards the ball":
        ax.axvspan(0, 0.4, color="#eeeeee", zorder=0)
        ax.text(0.2, ax.get_ylim()[0] + 0.01, "group\\nwindow", ha="center", va="bottom", fontsize=8, color=viz.MUTED)
    ax.set(title=lab, xlabel="seconds from the start of the episode")
    ax.title.set_size(9)
axs[0].legend(frameon=False, fontsize=8)
plt.show()
smd_rows = []
for tt in (-2.0, -1.0, -0.4, 0.0):
    s = TT[np.isclose(TT.t, tt)]
    f1, f0 = s[s.group == "facing"], s[s.group == "runs back"]
    smd_rows.append({"time (s)": tt, **{c: round(stats.smd(f1[c].dropna(), f0[c].dropna()), 2) for c in ("carrier speed", "distance")},
                     "chest towards the ball: facing − runs back": round(f1["chest towards the ball"].mean() - f0["chest towards the ball"].mean(), 2)})
print("SMD facing − runs back over time (missing at −1 s: {})".format(int(TT[np.isclose(TT.t, -1.0)][["carrier speed", "distance"]].isna().sum().sum())))
pd.DataFrame(smd_rows).set_index("time (s)")"""))
cells.append(md("""**What the data say.**
- **Defender's posture.** In the 2 seconds before time zero the defenders of the two groups have almost the same posture: about three out of four have the chest towards the ball in both groups, with the future "facing" a few points higher. The separation appears **at time zero**: the defenders who run back turn their chest as they start retreating. The "treatment" starts there, not before.
- **Carrier speed.** The difference is there **already 2 seconds before** (SMD −0.36) and stays the same until time zero (−0.31), while the defenders' postures are still similar. It does not come from the defender's behaviour: the slow carrier **comes first**. It is a **confounder**, and it is right to control for it (story A).
- **Defender–carrier distance.** Here it is the opposite: 2 seconds before the groups are at the same distance (SMD +0.06), and the difference **grows towards time zero** (+0.20). The distance measured at time zero is already partly a **consequence** of the way of defending (story B).

**What follows (decided on 24 November, before the outcomes).** Measure the context at a moment **before the duel**, i.e. **1 second before** time zero: there the postures are still similar, the carrier speed keeps its "true" difference and the distance is not yet affected (SMD +0.08). The carrier acceleration stays on the last 0.4 s, because its purpose is precisely to capture the burst the defender sees while choosing (and it does not differ between the groups). As checks we also report the estimate with the context at time zero (the original plan) and the one without the carrier speed."""))

cells.append(md("""### 8b. Further back in time: how the defender moves (added on 25 November, no outcomes)
After seeing the main estimate, a natural question: *is the carrier speed influenced by how the defender is positioned?* Section 8 looked at **posture** and **distance**. Here we also look at the defender's **movement**, and we go further back, up to 4 seconds before. Always and only before time zero."""))
cells.append(code("""rows = []
for m in P:
    Em = EP[(EP.match_id == m) & (EP.group != "unknown")]
    st = states.body_states(m).set_index(["player_id", "frame"]).sort_index()
    v = retreat._speed_to_goal(m)                   # speed towards the goal the player's team attacks
    for o in np.arange(-100, 1, 5):
        f = Em.start.to_numpy() + o
        ic = pd.MultiIndex.from_arrays([Em.carrier_id.to_numpy(), f])
        idf = pd.MultiIndex.from_arrays([Em.defender_id.to_numpy(), f])
        c, d = st.reindex(ic), st.reindex(idf)
        dx, dy = c.x.to_numpy() - d.x.to_numpy(), c.y.to_numpy() - d.y.to_numpy()
        dist = np.hypot(dx, dy)
        rd = np.radians(d.run_deg.to_numpy())
        vx, vy = d.speed.to_numpy() * np.cos(rd), d.speed.to_numpy() * np.sin(rd)
        rows.append(pd.DataFrame({"group": Em.group.to_numpy(), "t": o / 25, "carrier speed": v.reindex(ic).to_numpy(),
                                  "defender towards own goal": -v.reindex(idf).to_numpy(),
                                  "defender towards the carrier": (vx * dx + vy * dy) / dist, "distance": dist}))
T8 = pd.concat(rows, ignore_index=True)
lab8 = {"carrier speed": "carrier: speed towards goal (m/s)",
        "defender towards own goal": "defender: speed towards his own goal (m/s)",
        "defender towards the carrier": "defender: speed towards the carrier (m/s)", "distance": "defender–carrier distance (m)"}
fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
for ax, (col, lab) in zip(axs, lab8.items()):
    for g, colr in (("runs back", viz.GRAY), ("facing", viz.RED)):
        s = T8[T8.group == g].groupby("t")[col].agg(["mean", "std", "count"]).dropna()
        se = 1.96 * s["std"] / np.sqrt(s["count"])
        ax.plot(s.index, s["mean"], color=colr, lw=2, label=g)
        ax.fill_between(s.index, s["mean"] - se, s["mean"] + se, color=colr, alpha=0.2, lw=0)
    ax.axvline(0, color=viz.INK, lw=1)
    ax.set(title=lab, xlabel="seconds from the start of the episode")
    ax.title.set_size(9)
axs[0].legend(frameon=False, fontsize=8)
plt.show()
rows = []
for tt in (-4.0, -3.0, -2.0, -1.0, 0.0):
    s = T8[np.isclose(T8.t, tt)]
    f1, f0 = s[s.group == "facing"], s[s.group == "runs back"]
    rows.append({"time (s)": tt, **{f"SMD {c}": round(stats.smd(f1[c].dropna(), f0[c].dropna()), 2) for c in lab8}})
display(pd.DataFrame(rows).set_index("time (s)"))
ph = pd.crosstab(K.phase_type, K.group)
ph["share facing"] = (ph.facing / (ph.facing + ph['runs back'])).round(2)
ph[(ph.facing + ph['runs back']) >= 15].sort_values("runs back", ascending=False).rename_axis("SkillCorner phase of play")"""))
cells.append(md("""**What the data say.**
- The defenders' **posture** is the same in the two groups until time zero (section 8), but their **movement** is not. In the duels that will end with the defender **runs back**, already 2–3 seconds before the defender runs faster towards his own goal (at −1 s: SMD −0.42) and moves towards the carrier, while the carrier accelerates more. In the duels that will end with the defender **facing the play**, the defender **holds his position** (drops back less and closes down less) and the carrier goes slower.
- The two differences **grow together** between −4 and −2 s (carrier speed: SMD from −0.14 to −0.36; defender towards his own goal: from −0.13 to −0.25), while the distance between the two is still the same in the groups (12–10 m). There are therefore **two kinds of duel**: a fast one, in which both run, and a slow one, in which the defender holds and the carrier slows down. **It cannot be said who started it**: most likely they influence each other.
- The **phase of play** does not explain the difference: in the main phases defenders delay in about one case out of four (23–33%).

**Revised reading of section 8 (25 November, after the results).** "The slow carrier comes first" (story A) was too strong. Story B is also plausible: the defender who holds his position makes the carrier slow down already before time zero, and that "holding" is the first part of delaying. In that case controlling for the carrier speed at −1 s removes part of the effect. The decision of the context at −1 s stands (it was taken before the outcomes), but the estimate without the carrier speed becomes a credible bound: see section 10c."""))

cells.append(md("""## 9. The context at −1 s: balance and overlap (no outcomes)
Decided on 24 November (plan): the context is measured **1 second before** time zero (`retreat.context_at`), the acceleration stays on the last 0.4 s. The diagnostics of section 7 are redone with the new measures, because the common-support rule uses the propensity score estimated on these covariates."""))
cells.append(code("""CTX = pd.concat([retreat.context_at(m, EP[EP.match_id == m]) for m in P], ignore_index=True)
PRE = {c: c + "_pre" for c in ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind"]}
K1 = K.drop(columns="e").merge(CTX.rename(columns=PRE), on="key")
X_PRE = list(PRE.values()) + ["c_accel"]          # main specification
X_0 = list(PRE) + ["c_accel"]                      # check (a): context at time zero
lab = dict(zip(X_PRE, XC.values()))
f1, f0 = K1[K1.D == 1], K1[K1.D == 0]
print(f"missing at −1 s: {int(K1[X_PRE].isna().sum().sum())}")
pd.DataFrame({"SMD at time zero": [stats.smd(f1[c], f0[c]) for c in X_0],
              "SMD at −1 s": [stats.smd(f1[c], f0[c]) for c in X_PRE],
              "variance ratio at −1 s": [f1[c].var() / f0[c].var() for c in X_PRE]},
             index=[lab[c] for c in X_PRE]).round(2)"""))
cells.append(code("""Z1 = K1.copy()
for c in X_PRE:
    Z1[c] = (Z1[c] - Z1[c].mean()) / Z1[c].std()
M1, names1 = stats.design(Z1, X_PRE, ["match_id"])
K1["e"] = stats.predict_logit(stats.logit(Z1.D, M1), M1)
out1 = (K1.e < 0.1) | (K1.e > 0.9)
print("e(X) with the context at −1 s: runs back {:.2f}–{:.2f} · facing {:.2f}–{:.2f}".format(
      K1[K1.D == 0].e.min(), K1[K1.D == 0].e.max(), K1[K1.D == 1].e.min(), K1[K1.D == 1].e.max()))
print(f"outside [0.1, 0.9]: {out1.sum()} ({K1[out1].D.sum()} facing, {(1 - K1[out1].D).sum()} runs back) · "
      f"on the common support: {(~out1 & (K1.D == 1)).sum()} facing and {(~out1 & (K1.D == 0)).sum()} runs back")"""))
cells.append(md("""**Reading.** With the context at −1 s the defender–carrier **distance** becomes balanced (SMD from +0.20 to +0.08), as expected from the timing check. The **carrier speed** remains the main imbalance (−0.31), **teammates behind** rise a little (from −0.19 to −0.25), the rest is balanced; the variance ratios are between 0.78 and 1.24. The propensity score goes from 0.05 to 0.74: outside [0.1, 0.9] there are **15 episodes (1 facing, 14 runs back)**, so the common-support estimate uses 147 facing and 379 runs back."""))

cells.append(md("""## 10. Step 4b: the main estimate
**For the first time we look at the outcome by group.** Everything was fixed before: main specification (sections 1–3), measurement of the outcome (section 6), covariates and their timing (sections 8–9), common-support rule (section 7).

**Model** (OLS, `bodystates/stats.py`): *Y* = α + τ·facing + β·*X* + match effect + ε, where *Y* is the metres gained with the ball under control in 3 s and *X* the context at −1 s plus the carrier acceleration over the last 0.4 s. **τ** is the facing − runs back difference in the same context: negative = delaying is associated with a slower attack.

**95% interval**: bootstrap by possession, 2,000 replications, percentiles 2.5 and 97.5 (episodes of the same possession enter or leave together).

**Estimates reported** (all decided in advance):
1. **main**: context at −1 s;
2. **common support**: as the main one, without the episodes with e(X) outside [0.1, 0.9];
3. **check (a)**: context at time zero (original plan);
4. **check (b)**: without the carrier speed;
5. **raw difference**: the simple means, without adjustment (only to see how much the context matters)."""))
cells.append(code("""D_ = K1.merge(O[["key", "gain_m"]], on="key")
D_["poss"] = D_.match_id.astype(str) + ":" + D_.possession_id.astype(str)
print(f"episodes: {len(D_)} ({D_.D.sum()} facing, {(1 - D_.D).sum()} runs back) in {D_.poss.nunique()} possessions")

def matrix(df, cols, fe=True):
    M, _ = stats.design(df, cols, ["match_id"] if fe else [])
    return np.column_stack([M[:, :1], df.D.to_numpy(float), M[:, 1:]]), df.gain_m.to_numpy(float)

def estimate(df, cols, fe=True, B=2000, seed=2026):
    df = df.reset_index(drop=True)
    X, y = matrix(df, cols, fe)
    tau = stats.ols(y, X)[1]
    rng = np.random.default_rng(seed)
    groups = list(df.groupby("poss").indices.values())
    boots = np.empty(B)
    for b in range(B):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        boots[b] = stats.ols(y[rows], X[rows])[1]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate τ (m)": tau, "95% CI low": lo, "95% CI high": hi,
            "facing": int(df.D.sum()), "runs back": int((1 - df.D).sum())}

common = D_[(D_.e >= 0.1) & (D_.e <= 0.9)]
no_speed = [c for c in X_PRE if c != "c_speed_to_goal_pre"]
RES = pd.DataFrame({
    "1. main (context at −1 s)": estimate(D_, X_PRE),
    "2. common support [0.1, 0.9]": estimate(common, X_PRE),
    "3. check (a): context at time zero": estimate(D_, X_0),
    "4. check (b): without carrier speed": estimate(D_, no_speed),
    "5. raw difference (no adjustment)": estimate(D_, [], fe=False),
}).T
RES.round(2)"""))
cells.append(code("""fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained", gridspec_kw={"width_ratios": (1, 1.3)})
ax = axs[0]
bins = np.arange(-24, 33, 2)
ax.hist(D_[D_.D == 0].gain_m, bins=bins, density=True, alpha=0.55, color=viz.GRAY, label=f"runs back (mean {D_[D_.D == 0].gain_m.mean():.1f} m)")
ax.hist(D_[D_.D == 1].gain_m, bins=bins, density=True, alpha=0.55, color=viz.RED, label=f"facing (mean {D_[D_.D == 1].gain_m.mean():.1f} m)")
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="metres gained with the ball under control in 3 s", ylabel="density", title="the outcome in the two groups")
ax.legend(frameon=False, fontsize=8)
ax = axs[1]
ys = np.arange(len(RES))[::-1]
ax.axvspan(-1, 1, color="#eeeeee", zorder=0)
ax.text(0, ys.max() + 0.6, "«small»\\ndifference (±1 m)", ha="center", fontsize=8, color=viz.MUTED)
ax.axvline(0, color=viz.INK, lw=1)
for yy, (name, r) in zip(ys, RES.iterrows()):
    main = name.startswith("1.")
    col = viz.RED if main else viz.INK
    ax.plot([r["95% CI low"], r["95% CI high"]], [yy, yy], color=col, lw=2.5 if main else 1.5)
    ax.scatter(r["estimate τ (m)"], yy, color=col, s=60 if main else 35, zorder=3)
ax.set_yticks(ys, RES.index, fontsize=8)
ax.set(xlabel="facing − runs back difference (m) with 95% interval", title="the estimates (negative = delaying slows the attack more)")
ax.title.set_size(9)
ax.set_ylim(-0.6, ys.max() + 1.4)
plt.show()"""))
cells.append(code("""fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), layout="constrained")
ex1 = D_[D_.D == 1].sample(4, random_state=5).key
ex0 = D_[D_.D == 0].sample(4, random_state=5).key
for row, (keys, g) in zip(axs, ((ex1, "facing"), (ex0, "runs back"))):
    for ax, k in zip(row, keys):
        o = O[O.key == k].iloc[0]
        viz.chain_panel(ax, o, length=L, width=W, title=f"{g} · {o.stop} · until {o.last_s:.1f} s")
plt.show()"""))
cells.append(md("""**Reading.**
- **Main estimate: −0.03 m, 95% interval from −1.29 to +1.31 m.** In the same context, when the first defender delays the attack advances in 3 seconds **practically as much** as when he runs back. The interval contains zero: **no demonstrable difference** with these data. It does, however, exclude differences larger than about 1.3 m in either direction: if there is a difference, it is small (1.3 m is about 0.4 s of the carrier's run).
- **The checks say the same**: on the common support +0.12 m (from −1.09 to +1.40), with the context at time zero −0.26 m (from −1.51 to +0.99).
- **The raw difference** is −0.54 m (on average 5.9 m for delaying defenders against 6.5 m for those who run back), but it disappears in the same context: delaying defenders face slower carriers, who advance less anyway.
- **Without the carrier speed** the estimate becomes −1.14 m (from −2.39 to +0.13). It is the other end of the "bracket" of section 8: it would be the right estimate if the carrier slowed down *because of* the defender. The timing check of section 8 suggested the opposite (the speed difference is there already 2 s before, when postures are the same), which is why the main estimate controls for the speed; section 8b qualifies this reading.

**Reading rule of the plan.** The first criterion (interval of the main estimate excluding zero) **is not met**: we do not speak of evidence of a difference. It is an association, not a cause. Controls 1–4, the placebo (4c) and the specification curve (4d) follow, to see whether this result holds under the other choices."""))

cells.append(md("""### 10b. Inside the regression: all coefficients, and from −0.54 to −0.03 m
Here is the whole regression, not only the final number: the coefficients of every variable (with standard errors clustered by possession, `stats.ols_table`), how much the model explains, and the exact decomposition of the raw difference into "part due to the situation" plus "difference in the same situation"."""))
cells.append(code("""NAMES_X = {"dist_m_pre": "defender–carrier distance at −1 s (m)", "c_speed_to_goal_pre": "carrier speed towards goal at −1 s (m/s)",
           "c_dist_to_goal_m_pre": "carrier distance from goal at −1 s (m)", "cover_behind_pre": "teammates behind the defender at −1 s",
           "c_accel": "carrier acceleration over the last 0.4 s (m/s²)", "match_id=1996435": "match 1996435 (relative to 1925299)"}
Mf, nmf = stats.design(D_, X_PRE, ["match_id"])
Xf = np.column_stack([Mf[:, :1], D_.D.to_numpy(float), Mf[:, 1:]])
LAB = ["intercept", "facing (delays = 1)"] + [NAMES_X[c] for c in nmf[1:]]
TAB = stats.ols_table(D_.gain_m, Xf, D_.poss, LAB)
print(f"n = {len(D_)} episodes in {D_.poss.nunique()} possessions · R² = {TAB.attrs['r2']:.2f} · "
      f"residual standard deviation {TAB.attrs['resid_sd']:.1f} m (of the outcome: {D_.gain_m.std():.1f} m)")
TAB.round(3)"""))
cells.append(code("""D_["match_id=1996435"] = (D_.match_id == 1996435).astype(float)
coef = pd.Series(TAB["coefficient"].to_numpy(), index=["intercept", "D"] + nmf[1:])
g1, g0 = D_[D_.D == 1], D_[D_.D == 0]
raw = g1.gain_m.mean() - g0.gain_m.mean()
DEC = pd.DataFrame({"mean facing": [g1[c].mean() for c in nmf[1:]], "mean runs back": [g0[c].mean() for c in nmf[1:]],
                    "coefficient": coef[nmf[1:]].to_numpy()}, index=[NAMES_X[c] for c in nmf[1:]])
DEC["contribution to the raw difference (m)"] = DEC["coefficient"] * (DEC["mean facing"] - DEC["mean runs back"])
print(f"mean metres: facing {g1.gain_m.mean():.2f} · runs back {g0.gain_m.mean():.2f} · raw difference {raw:+.2f} m")
print(f"raw difference {raw:+.2f} m = difference in the same situation {coef['D']:+.2f} m + contributions of the situation {DEC.iloc[:, -1].sum():+.2f} m")
s_res = TAB.attrs["resid_sd"]
se_d = TAB.loc["facing (delays = 1)", "std. error"]
print(f"precision: {s_res:.1f} × √(1/{len(g1)} + 1/{len(g0)}) = {s_res * np.sqrt(1 / len(g1) + 1 / len(g0)):.2f} m «by hand»; "
      f"clustered by possession {se_d:.2f} m → interval about ± {1.96 * se_d:.1f} m")
display(DEC.round(2))
fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
vals = [raw] + list(-DEC.iloc[:, -1]) + [coef["D"]]
labels = ["raw difference"] + [f"remove: {i}" for i in DEC.index] + ["in the same situation"]
cum = np.cumsum([raw] + list(-DEC.iloc[:, -1]))
starts = np.r_[0, cum[:-1]]
for k, (v, s0) in enumerate(zip(vals[:-1], starts)):
    left = 0 if k == 0 else s0
    ax.barh(-k, v, left=left, color=viz.GRAY if k == 0 else (viz.BLUE if v > 0 else viz.RED), height=0.6)
    ax.text(max(left, left + v) + 0.02, -k, f"{v:+.2f}", va="center", fontsize=8)
ax.barh(-(len(vals) - 1), vals[-1], color=viz.INK, height=0.6)
ax.text(max(0, vals[-1]) + 0.02, -(len(vals) - 1), f"{vals[-1]:+.2f}", va="center", fontsize=8, fontweight="bold")
lo_, hi_ = min(0, cum.min(), vals[-1]), max(0, cum.max(), vals[-1])
ax.set_xlim(lo_ - 0.15, hi_ + 0.25)
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set_yticks([-k for k in range(len(vals))], labels, fontsize=8)
ax.set(xlabel="metres (facing − runs back)", title="from the raw difference to the difference in the same situation")
ax.title.set_size(10)
plt.show()"""))
cells.append(md("""**How to read it.**
- **The coefficients of the context variables** say how many more metres the attack gains in 3 s for each extra unit, all else equal. A carrier running towards goal 1 m/s faster one second before gains about **1.2 m** more; if he is accelerating by 1 m/s² over the last 0.4 s, about **2 m** more; every metre of distance from the defender is worth about **0.2 m**; every extra metre from goal about **0.07 m** (more space ahead). Teammates behind and the match do not clearly matter. All signs are sensible.
- **The coefficient of "facing"** is −0.03 m with a standard error of 0.65 m: the t ratio is −0.04, i.e. **zero**.
- **From −0.54 to −0.03 m.** The raw difference decomposes exactly: −0.54 = −0.03 + (−0.52). Almost all of it comes from the **carrier speed**: delaying defenders face carriers 0.7 m/s slower one second before, and 0.7 × 1.2 ≈ **−0.88 m**. The other variables push a little the other way (about +0.36 m in total). Once the situation is accounted for, nothing is left.
- **Why the interval is ±1.3 m.** The model explains 29% of the variability: from one episode to the next the metres change a lot for reasons we do not measure (residuals with standard deviation 6.1 m). With 148 episodes against 393, the standard error of the difference is about 6.1 × √(1/148 + 1/393) ≈ 0.6 m, 0.65 m accounting for possessions: the interval is about ±1.3 m. This is why we can exclude large differences, but cannot see differences smaller than about one metre."""))

cells.append(md("""### 10c. How much the moment at which the situation is fixed matters (added on 25 November, after the results)
Sensitivity analysis arising from section 8b, **declared as added after seeing the main estimate**. The same regression as in section 10 (with bootstrap by possession), but with the context (distance, carrier speed, distance from goal, teammates behind) measured at **−4, −3, −2, −1 and 0 seconds**, in two versions: **with** the carrier speed and **without**. The acceleration stays on the last 0.4 s in all of them. With the context at −1 s we get back the main estimate (with) and check (b) (without); at 0 s check (a)."""))
cells.append(code("""SENS = []
base_cols = ["key", "D", "gain_m", "poss", "match_id", "c_accel"]
for sec in (-4, -3, -2, -1, 0):
    Ct = pd.concat([retreat.context_at(m, EP[EP.match_id == m], int(sec * 25)) for m in P], ignore_index=True)
    Dt = D_[base_cols].merge(Ct, on="key")
    SENS.append({"context at (s)": sec, "model": "with the carrier speed",
                 **estimate(Dt, ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind", "c_accel"])})
    SENS.append({"context at (s)": sec, "model": "without the carrier speed",
                 **estimate(Dt, ["dist_m", "c_dist_to_goal_m", "cover_behind", "c_accel"])})
SENS = pd.DataFrame(SENS)
fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
ax.axhspan(-1, 1, color="#eeeeee", zorder=0)
ax.axhline(0, color=viz.INK, lw=0.8)
ax.axhline(RES.loc["5. raw difference (no adjustment)", "estimate τ (m)"], color=viz.MUTED, lw=1, ls=":", label="raw difference")
for (mod, g), colr, dx in zip(SENS.groupby("model"), (viz.RED, viz.BLUE), (-0.06, 0.06)):
    xx = g["context at (s)"].to_numpy() + dx
    ax.errorbar(xx, g["estimate τ (m)"], yerr=[g["estimate τ (m)"] - g["95% CI low"], g["95% CI high"] - g["estimate τ (m)"]],
                fmt="o-", color=colr, capsize=3, label=mod)
ax.set(xlabel="moment at which the situation is measured (seconds from the start of the episode)", ylabel="facing − runs back difference (m)",
       title="the estimate depending on when the situation is fixed (grey band = ±1 m)", xticks=[-4, -3, -2, -1, 0])
ax.title.set_size(10); ax.legend(frameon=False, fontsize=8)
plt.show()
SENS.round(2)"""))
cells.append(md("""**Reading.**
- **Without the carrier speed** the estimate is stable, between −0.91 and −1.24 m, whatever the moment: delaying defenders concede about one metre less.
- **With the carrier speed** it depends on the moment. Measuring the situation early (−4 and −3 s), when the two kinds of duel have not yet separated (section 8b), the estimate is −0.88 and −0.83 m, almost the same as without speed. The closer to time zero, the more the carrier speed "absorbs" the difference and the estimate rises towards zero: −0.46 m at −2 s, −0.03 m at −1 s (the main one).
- In 7 versions out of 10 the estimate is between −0.8 and −1.25 m. **None excludes zero**: the upper end of the intervals goes from +0.03 to +1.31 m.

**What follows.** The main estimate (−0.03 m) controls for the carrier speed at a moment when the duel has already taken shape. If that slowness is partly the work of the defender who holds his position, the most consistent picture is a **possible effect of about −1 m**: delaying defenders would concede about one metre less in the 3 seconds. It is an indication, **not a demonstrated result**: no interval excludes zero, and the analysis was added after seeing the main estimate. It is kept as a hypothesis for the overall picture, together with the outcomes on the attack's side and on the teammates' side."""))

cells.append(md("""### 10d. How the difference evolves over time (added on 25 November, after the results)
Would anything change with a horizon longer or shorter than 3 s? **Changing the horizon now to find an effect would mean choosing the result**: H = 3 s remains the one fixed by the rule of the plan. Here instead we show **all** the horizons from 1 to 5 s together, as a descriptive profile, with the same regression (context at −1 s) **with** and **without** the carrier speed. Bootstrap by possession with 1,000 replications."""))
cells.append(code("""PROF = []
for h in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
    yh = pd.concat([outcomes.controlled_gain(m, EP[EP.match_id == m], h)[["key", "gain_m"]] for m in P])
    Dh = D_[["key", "D", "poss", "match_id"] + X_PRE].merge(yh, on="key")
    for name, cols in (("with the carrier speed", X_PRE), ("without the carrier speed", no_speed)):
        PROF.append({"H (s)": h, "model": name, "standard deviation of the outcome (m)": Dh.gain_m.std(),
                     **estimate(Dh, cols, B=1000)})
PROF = pd.DataFrame(PROF)
fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
ax.axhspan(-1, 1, color="#eeeeee", zorder=0); ax.axhline(0, color=viz.INK, lw=0.8); ax.axvline(3, color=viz.MUTED, lw=1, ls=":")
for (mod, g), colr, dx in zip(PROF.groupby("model"), (viz.RED, viz.BLUE), (-0.04, 0.04)):
    ax.errorbar(g["H (s)"] + dx, g["estimate τ (m)"], yerr=[g["estimate τ (m)"] - g["95% CI low"], g["95% CI high"] - g["estimate τ (m)"]],
                fmt="o-", color=colr, capsize=3, label=mod)
ax.set(xlabel="horizon H (s) — the dotted line is H = 3 s, fixed by the plan", ylabel="facing − runs back difference (m)",
       title="the difference at every horizon (grey band = ±1 m)")
ax.title.set_size(10); ax.legend(frameon=False, fontsize=8)
plt.show()
PROF.round(2)"""))
cells.append(md("""**Reading.**
- **With the main model no horizon shows an effect**: at every H the interval contains zero. In the **first second** the difference is zero and the estimate is very precise (+0.08 m, from −0.09 to +0.24): at the start the way of retreating changes nothing. Lengthening to 4–5 s the estimate drops a little (−0.6 / −0.7 m) but the outcome becomes much more variable (standard deviation from 7 to 11 m): after 3 seconds the action depends mostly on other players and other passes, and a longer horizon adds noise more than information.
- **Without the carrier speed** the difference is always negative and grows with the horizon (from −0.65 m at 1 s to −1.8 m at 5 s); at many horizons the interval excludes zero. But in the first second −0.65 m is almost exactly the slowness the carriers of the "facing" episodes already had before the duel (about 0.7 m/s for 1 s): this version mostly measures that **slow duels concede fewer metres**. It is an effect of the defender only if that slowness is his doing, which is precisely what cannot be established (section 8b).

H = 3 s remains the horizon of the main estimate; the profile confirms the bracket of section 10c."""))

cells.append(md("""## 11. Step 4c: controls 1–4, alternative rule and placebo
Each control changes **one thing only** relative to the main estimate (context at −1 s, OLS, bootstrap by possession with 2,000 replications):

| Control | What changes | What it checks |
|---|---|---|
| **1. Within cells** | no regression: facing − runs back difference within cells of similar situations (distance × carrier speed × zone, as in notebook 03, with the context at −1 s), only cells with at least 5 episodes per group, mean weighted by the number of episodes in the cell | that the estimate depends neither on the straight line of the regression nor on extrapolation |
| 1 bis | as 1, but with the cells at time zero (exactly as in notebook 03) | the timing of the cells |
| **2. Carrier progression** | outcome = metres of the carrier only, while he has the ball | that the result does not depend on the passes |
| **3. Without long passes** | the episodes with a SkillCorner "long" pass (over 30 m) within the 3 s are removed | that a few long balls do not drive the result |
| **4. Players seen** | only episodes with the first carrier and the last player in possession seen by the camera | that the result does not depend on positions estimated off camera |
| **Alternative rule** | an unsuccessful pass regained by a teammate within 3 s does not stop the chain (section 6) | that the prudent rule does not matter |
| **Placebo** | the facing / runs back labels are shuffled at random **within each cell** (1,000 times) and the main estimate is redone | that the procedure, with no true effect, gives zero on average |

*Detailed choices not written in the plan, fixed before computing: weights of control 1 = number of episodes in the cell; cells with at least 5 episodes per group as in notebook 03.*"""))
cells.append(code("""D4 = (D_.merge(O[["key", "carrier_gain_m", "long_pass", "seen"]], on="key")
        .merge(O_alt[["key", "gain_m"]].rename(columns={"gain_m": "gain_alt"}), on="key"))

def est(df, cols, y="gain_m", fe=True, B=2000, seed=2026):
    df = df.reset_index(drop=True)
    M, _ = stats.design(df, cols, ["match_id"] if fe else [])
    X, yy = np.column_stack([M[:, :1], df.D.to_numpy(float), M[:, 1:]]), df[y].to_numpy(float)
    tau = stats.ols(yy, X)[1]
    rng = np.random.default_rng(seed)
    groups = list(df.groupby("poss").indices.values())
    boots = np.array([stats.ols(yy[r], X[r])[1] for r in
                      (np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(B))])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate τ (m)": tau, "95% CI low": lo, "95% CI high": hi, "facing": int(df.D.sum()), "runs back": int((1 - df.D).sum())}

def cell_of(df, pre=True):
    s = "_pre" if pre else ""
    return (pd.cut(df["dist_m" + s], [-np.inf, 5, 8, np.inf]).astype(str) + "|"
            + pd.cut(df["c_speed_to_goal" + s], [-np.inf, 1.5, 3.5, np.inf]).astype(str) + "|"
            + pd.cut(df["c_dist_to_goal_m" + s], [-np.inf, 35, 60, np.inf]).astype(str))

def within(df, y="gain_m", min_n=5):
    num = den = n1 = n0 = 0
    for _, s in df.groupby("cell"):
        a, b = s[s.D == 1][y], s[s.D == 0][y]
        if len(a) >= min_n and len(b) >= min_n:
            num += (a.mean() - b.mean()) * len(s); den += len(s); n1 += len(a); n0 += len(b)
    return num / den, n1, n0

def est_cells(df, B=2000, seed=2026):
    df = df.reset_index(drop=True)
    tau, n1, n0 = within(df)
    rng = np.random.default_rng(seed)
    groups = list(df.groupby("poss").indices.values())
    boots = [within(df.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])[0] for _ in range(B)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate τ (m)": tau, "95% CI low": lo, "95% CI high": hi, "facing": n1, "runs back": n0}

RES4 = pd.DataFrame({
    "main (section 10)": RES.loc["1. main (context at −1 s)"].to_dict(),
    "1. within cells (context at −1 s)": est_cells(D4.assign(cell=cell_of(D4, True))),
    "1 bis. within cells (time zero, as notebook 03)": est_cells(D4.assign(cell=cell_of(D4, False))),
    "2. carrier progression only": est(D4, X_PRE, y="carrier_gain_m"),
    "3. without passes over 30 m": est(D4[~D4.long_pass], X_PRE),
    "4. only players seen by the camera": est(D4[D4.seen], X_PRE),
    "alternative rule (unsuccessful pass regained)": est(D4, X_PRE, y="gain_alt"),
}).T
RES4.round(2)"""))
cells.append(code("""# placebo: labels shuffled within each cell, same main estimate
Dp = D4.assign(cell=cell_of(D4, True)).reset_index(drop=True)
Mp, _ = stats.design(Dp, X_PRE, ["match_id"])
yp = Dp.gain_m.to_numpy(float)
rng = np.random.default_rng(2027)
cell_rows = list(Dp.groupby("cell").indices.values())
plac = np.empty(1000)
for b in range(1000):
    Dperm = Dp.D.to_numpy().copy()
    for r in cell_rows:
        Dperm[r] = rng.permutation(Dperm[r])
    plac[b] = stats.ols(yp, np.column_stack([Mp[:, :1], Dperm.astype(float), Mp[:, 1:]]))[1]
tau_main = RES.loc["1. main (context at −1 s)", "estimate τ (m)"]
print(f"placebo: mean {plac.mean():+.2f} m, standard deviation {plac.std():.2f} m, 95% of the estimates between {np.percentile(plac, 2.5):+.2f} and {np.percentile(plac, 97.5):+.2f} m")
print(f"true estimate {tau_main:+.2f} m: share of placebo estimates with |τ| at least as large: {np.mean(np.abs(plac) >= abs(tau_main)):.0%}")
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained", gridspec_kw={"width_ratios": (1.35, 1)})
ax = axs[0]
ys = np.arange(len(RES4))[::-1]
ax.axvspan(-1, 1, color="#eeeeee", zorder=0); ax.axvline(0, color=viz.INK, lw=1)
for yy, (name, r) in zip(ys, RES4.iterrows()):
    main = name.startswith("main")
    col = viz.RED if main else viz.INK
    ax.plot([r["95% CI low"], r["95% CI high"]], [yy, yy], color=col, lw=2.5 if main else 1.5)
    ax.scatter(r["estimate τ (m)"], yy, color=col, s=55 if main else 30, zorder=3)
ax.set_yticks(ys, RES4.index, fontsize=8)
ax.set(xlabel="facing − runs back difference (m) with 95% interval", title="controls 1–4 and alternative rule")
ax.title.set_size(9)
ax = axs[1]
ax.hist(plac, bins=40, color=viz.GRAY)
ax.axvline(tau_main, color=viz.RED, lw=2, label=f"true estimate ({tau_main:+.2f} m)")
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="estimate with shuffled labels (m)", ylabel="replications", title="placebo: 1,000 shuffles within cells")
ax.title.set_size(9); ax.legend(frameon=False, fontsize=8)
plt.show()"""))
cells.append(md("""**Reading.**
- **No control finds a difference.** All intervals contain zero and all estimates stay within about one metre of zero, with mixed signs: the controls do not point in a common direction.
- **Control 1, within cells (no regression):** +0.26 m (from −1.61 to +1.69), on 117 facing and 259 runs back comparable episodes. The main estimate therefore depends neither on the straight line of the regression nor on extrapolation.
- **1 bis, cells at time zero:** −0.92 m (from −2.22 to +1.13). More negative, but with zero inside. The difference from control 1 is consistent with section 8: at time zero the distance is already partly an effect of the way of defending, and using it to form the cells moves the estimate.
- **Control 2, carrier progression only:** −0.12 m, with the narrowest interval of all (from −0.85 to +0.67). Looking only at the carrier, while he has the ball, delaying defenders and those who run back also behave the same, and an effect larger than about 0.9 m is excluded.
- **Controls 3 and 4** (without long passes; only players seen): −0.08 and −0.09 m. Neither long balls nor off-camera positions move the result.
- **Alternative rule on the unsuccessful pass:** it changes the estimate by less than one centimetre (the 3 episodes that change are all runs back and their changes almost cancel out).
- **Placebo:** shuffling the labels at random within cells, the estimates are −0.10 m on average and 95% of them are between −1.30 and +1.05 m. The procedure is centred almost on zero (the −0.10 m offset is small compared with the 0.60 m variability and only points to a slight imperfection of the straight line relative to the cells). The true estimate (−0.03 m) falls **in the middle** of the placebo distribution: 96% of the estimates with shuffled labels are as far or farther from zero. It is exactly what one expects if there is no effect.

**Reading rule of the plan.** Criterion 1 not met (section 10); criterion 2 neither, because the controls do not point in a common direction. The result "no demonstrable difference in the metres gained in 3 s" **holds under every control**. The specification curve (4d) follows."""))

cells.append(md("""## 12. Step 4d: the specification curve
**The idea.** Every threshold of the plan has three possible values (five for the horizon): 3 × 3 × 3 × 3 × 3 × 5 = **1,215 combinations**. For each one the main estimate is redone (same model: context at −1 s, acceleration over the last 0.4 s, match) and they are looked at **all together**, sorted from the lowest to the highest. Below, for each combination, which values it uses: one sees immediately whether the result depends on some choice.

**Uncertainty.** As foreseen by the plan, for every combination a standard error clustered by possession (CR1, `stats.ols_cluster`, checked against the full sandwich formula in `tests/test_stats.py`); a combination is "significant" if the 95% interval excludes zero.

**How much to expect by chance.** The whole curve is repeated **200 times** with the facing / runs back labels shuffled at random within cells (as in the placebo of section 11), counting each time how many combinations turn out significant by pure chance.

**Reading rule (plan).** There is evidence of a difference only if (besides criteria 1 and 2, already not met) at least **80%** of the combinations have the **same sign** and the share of significant combinations is **above the 95th percentile** of the one obtained by chance. Combinations with fewer than 30 episodes in one group are flagged (section 4: there are none)."""))
cells.append(code("""import itertools, time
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
for h in HS:
    yh = pd.concat([outcomes.controlled_gain(m, U[U.match_id == m], h)[["key", "gain_m"]] for m in P])
    U = U.merge(yh.rename(columns={"gain_m": f"y{h}"}), on="key")
U["poss"] = U.match_id.astype(str) + ":" + U.possession_id.astype(str)
U["cell"] = (pd.cut(U.dist_m, [-np.inf, 5, 8, np.inf]).astype(str) + "|"
             + pd.cut(U.c_speed_to_goal, [-np.inf, 1.5, 3.5, np.inf]).astype(str) + "|"
             + pd.cut(U.c_dist_to_goal_m, [-np.inf, 35, 60, np.inf]).astype(str))
row_of = {k: i for i, k in enumerate(U.key)}
COV = ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind", "c_accel"]
out, PREP = [], []
for g, keys, d in SETS:
    sub = U.iloc[[row_of[k] for k in keys]]
    X, _ = stats.design(sub, COV, ["match_id"])
    Y = np.column_stack([sub[f"y{h}"].to_numpy(float) for h in HS])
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
main = SC[SC["main"]].iloc[0]
print(f"{len(GRID)} episode sets × {len(HS)} horizons = {len(SC)} combinations · distinct episodes: {len(U)} · {time.time() - t0:.0f} s")
print(f"main specification in the curve: τ = {main.tau:+.2f} m, CI clustered by possession {main.low:+.2f} … {main.high:+.2f} (bootstrap, section 10: −1.29 … +1.31)")
print(f"episodes per group in the combinations: facing {SC.facing.min()}–{SC.facing.max()}, runs back {SC['runs back'].min()}–{SC['runs back'].max()} · combinations with fewer than 30 in a group: {((SC.facing < 30) | (SC['runs back'] < 30)).sum()}")
share_neg, share_sig = (SC.tau < 0).mean(), SC.significant.mean()
print(f"negative estimates: {share_neg:.0%} · positive: {1 - share_neg:.0%} · median {SC.tau.median():+.2f} m (5th–95th percentile {SC.tau.quantile(0.05):+.2f} … {SC.tau.quantile(0.95):+.2f})")
print(f"significant combinations: {SC.significant.sum()} of {len(SC)} ({share_sig:.1%}): negative {((SC.significant) & (SC.tau < 0)).sum()}, positive {((SC.significant) & (SC.tau > 0)).sum()}")"""))
cells.append(code("""# placebo of the curve: 200 times all 1,215 combinations with the labels shuffled within cells
rng = np.random.default_rng(2028)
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
plac_sig, plac_neg = np.empty(B), np.empty(B)
t0 = time.time()
for b in range(B):
    nsig = nneg = 0
    for X, Pinv, Yt, groups, codes, G, corr, d in FAST:
        dp = d.copy()
        for gi in groups:
            dp[gi] = rng.permutation(dp[gi])
        with np.errstate(all="ignore"):
            dt = dp - X @ (Pinv @ dp)
            den = dt @ dt
            taus = (dt @ Yt) / den
            E_ = Yt - np.outer(dt, taus)
        Sg = np.vstack([np.bincount(codes, weights=dt * E_[:, j], minlength=G) for j in range(Yt.shape[1])])
        ses = np.sqrt(corr * (Sg ** 2).sum(axis=1)) / den
        nsig += int(np.sum(np.abs(taus / ses) > 1.96)); nneg += int(np.sum(taus < 0))
    plac_sig[b], plac_neg[b] = nsig / len(SC), nneg / len(SC)
p95 = np.percentile(plac_sig, 95)
print(f"placebo ({B} curves, {time.time() - t0:.0f} s): significant combinations by chance on average {plac_sig.mean():.1%}, 95th percentile {p95:.1%} · negative estimates on average {plac_neg.mean():.0%}")
print(f"true curve: significant {share_sig:.1%} → {'above' if share_sig > p95 else 'not above'} the 95th percentile of chance; same sign: {max(share_neg, 1 - share_neg):.0%} ({'at least' if max(share_neg, 1 - share_neg) >= 0.8 else 'less than'} 80%)")
print(f"placebo curves with a share of significant combinations at least equal to the true one: {np.mean(plac_sig >= share_sig):.0%}")"""))
cells.append(code("""SCs = SC.sort_values("tau").reset_index(drop=True)
x = np.arange(len(SCs))
fig = plt.figure(figsize=(15, 10), layout="constrained")
gsp = fig.add_gridspec(2, 2, height_ratios=(1, 1.5), width_ratios=(5, 1))
ax = fig.add_subplot(gsp[0, 0])
colors = np.where(SCs.significant, viz.RED, viz.GRAY)
ax.axhspan(-1, 1, color="#eeeeee", zorder=0)
ax.vlines(x, SCs.low, SCs.high, color=colors, lw=0.5, alpha=0.35)
ax.scatter(x, SCs.tau, c=colors, s=5, zorder=3)
mi = SCs.index[SCs["main"]][0]
ax.scatter([mi], [SCs.tau[mi]], s=90, color=viz.INK, marker="D", zorder=5, label="main specification")
ax.axhline(0, color=viz.INK, lw=0.8)
ax.set(ylabel="facing − runs back difference (m)\\nwith 95% interval", xlim=(-8, len(SCs) + 8), xticks=[],
       title="1,215 sorted estimates (orange = interval excluding zero; grey band = ±1 m)")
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
med = pd.concat({dim: SC.groupby(dim).tau.median() for dim, _ in dims}).round(2).rename("median estimate (m)")
display(med.to_frame().T)
sig = SC[SC.significant]
print("significant combinations by choice:")
for dim, _ in dims:
    print(f"  {dim}: {sig.groupby(dim).size().to_dict()}")
print(f"with H = 3 s: positive estimates {(SC[SC.H == 3].tau > 0).mean():.0%}, median {SC[SC.H == 3].tau.median():+.2f} m, significant {SC[SC.H == 3].significant.sum()} of {(SC.H == 3).sum()}")"""))
cells.append(md("""**Reading.**
- **All 1,215 combinations are usable** (from 43 to 295 facing, from 166 to 744 runs back; 1,525 distinct episodes in all). In the curve the main specification gives −0.03 m with a clustered interval (−1.29 … +1.24) almost equal to the bootstrap one of section 10.
- **The estimates are all small**: median +0.11 m, nine out of ten between −0.32 and +0.87 m. No choice moves the result much: the median estimate for every value of every choice is between −0.01 and +0.41 m.
- **No common direction**: 69% positive and 31% negative, below the 80% threshold of the plan. If there is a tendency, it is **slightly positive** (delaying defenders would concede a few more metres, not fewer). With H = 3 s the other combinations lie almost all above our main one (83% positive, median +0.41 m), but they stay below 1 m and only 1 out of 243 is significant.
- **The significant combinations are fewer than expected by chance**: 45 out of 1,215 (3.7%; 43 positive, 2 negative), against 5.6% on average and 7.1% at the 95th percentile of the curves with shuffled labels. They concentrate in the most restrictive definitions (0.6 s window, minimum speed 2 m/s, distance 10 m, horizon 1 s), i.e. with fewer episodes: they are the noise one expects from many tests, not an effect.

**Reading rule of the plan, criterion 3: not met** (69% with the same sign against the 80% required; 3.7% significant against 7.1% by chance).

## 13. Conclusion of 3b (main outcome)
With all three criteria of the plan not met, the conclusion is: **in the 3 seconds after the first defender starts retreating, delaying or running back does not change in a demonstrable way how many metres the attack gains with the ball under control, in the same situation.** Differences larger than about 1.3 m are excluded by the main estimate; the result holds under controls 1–4, the placebo and all 1,215 threshold combinations. It is an association, not a cause.

**Update of 25 November (sections 8b and 10c, added after the results).** The defender who later delays **holds his position already 2–3 seconds before** (drops back less and stops closing down), while the carrier goes slower: the two kinds of duel separate together. If the carrier's slowness is partly the defender's doing, controlling for it hides part of the effect: measuring the situation before the duel takes shape, or without the carrier speed, the estimate is steadily around **−1 m** (in 7 versions out of 10 between −0.8 and −1.25 m), always with zero inside the interval. The honest reading is therefore a **bracket**: between "no difference" (main estimate, −0.03 m) and "**a possible effect of about one metre less conceded by delaying defenders**", not demonstrated.

**Next step**: place this possible effect in an **overall picture** of delaying against running back, with the other outcomes on the **attack's side** (defender beaten, line broken, ball recovered) and on the **teammates' side** (how many get back behind the ball, double-teaming), written in the plan before computing them."""))

cells.append(md("""## Results saved for the summary (notebook 08)"""))
cells.append(code("""RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
r1, r4 = RES.loc["1. main (context at −1 s)"], RES.loc["4. check (b): without carrier speed"]
out = pd.DataFrame([
    {"notebook": "04", "section": "10", "measure": "metres", "label": "metres gained", "unit": "m", "t": 3.0, "version": "with carrier speed",
     "tau": r1["estimate τ (m)"], "low": r1["95% CI low"], "high": r1["95% CI high"],
     "placebo_beyond": int(np.sum(np.abs(plac) >= abs(tau_main)))},
    {"notebook": "04", "section": "10", "measure": "metres", "label": "metres gained", "unit": "m", "t": 3.0, "version": "without carrier speed",
     "tau": r4["estimate τ (m)"], "low": r4["95% CI low"], "high": r4["95% CI high"]},
    {"notebook": "04", "section": "12", "measure": "metres", "label": "metres gained", "unit": "m", "t": 3.0, "version": "grid",
     "grid_median": SC.tau.median(), "grid_median_H3": SC[SC.H == 3].tau.median(), "grid_positive": (SC.tau > 0).mean(),
     "grid_significant": share_sig, "placebo_p95": p95},
])
out.to_csv(RESULTS / "04_effect.csv", index=False)
out.round(3)"""))

nb.cells = cells
path = str(NB / "04_delay_effect.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
