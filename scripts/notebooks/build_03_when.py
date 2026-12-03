from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 03 · Delay or run back: **when** (part 3a)

**The question.** When the first defender retreats in front of the ball carrier, sometimes he stays **facing the play** (shuffles sideways or backpedals, i.e. he delays) and sometimes he **runs back**. In which situations does he do one or the other?

Here we **do not look at what happens next** (the outcomes): that is question 3b, studied with a plan fixed in advance. This notebook is used to:
1. count how many cases we have;
2. see what they look like;
3. understand in which situations each mode is chosen, and whether similar situations contain both (without that, 3b is impossible).

**Definitions** (`bodystates/retreat.py`)

| | |
|---|---|
| **Ball carrier** | the player of a SkillCorner possession event, from the start to the end of the possession |
| **First defender** | the outfield defender closest to the carrier among those between the carrier and their own goal, within 15 m |
| **Retreats** | runs at least 1.5 m/s in a direction within 60° of his own goal |
| **Episode** | the first defender retreats continuously, with the same carrier, for at least 0.4 s |
| **Group** | decided on the **first 0.4 s**: **runs back** if he runs with the chest where he runs, **facing** if he shuffles sideways or backpedals |

The context is measured at the **start** of the episode: nothing that happens afterwards enters the analysis."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bodystates import extract, match, paths, retreat, states, viz

viz.style()
pd.set_option("display.precision", 2)
EP = pd.concat([retreat.episodes(m) for m in paths.POSE_MATCHES], ignore_index=True)
KNOWN = EP[EP.group != states.UNKNOWN].copy()
COL = {"runs back": viz.GRAY, "facing": viz.RED}"""))

cells.append(md("## 1. How many cases we have\nFrom the frames in which someone has the ball to the classified episodes."))
cells.append(code("""rows = {}
for m in paths.POSE_MATCHES:
    c, d = retreat.carrier_frames(m), retreat.first_defender_frames(m)
    rows[m] = {"frames with a ball carrier": len(c), "… with a first defender within 15 m": len(d),
               "… in which the first defender retreats": int(d.retreating.sum())}
funnel = pd.DataFrame(rows).sum(axis=1).astype(int).to_frame("frames")
print(funnel.to_string())
print()
print(f"Episodes of at least 0.4 s: {len(EP)}")
EP.group.value_counts().rename("episodes").to_frame()"""))
cells.append(md("""**Reading.** There is almost always a first defender within 15 m of the carrier, but he retreats in only about a quarter of the frames: most of the time he is standing, shuffling on the spot or moving towards the carrier. The retreat episodes of at least 0.4 s are **579**: in about **two out of three the defender runs back**, in **one out of four he stays facing the play**, the rest cannot be classified because the pose is missing at the start.

It is a **modest** sample: about 150 "facing" episodes in 2 matches. Enough to describe, but in 3b we will have to be careful."""))

cells.append(md("## 2. What they look like: examples\nFor each group two episodes drawn at random (at least 0.6 s). On the left the first instant (orange defenders, grey attackers, the first defender ringed; black arrows = run, orange = chest); on the right 4 instants of the episode seen from above (light grey bar = shoulders, orange = chest, blue = run)."))
cells.append(code("""rng = np.random.default_rng(11)
picks = {g: KNOWN[(KNOWN.group == g) & (KNOWN.seconds >= 0.6)].sample(2, random_state=rng.integers(1e6)) for g in ("facing", "runs back")}

def moments(e, n=4):
    fs = np.linspace(e.start, min(e.end, e.start + 37), n).round().astype(int)
    return [(int(f), f"{(f - fs[0]) / 25:.1f} s") for f in fs]

records = {}
for m in paths.POSE_MATCHES:
    frames = sorted({f for sel in picks.values() for e in sel[sel.match_id == m].itertuples() for f, _ in moments(e)})
    records[m] = extract.read_frames(paths.pose_archive(m), frames) if frames else {}

def opponent(match_id, team_id):
    return next(t for t in match.teams(match_id) if t != team_id)

for g, sel in picks.items():
    for e in sel.itertuples():
        fig = plt.figure(figsize=(13, 3.4), layout="constrained")
        gs = fig.add_gridspec(1, 5, width_ratios=(1.8, 1, 1, 1, 1))
        a0 = fig.add_subplot(gs[0, 0])
        viz.frame_snapshot(a0, int(e.match_id), int(e.start), attacking_team=int(e.carrier_team), focus=int(e.defender_id),
                           show_chest=True, radius_m=12, title="at the start")
        axs = [fig.add_subplot(gs[0, k]) for k in range(1, 5)]
        viz.filmstrip(axs, records[int(e.match_id)], states.body_states(int(e.match_id)), int(e.match_id), int(e.defender_id),
                      moments(e), attacking_team=int(e.carrier_team), period=int(e.period), show=("chest", "run"))
        fig.suptitle(f"{g} · {e.defender} ({e.role}) · {e.seconds:.1f} s · {e.dist_m:.0f} m from the carrier", x=0.01, ha="left", fontsize=11)
        plt.show()"""))
cells.append(md("""**What we see.** In the "facing" episodes the defender's chest stays towards the carrier while the run goes towards his goal: he retreats while watching the action. In the "runs back" episodes chest and run go together towards his own goal: the defender runs to recover."""))

cells.append(md("## 3. When: the context at the start of the episode\nDistribution of each context variable in the two groups."))
cells.append(code("""vars_ = {"dist_m": "distance from the carrier (m)", "c_speed_to_goal": "carrier speed towards goal (m/s)",
         "c_dist_to_goal_m": "carrier distance from goal (m)", "cover_behind": "teammates behind the defender",
         "def_speed": "defender speed (m/s)"}
fig, axs = plt.subplots(1, 5, figsize=(15, 3), layout="constrained")
for ax, (v, label) in zip(axs, vars_.items()):
    for g in ("runs back", "facing"):
        x = KNOWN.loc[KNOWN.group == g, v]
        bins = np.arange(-0.5, 11.5, 1) if v == "cover_behind" else 15
        ax.hist(x, bins=bins, density=True, histtype="step", lw=2, color=COL[g], label=g)
    ax.set(title=label, yticks=[])
axs[0].legend()
plt.show()
KNOWN.groupby("group")[list(vars_)].median().T.rename(columns=lambda c: f"median {c}")"""))
cells.append(md("""**Reading.** Defenders who stay facing the play tend to be **a little farther** from the carrier (median 7.8 m against 6.4), to face a **slightly slower** carrier towards goal (2.2 m/s against 2.8) and to have **one teammate fewer behind them** (3 against 4). The differences are there but the distributions overlap a lot: neither mode belongs to one type of situation only.

**Careful with the defender's speed.** Defenders who run back are much faster than those who delay, but this is a **consequence** of the mode (one goes slower backwards), not a starting condition. This is why it **must not be used to make situations comparable** in 3b: "matching" on it would mean comparing defenders who run back who run slowly with facing defenders who run fast, i.e. odd cases in both groups."""))

cells.append(md("## 4. A map: distance from the carrier × carrier speed\nIn each cell: share of \"facing\" episodes and number of episodes."))
cells.append(code("""t = KNOWN.assign(distance=pd.cut(KNOWN.dist_m, [0, 5, 8, 15], labels=["< 5 m", "5–8 m", "8–15 m"]),
                speed=pd.cut(KNOWN.c_speed_to_goal, [-10, 1.5, 3.5, 12], labels=["slow (< 1.5)", "medium", "fast (> 3.5)"]))
share = t.pivot_table(index="speed", columns="distance", values="group", aggfunc=lambda s: (s == "facing").mean(), observed=False)
count = t.pivot_table(index="speed", columns="distance", values="group", aggfunc="size", observed=False)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
im = ax.imshow(share.to_numpy(dtype=float), cmap="Oranges", vmin=0, vmax=0.6)
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        ax.text(j, i, f"{share.iat[i, j]:.0%}\\n(n={int(count.iat[i, j])})", ha="center", va="center", fontsize=9)
ax.set_xticks(range(3), share.columns.astype(str)); ax.set_yticks(range(3), share.index.astype(str))
ax.set(xlabel="distance from the carrier", ylabel="carrier towards goal", title="Share of defenders who stay facing the play")
ax.grid(False)
plt.show()"""))
cells.append(md("""**Reading.** What matters is the **combination** of distance and carrier speed:
- **close to a fast carrier** (less than 5 m) defenders almost always run back: only 10% stay facing the play;
- **close to a slow carrier** the opposite happens: 41% stay facing the play, the highest share;
- **far from the carrier** (8–15 m) about a third stay facing the play **whatever his speed**.

This is consistent with what a coach would teach: if the attacker comes at you at full speed you have to run, if he is slow and close you can delay. And **every cell contains both modes**: this is what makes 3b possible, i.e. comparing the two modes in the same situation."""))

cells.append(md("""## 5. Who delays
Two separate questions: **who** the first defender is (his role) and **which phase** the opposing attack is in (according to SkillCorner).

For each group: number of episodes, how many delay, the share and its **95% interval** (the range that very likely contains the "true" value; the fewer the episodes, the wider it is). Two shares can be considered different only if their intervals overlap little."""))
cells.append(code("""from IPython.display import display

def wilson(k, n, z=1.96):
    \"\"\"95% interval of a proportion k/n (Wilson).\"\"\"
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

def share_table(labels, min_n=10, name="group"):
    s = KNOWN.assign(lab=labels)
    counts = s.lab.value_counts()
    s.loc[s.lab.map(counts) < min_n, "lab"] = f"others (fewer than {min_n} episodes each)"
    rows = []
    for lab, g in s.groupby("lab"):
        n, k = len(g), int((g.group == "facing").sum())
        lo, hi = wilson(k, n)
        rows.append({name: lab, "episodes": n, "delay": k, "share": f"{k / n:.0%}",
                     "95% interval": f"{lo:.0%} – {hi:.0%}", "_q": k / n})
    return pd.DataFrame(rows).sort_values("_q", ascending=False).drop(columns="_q").set_index(name)

ROLES = {"Central Defender": "centre back", "Full Back": "full back", "Midfield": "midfielder",
         "Wide Attacker": "wide attacker", "Center Forward": "centre forward"}
PHASES = {"finish": "finish (near the box)", "create": "create (midfield)", "build_up": "build-up",
          "quick_break": "quick break", "transition": "transition (just after the recovery)", "chaotic": "chaotic"}
print("By role of the first defender")
display(share_table(KNOWN.def_group.map(ROLES).fillna(KNOWN.def_group), name="role"))
print("By phase of the opposing attack (SkillCorner)")
display(share_table(KNOWN.phase_type.map(PHASES).fillna("others"), name="phase"))"""))
cells.append(md("""**Reading.**
- **Role**: the only solid difference is between **centre backs** (41%) and **midfielders** (19%): their intervals (32–51% and 14–25%) do not overlap. It fits their tasks: the centre back is the last man in front of the box and has to slow the attacker down; a retreating midfielder is usually running back. Full backs, wide attackers and forwards are in between, with intervals overlapping everyone.
- The "first defender" is not always a defender: when the opponent builds up from the back, he can be a forward or a winger.
- **Phase of the attack**: no useful difference. The two phases with the most episodes (finish and create) give almost the same share; the others have intervals too wide to say anything.
- **Caution**: role and situation go together (centre backs are more often near the box, against slower carriers), so the 41% is partly "the role" and partly "where they are". With 2 matches no ranking of players or teams is possible."""))

cells.append(md("## 6. Is 3b feasible?\nTo compare the two modes we need **similar situations with both modes**. We count the episodes in cells (distance × carrier speed × pitch zone) with at least 5 episodes per group."))
cells.append(code("""t["zone"] = pd.cut(KNOWN.c_dist_to_goal_m, [0, 35, 60, 120], labels=["near goal", "midfield", "far"])
cell = t.groupby(["distance", "speed", "zone"], observed=True).group.agg(
    **{"facing": lambda s: (s == "facing").sum(), "runs back": lambda s: (s == "runs back").sum()})
ok = cell[(cell.facing >= 5) & (cell['runs back'] >= 5)]
print(f"Cells with at least 5 episodes per group: {len(ok)} of {len(cell)}")
print(f"Episodes in those cells: facing {ok.facing.sum()} of {int(cell.facing.sum())}, runs back {ok['runs back'].sum()} of {int(cell['runs back'].sum())}")
ok"""))
cells.append(md("""**Reading.** A good share of the episodes is in situations where both modes exist: the 3b comparison is possible, but on **a few hundred episodes**, not thousands. Consequences for the plan:
- one main outcome, fixed in advance;
- controls: distance from the carrier, carrier speed towards goal, pitch zone, teammates behind — **not** the defender's speed;
- confidence intervals resampling possessions, and results presented as associations."""))

cells.append(md("""## 7. Summary
- **579 episodes** of a first defender retreating in front of the carrier in 2 matches: about **2 in 3 runs back**, **1 in 4 facing the play**, the rest without pose.
- The combination matters: close to a fast carrier defenders almost always run back (10% facing), close to a slow one they often delay (41%), far away about a third stay facing the play whatever the speed. Centre backs delay more than the other roles.
- The situations of the two groups **overlap** enough to allow the 3b comparison, on a few hundred cases.
- The defender's speed is a consequence of the mode and must not be used as a control.

**Next step**: write down the 3b plan (outcome, controls, method) before computing any outcome (`docs/PLAN_3B.md`, notebook 04)."""))

nb.cells = cells
path = str(NB / "03_delay_when.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
