from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 08 · Summary: delaying or running back, from the duel to the end of the attack

This notebook computes nothing new. It reads the estimates saved by notebooks 04–07 (`results/`) and puts them side by side, in the order in which things happen on the pitch:
1. **the duel** (first 3 s): what the attack gains, what the defence gets;
2. **how the carrier releases the ball**;
3. **the teammates**: who arrives and how;
4. **until the end of the attack** (at most 10 s): danger and recovery.

Every number is the **facing − runs back** difference *in the same situation* (context 1 s before the start, carrier acceleration, match), with the carrier speed among the controls; the version without it is shown alongside. All are associations in two matches.

**How solid each result is.** Each analysis has its own joint 95% band, computed over the family of estimates of that analysis (for example the 36 estimates of the whole duel in notebook 05). In the table:
- **holds**: the joint band excludes zero at least at one instant (and, where a grid of thresholds was run, the grid confirms it);
- **signal**: a simple 95% interval excludes zero, the joint band never does;
- **no difference**: zero is inside the interval.

Some results carry a note that qualifies them (for example "already there at time zero")."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from bodystates import viz

viz.style()
R = pd.concat([pd.read_csv(f, dtype={"notebook": str, "section": str}) for f in sorted((ROOT / "results").glob("0*.csv"))], ignore_index=True)
print(f"{len(R)} saved estimates from notebooks {sorted(R.notebook.unique())}")"""))

cells.append(code("""# stage, finding, notebook, section, measure, instant reported, grid (notebook, section, measure) or None, verdict override, note
CLAIMS = [
    ("1 · the duel (0–3 s)", "metres gained by the attack", "05", "7", "metres", 3.0, ("04", "12", "metres"), None, "null robust to controls, placebo and grid (notebook 04)"),
    ("1 · the duel (0–3 s)", "defender beaten", "05", "7", "beaten", 3.0, None, None, ""),
    ("1 · the duel (0–3 s)", "line broken", "05", "7", "line", 3.0, ("05", "14", "line"), None, "typical value within 3 s: grid median at H = 3 s"),
    ("1 · the duel (0–3 s)", "ball recovered", "05", "7", "recovered", 3.0, None, None, ""),
    ("1 · the duel (0–3 s)", "teammates behind the ball", "05", "7", "behind", 3.0, None, "not an effect",
     "the difference is already there at time zero (notebook 05 § 7.3)"),
    ("1 · the duel (0–3 s)", "double-team on the carrier", "05", "7", "double", 3.0, ("05", "12", "double"), None,
     "also with the nearest teammate as control (§ 13); typical value: grid median"),
    ("2 · how the carrier releases the ball", "carrier still on the ball", "05", "10", "hold", 3.0, None, "holds, at the limit",
     "joint band excludes zero at 3 s (−10.7) by a thin margin, and at 0.5 s with the opposite sign (+3, 99% against 96%)"),
    ("2 · how the carrier releases the ball", "line-breaking pass by the carrier", "05", "11", "line-breaking pass", 3.0, None, None, ""),
    ("2 · how the carrier releases the ball", "carrier loses the ball", "05", "11", "possession lost", 3.0, None, None, ""),
    ("3 · the teammates", "second defender: approach speed", "06", "7", "approach", 3.0, None, None, ""),
    ("3 · the teammates", "second defender: covering", "06", "7", "cover", 3.0, None, None, ""),
    ("3 · the teammates", "second defender: chest towards the ball", "06", "7", "facing", 3.0, None, "isolated point",
     "only at 3 s; +3 to +6 points before, not significant"),
    ("3 · the teammates", "double-team by the second defender", "06", "8", "by_mate", 3.0, None, None, ""),
    ("3 · the teammates", "double-team by another teammate", "06", "8", "by_other", 3.0, None, "holds, at the limit",
     "joint band excludes zero at 1.5 and 2.5 s, by a thin margin"),
    ("4 · until the end of the attack (0–10 s)", "shot", "07", "7", "shot", 10.0, None, None, ""),
    ("4 · until the end of the attack (0–10 s)", "ball in the box", "07", "7", "box", 10.0, None, None, ""),
    ("4 · until the end of the attack (0–10 s)", "ball recovered", "07", "7", "recovered", 10.0, None, None, ""),
    ("4 · until the end of the attack (0–10 s)", "EPV gain", "07", "7", "epv", 10.0, None, None, ""),
]
PRACT = {"m": 1.0, "pp": 5.0, "teammates": 0.25, "m/s": 0.25, "EPV": 0.005}

def pick(nbk, sec, meas, version="with carrier speed"):
    return R[(R.notebook == nbk) & (R.section == sec) & (R.measure == meas) & (R.version == version)].sort_values("t")

rows = []
for stage, label, nbk, sec, meas, t, grid, override, note in CLAIMS:
    curve = pick(nbk, sec, meas)
    r = curve[np.isclose(curve.t, t)].iloc[0]
    a = pick(nbk, sec, meas, "without carrier speed")
    a = a[np.isclose(a.t, t)].iloc[0] if len(a) else None
    joint_at = [f"{x:g}" for x in curve[(curve.joint_low > 0) | (curve.joint_high < 0)].t]
    point = (r.low > 0) or (r.high < 0)
    robust = ""
    if grid is not None:
        g = R[(R.notebook == grid[0]) & (R.section == grid[1]) & (R.measure == grid[2]) & (R.version == "grid")].iloc[0]
        same = max(g.grid_positive, 1 - g.grid_positive)
        grid_ok = (same >= 0.8) and (g.grid_significant > g.placebo_p95)
        robust = (f"grid: {same:.0%} same sign, {g.grid_significant:.0%} significant vs {g.placebo_p95:.0%} by chance "
                  f"({'confirmed' if grid_ok else 'not confirmed'}); median {g.grid_median:+.2f}, at H = 3 s {g.grid_median_H3:+.2f}")
    verdict = override or ("holds" if joint_at else ("signal" if point else "no difference"))
    rows.append({"stage": stage, "finding": label, "unit": r.unit, "at (s)": t, "facing − runs back": r.tau,
                 "95% interval": f"{r.low:+.3g} … {r.high:+.3g}", "joint band excludes zero at (s)": ", ".join(joint_at) or "never",
                 "without carrier speed": f"{a.tau:+.3g}" if a is not None else "", "grid and placebo": robust,
                 "verdict": verdict, "note": note, "where": f"notebook {nbk} § {sec}",
                 "_low": r.low, "_high": r.high, "_jl": r.joint_low, "_jh": r.joint_high})
S = pd.DataFrame(rows)
show = S.drop(columns=[c for c in S.columns if c.startswith("_")]).set_index(["stage", "finding"])
with pd.option_context("display.max_colwidth", 120):
    display(show.round(3))"""))

cells.append(md("""### By match (notebook 05 § 15)
The same model estimated separately in each of the two matches, at 3 s, with the carrier speed."""))
cells.append(code("""rows = []
for meas, label in [("double", "double-team on the carrier"), ("line", "line broken"), ("metres", "metres gained")]:
    row = {"finding": label}
    pooled = R[(R.notebook == "05") & (R.section == "7") & (R.measure == meas) & (R.version == "with carrier speed") & np.isclose(R.t, 3.0)].iloc[0]
    row["pooled"] = f"{pooled.tau:+.2f}" if meas == "metres" else f"{pooled.tau:+.1f}"
    for m in sorted({v.split("match ")[1] for v in R[R.section == "15"].version}):
        r = R[(R.section == "15") & (R.measure == meas) & (R.version == f"with carrier speed, match {m}") & np.isclose(R.t, 3.0)].iloc[0]
        f = (lambda x: f"{x:+.2f}") if meas == "metres" else (lambda x: f"{x:+.1f}")
        row[f"match {m}"] = f"{f(r.tau)} ({f(r.low)} … {f(r.high)})"
    rows.append(row)
pd.DataFrame(rows).set_index("finding")"""))

cells.append(md("""## The whole picture in one figure
Each row is one finding, at the instant shown in the table. To put different units on one axis, every difference is divided by the "small in practice" threshold of the plan (1 m, 5 percentage points, 0.25 teammates, 0.25 m/s, 0.005 EPV): the grey band (−1, +1) is "small in practice". Thin line: 95% interval; thick light bar: joint band. Orange: holds; light orange: holds at the limit; dark grey: signal; grey: no difference; hollow: a difference that is not counted as an effect."""))
cells.append(code("""COL = {"holds": viz.RED, "holds, at the limit": "#e0727a", "signal": viz.INK, "no difference": viz.GRAY,
       "not an effect": viz.GRAY, "isolated point": viz.GRAY}
fig, ax = plt.subplots(figsize=(11, 9.5), layout="constrained")
y = np.arange(len(S))[::-1]
ax.axvspan(-1, 1, color="#eeeeee", zorder=0); ax.axvline(0, color=viz.INK, lw=0.8)
for yy, (_, r) in zip(y, S.iterrows()):
    k = PRACT[r.unit]; col = COL[r.verdict]
    ax.hlines(yy, r._jl / k, r._jh / k, color=col, alpha=0.25, lw=8)
    ax.hlines(yy, r._low / k, r._high / k, color=col, lw=1.6)
    hollow = r.verdict in ("not an effect", "isolated point")
    ax.scatter(r["facing − runs back"] / k, yy, s=60, zorder=3, color="white" if hollow else col, edgecolors=col, linewidths=1.5)
    fmt = {"m": "{:+.2f} m", "pp": "{:+.1f} pp", "teammates": "{:+.2f} teammates", "m/s": "{:+.2f} m/s", "EPV": "{:+.3f} EPV"}[r.unit]
    ax.text(6.6, yy, fmt.format(r["facing − runs back"]), va="center", fontsize=8, color=viz.MUTED)
ax.set_yticks(y, [f"{r.finding} ({r['at (s)']:g} s)" for _, r in S.iterrows()], fontsize=8.5)
stages = S.stage.tolist()
for i in range(1, len(stages)):
    if stages[i] != stages[i - 1]:
        ax.axhline(y[i] + 0.5, color=viz.LINE, lw=0.8)
for st in dict.fromkeys(stages):
    idx = [i for i, s in enumerate(stages) if s == st]
    ax.text(-6.9, y[idx[0]] + 0.35, st, fontsize=9, color=viz.INK, fontweight="bold", va="bottom")
ax.set_xlim(-7, 7.6)
ax.set_xlabel("facing − runs back, in units of the 'small in practice' threshold (grey band = small in practice)")
ax.set_title("delaying (facing the play) against running back, in the same situation", fontsize=11)
fig.savefig(ROOT / "results" / "summary.png", dpi=120, bbox_inches="tight")   # also shown by the 3D viewer
plt.show()"""))
cells.append(md("""**Reading.**
- **The duel (first 3 s).** Delaying does not change the metres the attack gains (−0.03 m; the null holds across controls, placebo and grid), nor how often the first defender is beaten or the ball is recovered. It changes **who arrives**: a teammate double-teams the carrier about **10 points** more often (main specification +13.9 at 3 s; the joint band excludes zero at 1.5–2.5 s; all 1,215 combinations of thresholds positive, median +9.5). The line-breaking passes are a **signal**: +7.2 at 3 s, robust in sign over the grid, typically about +5 points within 3 s, not robust to the joint band. The difference in teammates behind the ball already exists at time zero, so it is not counted as an effect.
- **How the carrier releases the ball.** He releases it sooner (−10.7 points still on the ball at 3 s, at the limit) and more often with a line-breaking pass of his own (+6.6, a signal); he does not lose it more often (−2.8, zero inside).
- **The teammates.** The nearest teammate behaves in the same way (approach speed, covering, double-teams made by him: no difference); the extra double-teams come from teammates who were farther away (+9.8 at 3 s, at the limit of the joint band). The second defender's chest towards the ball at 3 s is an isolated point.
- **Until the end of the attack (10 s).** No difference in shots, ball in the box, recoveries or EPV; the estimates lean towards a more open duel (+6 points of shots, +5 of recoveries), with zero inside every interval.

**In one sentence.** In these two matches, delaying rather than running back is associated with more help on the ball, brought by teammates who arrive from farther away; it is not associated with fewer metres, fewer line-breaking passes or less danger by the end of the attack. The double-team difference goes in the same direction in both matches (+11 and +17 points), although one of the four defending teams does not show it. All are associations; the analyses added after the first results are declared in `docs/PLAN_3B.md`."""))

nb.cells = cells
path = str(NB / "08_summary.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
