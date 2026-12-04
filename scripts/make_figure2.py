"""Figure 2 of the README: delaying keeps the metres the same but brings help more often.

Two panels with the same form: the estimate facing − runs back, in the same situation, at the six
instants of the duel (dot, 95% interval, joint band over the 36 estimates of the duel), against a
grey band of "small in practice" (the plan's thresholds: 1 m, 5 points).

* left: metres gained by the attack (notebook 05 § 7; grid of notebook 04 § 12);
* right: a teammate engages the carrier (notebook 05 § 7; grid of notebook 05 § 12).

The estimates are read from ``results/*.csv`` (nothing is re-estimated); the raw values in the
subtitles come from the 541 duels of the study.

Output: ``figures/figure2.png``.
Usage: .venv/bin/python scripts/make_figure2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import duel, paths, retreat, viz  # noqa: E402

OUT = ROOT / "figures"
RES = ROOT / "results"
COLOR = {"metres": viz.BLUE, "double": viz.RED}     # the attack's metres in blue, the defending team's help in red (as in figure 1)


def duels() -> pd.DataFrame:
    eps = pd.concat([retreat.episodes(m) for m in paths.POSE_MATCHES], ignore_index=True)
    eps = eps[eps.group != "unknown"]
    rec = pd.concat([duel.duel_record(m, eps[eps.match_id == m]) for m in paths.POSE_MATCHES], ignore_index=True)
    return eps.merge(rec, on="key")


def estimates() -> pd.DataFrame:
    return pd.concat([pd.read_csv(f, dtype={"notebook": str, "section": str}) for f in sorted(RES.glob("0*.csv"))], ignore_index=True)


def est(R, sec, meas, version="with carrier speed"):
    return R[(R.notebook == "05") & (R.section == sec) & (R.measure == meas) & (R.version == version)].sort_values("t")


def est_marks(ax, e, color, width=0.08):
    for r in e.itertuples():
        if r.low == 0 and r.high == 0:            # the event cannot have happened yet
            continue
        ax.add_patch(plt.Rectangle((r.t - width, r.joint_low), 2 * width, r.joint_high - r.joint_low, color=color, alpha=0.18, lw=0))
        ax.plot([r.t, r.t], [r.low, r.high], color=color, lw=1.8, solid_capstyle="round")
        ax.scatter([r.t], [r.tau], s=34, color=color, edgecolors="white", linewidths=1.2, zorder=3)
    ax.axhline(0, color=viz.INK, lw=0.8)


def f1(x):
    return f"{x:+.1f}".replace("-", "−")


def f2(x):
    return f"{x:+.2f}".replace("-", "−")


def figure2(d: pd.DataFrame, R: pd.DataFrame):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    share = {g: 100 * float((d.loc[d.group == g, "t_double"] <= 3).mean()) for g in ("facing", "runs back")}
    raw_m = {g: d.loc[d.group == g, "gain_3"].mean() for g in ("facing", "runs back")}
    gm = R[(R.notebook == "04") & (R.section == "12") & (R.version == "grid")].iloc[0]
    gd = R[(R.notebook == "05") & (R.section == "12") & (R.version == "grid")].iloc[0]
    panels = [
        (a1, "metres", "Metres gained by the attack", "no difference", 1.0, (-3, 3), "metres",
         lambda e: f"{f2(e.tau)} m at 3 s [{f2(e.low)}, {f2(e.high)}] · typical over 1,215 threshold choices {f2(gm.grid_median_H3)} m"
                   f"\nraw: {raw_m['facing']:.1f} m facing the play, {raw_m['runs back']:.1f} m running back (the carriers were slower)"),
        (a2, "double", "A teammate engages the carrier", "holds", 5.0, (-10, 35), "percentage points",
         lambda e: f"{f1(e.tau)} points at 3 s [{f1(e.low)}, {f1(e.high)}] · typical over 1,215 threshold choices ≈ "
                   f"{f1(round(gd.grid_median_H3)).replace('.0', '')}\nraw: {share['facing']:.0f}% of duels facing the play, "
                   f"{share['runs back']:.0f}% running back"),
    ]
    for ax, meas, title, v, small, ylim, unit, sub in panels:
        e = est(R, "7", meas)
        ax.axhspan(-small, small, color="#eceef1", lw=0, zorder=0)
        ax.text(0.75, -0.25 * small, "small in\npractice", fontsize=8, color=viz.MUTED, va="top", ha="center")
        est_marks(ax, e, COLOR[meas])
        ax.set_ylim(*ylim)
        ax.set_xlim(0.2, 3.25)
        ax.set_xticks([0.5, 1, 1.5, 2, 2.5, 3], ["0.5 s", "1 s", "1.5 s", "2 s", "2.5 s", "3 s"])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("time since the first defender starts retreating", fontsize=9)
        ax.set_ylabel(f"facing − runs back ({unit})", fontsize=9)
        ticks = np.arange(ylim[0], min(ylim[1], 30) + 1e-9, 1 if unit == "metres" else 10)
        ax.set_yticks(ticks, [("+" if x > 0 else "−" if x < 0 else "") + f"{abs(x):g}" for x in ticks])
        ax.set_title(f"{title}\n\n", fontsize=11.5, loc="left")
        ax.text(0, 1.035, sub(e.iloc[-1]), transform=ax.transAxes, fontsize=8.6, color=viz.MUTED, va="bottom")
        last = e.iloc[-1]                        # the raw values at 3 s, written above the estimate
        raw = (f"{share['facing']:.0f}% vs {share['runs back']:.0f}%\nof duels" if meas == "double"
               else f"{raw_m['facing']:.1f} m vs {raw_m['runs back']:.1f} m\ngained")
        ax.text(last.t, last.joint_high + 0.018 * (ylim[1] - ylim[0]), raw, ha="center", va="bottom",
                fontsize=8.5, color=COLOR[meas], fontweight="bold", linespacing=1.1)
    fig.suptitle("Delaying instead of running back: the attack gains the same metres, but help arrives more often",
                 x=0.01, ha="left", fontsize=12.5, color=viz.INK)
    fig.text(0.01, -0.06, "Facing the play − running back, in the same situation (context 1 s before the start, carrier acceleration, match); "
             "541 duels in two matches.\nEach dot: the difference between the two groups by that instant · line: 95% interval · "
             "light bar: joint band over the 36 estimates of the duel · grey band: small in practice (1 m, 5 points).", fontsize=8.5, color=viz.MUTED, ha="left")
    return fig


def main() -> None:
    viz.style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = figure2(duels(), estimates())
    out = OUT / "figure2.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
