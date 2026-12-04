"""Figure 1 of the README: the same run for the tracking, a different body.

Two duels of the study, one in which the first defender faces the play (delays) and
one in which he runs back, chosen by a rule written here:

* clear cases only: facing = sideways or backward for the whole first 0.4 s, runs back =
  running forward (the chest where he runs) for the whole first 0.4 s; in both, the chest
  **towards the ball or side-on, never turned away from it**, for the whole first 0.4 s,
  as for almost all defenders (the chest is mostly turned away from the ball in only 4% of
  the duels of those who run back and 2% of those who face the play), so that what differs
  is the way of moving, not whether the ball is in view;
* the defender's chest known for the whole first second;
* the typical situation of delaying, in open play: the defender in his own half but
  outside the penalty area, the carrier at least 25 m from goal, and the defender in
  front of the carrier, retreating away from him (run within 60° of the line that joins them,
  the same 60° that defines a retreat in the study);
* the body easy to read: at some instant of the first 0.4 s, with the head on the ball, the chest
  points at the ball (within 15°) for the one who faces the play, or where he runs (within 15°) for
  the one who runs back; at least 3 m from the carrier. Each duel is shown at that instant (its
  clearest; the first, if several);
* among those, the pair (one facing, one runs back) whose tracking is the most similar
  in the first 0.4 s: defender speed, angle of the run to his own goal, angle of the
  run to the line from the carrier, distance to the carrier, carrier speed towards
  goal, distance of the defender from his goal (standardised, Euclidean distance).

Top row: what the tracking sees (positions and the run, from above). Bottom row: the
same instant in the 3D viewer (photo mode), seen from high behind the carrier, with the
body states of the tool.

Needs a Chromium-based browser (Chrome, Chromium, Edge, Brave) for the 3D images, found by itself or given
with ``--chrome`` or the CHROME variable, and internet (the viewer loads three.js); without one it exits with code 2.
Output: ``figures/figure1.png`` (and the two clips in ``figures/fig1_viewer/``).
Usage: .venv/bin/python scripts/make_figure1.py [--t 0.2] [--cam duel|side|ball|x,y,z] [--out PATH]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from bodystates import from_tracking, paths, retreat, states, viewer, viz  # noqa: E402

OUT = ROOT / "figures"
VDIR = ROOT / "figures" / "fig1_viewer"
BROWSERS = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge", "brave-browser",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]


def find_browser() -> str | None:
    """A Chromium-based browser: the CHROME variable, else the first of BROWSERS found."""
    for b in ([os.environ["CHROME"]] if os.environ.get("CHROME") else []) + BROWSERS:
        found = shutil.which(b) or (b if Path(b).is_file() else None)
        if found:
            return found
    return None


CHROME = find_browser()
MATCH_VARS = ["speed_post", "angle_to_goal", "angle_from_carrier", "dist_carrier", "carrier_speed_goal", "goal_dist"]
BOX_DEPTH, BOX_HALF_WIDTH = 16.5, 20.16
MIN_CARRIER_GOAL_M = 25.0          # the carrier outside the box (its corner is ~26 m from the goal)
MAX_ANGLE_FROM_CARRIER = 60.0      # the defender retreats away from the carrier (the 60° of the retreat definition)
OWN_HALF_M = 52.5                  # the defender in his own half (distance from his goal line)
CLEAR_DEG = 15.0                   # chest at the ball (facing) or where he runs (runs back), head on the ball
MIN_DIST_CARRIER = 3.0             # metres: a duel, not a tackle
MOVE = {"f": "runs forward", "l": "slides sideways", "b": "backpedals", "s": "still", "u": "unknown"}
FACE = {"b": "towards the ball", "s": "side-on", "k": "back to the ball", "u": "unknown"}
GAZE = {"b": "on the ball", "a": "away from the ball", "u": "unknown"}


def candidates() -> pd.DataFrame:
    eps = pd.concat([retreat.episodes(m) for m in paths.POSE_MATCHES], ignore_index=True)
    eps = eps[eps.group != "unknown"].copy()
    feats = pd.concat([from_tracking.features(m, eps[eps.match_id == m]) for m in paths.POSE_MATCHES], ignore_index=True)
    eps = eps.merge(feats, on="key")
    side_back = eps.share_sideways + eps.share_backward
    eps = eps[((eps.group == "facing") & (side_back >= 1)) | ((eps.group == "runs back") & (side_back <= 0))].copy()
    cov = []
    for m in paths.POSE_MATCHES:
        bs = states.body_states(m).set_index(["player_id", "frame"])[["facing", "gaze", "chest_vs_ball", "chest_vs_run"]]
        for r in eps[eps.match_id == m].itertuples():
            first = bs.reindex(pd.MultiIndex.from_arrays([np.full(26, r.defender_id), np.arange(r.start, r.start + 26)])).reset_index(drop=True)
            first_s = first.facing.astype(str)
            first_04 = first_s.iloc[:11]
            # how readable the body is at each instant of the first 0.4 s: the chest at the ball (facing) or where he runs
            # (runs back), with the head on the ball
            crit = (first.chest_vs_ball if r.group == "facing" else first.chest_vs_run).abs().iloc[:11]
            crit = crit.where(first.gaze.astype(str).iloc[:11] == "ball")
            k = int(crit.idxmin()) if crit.notna().any() else -1
            cov.append((r.key, float((first_s.notna() & (first_s != "unknown")).mean()),
                        float((first_04 == "ball").mean()), float((first_04 == "back").mean()),
                        float(crit.min()) if k >= 0 else np.nan, k))
    eps = eps.merge(pd.DataFrame(cov, columns=["key", "coverage", "chest_ball", "chest_back", "clarity", "clear_k"]), on="key")
    clear_chest = eps.chest_back <= 0          # both: the chest never turned away from the ball in the first 0.4 s
    eps = eps[clear_chest]
    in_box = (eps.goal_dist <= BOX_DEPTH) & (eps.abs_y <= BOX_HALF_WIDTH)
    open_play = ~in_box & (eps.goal_dist <= OWN_HALF_M) & (eps.c_dist_to_goal_m >= MIN_CARRIER_GOAL_M)
    in_front = eps.angle_from_carrier <= MAX_ANGLE_FROM_CARRIER
    readable = (eps.clarity <= CLEAR_DEG) & (eps.dist_carrier >= MIN_DIST_CARRIER)
    return eps[(eps.coverage >= 1.0) & open_play & in_front & readable]


def best_pair(c: pd.DataFrame) -> tuple[pd.Series, pd.Series, float]:
    z = (c[MATCH_VARS] - c[MATCH_VARS].mean()) / c[MATCH_VARS].std()
    F, T = z[c.group == "facing"], z[c.group == "runs back"]
    D = np.sqrt(((F.to_numpy()[:, None, :] - T.to_numpy()[None, :, :]) ** 2).sum(axis=2))
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return c.loc[F.index[i]], c.loc[T.index[j]], float(D[i, j])


def spec(r: pd.Series, cid: str) -> dict:
    story = {"group": r.group, "defender": int(r.defender_id), "carrier": int(r.carrier_id), "mate": None, "doubler": None,
             "events": [], "note": ""}
    return {"id": cid, "title": f"{r.group}: {r.defender}", "section": "chapters", "kind": r.group,
            "start": int(r.start) - 25, "end": int(r.start) + 50, "t0": int(r.start), "defending_team": int(r.team_id), "story": story}


def shoot(k: int, t: float, cam: str, out: Path, extra: str = "") -> None:
    url = f"file://{VDIR / 'index.html'}#c={k}&t={t}&shot&cam={cam}&cues=run,chest,head{extra}"
    subprocess.run([CHROME, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files",
                    "--window-size=900,640", "--force-device-scale-factor=2", "--hide-scrollbars", "--virtual-time-budget=15000",
                    f"--screenshot={out}", url], check=True, capture_output=True)


def side_camera(clip: dict, r: pd.Series, i: int, dist: float = 6.8, height: float = 4.6) -> str:
    """Camera offset from the first defender at right angles to his run, on the side of the main stand (y < 0):
    the body in profile, with where he runs and where his chest points side by side on the ground."""
    me = next(p for p in clip["players"] if p["pid"] == int(r.defender_id))
    a = np.radians(me["run"][i])
    side = np.array([-np.sin(a), np.cos(a)])
    if side[1] > 0:
        side = -side
    return f"{dist * side[0]:.2f},{dist * side[1]:.2f},{height}"


def duel_camera(clip: dict, r: pd.Series, i: int, back: float = 9.0, height: float = 8.0, turn: float = 25.0) -> str:
    """High behind the carrier, aimed at the middle of the first defender and the carrier (viewer option &aim=duel):
    the carrier in front, the defender beyond him, so that where the defender's chest points (to the ball or not) shows."""
    P = {p["pid"]: p for p in clip["players"]}
    d, c = np.array(P[int(r.defender_id)]["pos"][i]), np.array(P[int(r.carrier_id)]["pos"][i])
    u = (c - d) / np.hypot(*(c - d))
    for sgn in (1, -1):                       # turned a little towards the main stand (y < 0)
        a = np.radians(sgn * turn)
        v = np.array([u[0] * np.cos(a) - u[1] * np.sin(a), u[0] * np.sin(a) + u[1] * np.cos(a)])
        if v[1] <= u[1]:
            break
    k = np.hypot(*(c - d)) / 2 + back
    return f"{k * v[0]:.2f},{k * v[1]:.2f},{height}"


def ball_camera(clip: dict, r: pd.Series, i: int, dist: float = 6.0, height: float = 2.1) -> str:
    """Camera offset from the first defender towards the ball: the defender as the carrier sees him."""
    me = next(p for p in clip["players"] if p["pid"] == int(r.defender_id))
    u = np.array(clip["ball"][i][:2]) - np.array(me["pos"][i])
    u = u / np.hypot(*u)
    return f"{dist * u[0]:.2f},{dist * u[1]:.2f},{height}"


def tracking_panel(ax, clip: dict, r: pd.Series, i: int, half: float) -> bool:
    """Positions from above, the defended goal to the right; mirrored (y → −y) when needed so that the carrier is
    always above the defender (the pitch is symmetric). Returns whether it was mirrored."""
    P = {p["pid"]: p for p in clip["players"]}
    me, car = P[int(r.defender_id)], P[int(r.carrier_id)]
    flip = car["pos"][i][1] < me["pos"][i][1]
    xy = lambda q: (q[0], -q[1] if flip else q[1])  # noqa: E731
    x0, y0 = xy(me["pos"][i])
    L, W = clip["pitch"]
    viz.draw_pitch(ax, L, W)
    for p in clip["players"]:
        if p["pos"][i] is None or p["pid"] in (me["pid"], car["pid"]):
            continue
        ax.scatter(*xy(p["pos"][i]), s=46, color=viz.RED if p["team"] == "def" else viz.BLUE, alpha=0.35, lw=0, zorder=2)
    cxy = xy(car["pos"][i])
    ax.scatter(*cxy, s=120, color=viz.BLUE, edgecolors="white", lw=1.2, zorder=4)
    ax.text(cxy[0], cxy[1] + 1.6, "carrier", ha="center", va="bottom", fontsize=8.5, color=viz.BLUE)
    b = clip["ball"][i]
    if b:
        ax.scatter(*xy(b), s=28, color="white", edgecolors=viz.INK, lw=0.9, zorder=5)
    # the run over the first 0.4 s, as the tracking sees it
    t0 = clip["t0"]
    trail = np.array([xy(q) for q in me["pos"][t0:t0 + 11] if q is not None])
    ax.plot(trail[:, 0], trail[:, 1], color=viz.INK, lw=1.2, zorder=3)
    v = (trail[-1] - trail[0]) / 0.4
    ax.add_patch(FancyArrowPatch((x0, y0), (x0 + 0.9 * v[0], y0 + 0.9 * v[1]), arrowstyle="-|>", mutation_scale=14,
                                 color=viz.INK, lw=1.8, zorder=5))
    ax.scatter(x0, y0, s=150, color=viz.RED, edgecolors="white", lw=1.4, zorder=6)
    ax.text(x0, y0 - 1.8, "first defender", ha="center", va="top", fontsize=8.5, color=viz.INK)
    cx, cy = (x0 + cxy[0]) / 2, (y0 + cxy[1]) / 2      # the defender and the carrier in the middle
    ax.set_xlim(cx - half * 1.35, cx + half * 1.35)
    ax.set_ylim(cy - half, cy + half)
    ax.text(0.98, 0.04, f"runs at {np.hypot(*v):.1f} m/s,\n{abs(np.degrees(np.arctan2(v[1], v[0]))):.0f}° from the line to his goal →",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=viz.INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=viz.LINE, lw=0.6))
    return flip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=None, help="instant shown, in seconds from the start of the duel "
                                                          "(default: each duel at its clearest instant of the first 0.4 s)")
    ap.add_argument("--cam", default="duel", help="'side' (at right angles to the run), 'duel' (the same side, further back, framing the "
                                                  "defender and the carrier), 'ball' (from the ball towards the defender) or an offset x,y,z in metres")
    ap.add_argument("--out", default=str(OUT / "figure1.png"), help="output image (default: figures/figure1.png)")
    ap.add_argument("--chrome", default=CHROME, help="path of a Chromium-based browser (default: found by itself)")
    args = ap.parse_args()
    if not args.chrome:
        print("figure 1 skipped: no Chromium-based browser found (install Chrome or Chromium, or pass --chrome PATH)")
        sys.exit(2)
    globals()["CHROME"] = args.chrome
    c = candidates()
    f, t, dist = best_pair(c)
    print(f"{(c.group == 'facing').sum()} facing and {(c.group == 'runs back').sum()} runs-back candidates; distance {dist:.2f}")
    for r in (f, t):
        print(r.key, r.group, r.defender, r.role, {k: round(float(r[k]), 1) for k in MATCH_VARS})
    clips = []
    for m in paths.POSE_MATCHES:
        sp = [spec(r, f"fig1-{r.group.replace(' ', '-')}") for r in (f, t) if r.match_id == m]
        clips += viewer.build_clips(m, sp)
    clips.sort(key=lambda x: 0 if x["id"].endswith("facing") else 1)
    viewer.write(clips, VDIR, title="Figure 1")
    ts = [args.t if args.t is not None else int(r.clear_k) / viewer.FPS for r in (f, t)]
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = []
    for k, (r, clip, tk) in enumerate(zip((f, t), clips, ts), 1):
        i = clip["t0"] + int(round(tk * viewer.FPS))
        png = VDIR / f"shot_{k}.png"
        cam = {"side": side_camera, "duel": duel_camera, "ball": ball_camera}.get(args.cam, lambda *_: args.cam)(clip, r, i)
        shoot(k, tk, cam, png, "&aim=duel" if args.cam == "duel" else "")
        imgs.append(plt.imread(png))

    def gap(clip, r, i):
        P = {p["pid"]: p for p in clip["players"]}
        a, b = np.array(P[int(r.defender_id)]["pos"][i]), np.array(P[int(r.carrier_id)]["pos"][i])
        return float(np.hypot(*(a - b)))
    half = max(gap(c, r, c["t0"] + int(round(tk * viewer.FPS))) for c, r, tk in zip(clips, (f, t), ts)) / 2 + 5   # same scale in both

    viz.style()
    fig = plt.figure(figsize=(11, 9.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.12], hspace=0.04)
    top.suptitle("What the tracking sees: almost the same run", x=0.0, ha="left", fontsize=12.5, fontweight="bold", color=viz.INK)
    bottom.suptitle("What the body shows (pose): two different ways of moving", x=0.0, ha="left", fontsize=12.5,
                    fontweight="bold", color=viz.INK)
    axt, axb = top.subplots(1, 2), bottom.subplots(1, 2)
    mirrored = []
    for col, (r, clip, img, tk) in enumerate(zip((f, t), clips, imgs, ts)):
        i = clip["t0"] + int(round(tk * viewer.FPS))
        me = next(p for p in clip["players"] if p["pid"] == int(r.defender_id))
        if tracking_panel(axt[col], clip, r, i, half):
            mirrored.append(col)
        axt[col].set_title(("FACING THE PLAY (delays)" if r.group == "facing" else "RUNS BACK") +
                           f"\n{r.role}, {r.seconds:.1f} s retreating", fontsize=11, loc="left", color=viz.INK)
        ax = axb[col]
        h, w = img.shape[:2]
        top_, side_ = (0.10, 0.10) if args.cam == "duel" else (0.14, 0.14)
        ax.imshow(img[int(top_ * h):int(0.96 * h), int(side_ * w):int((1 - side_) * w)])
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"the tool: {MOVE[me['move'][i]]} · chest {FACE[me['face'][i]]}\nhead {GAZE[me['gaze'][i]]}",
                     fontsize=10, loc="left", color=viz.INK)
    which = {(0,): "left panel", (1,): "right panel", (0, 1): "both panels"}.get(tuple(mirrored))
    note = f" ({which} mirrored so that the carrier is above)" if which else ""
    view = "from behind the carrier" if args.cam == "duel" else "from the side"
    when = (f"The same instant, {ts[0]:g} s after the first defender starts retreating" if ts[0] == ts[1] else
            f"Each duel at its clearest instant ({ts[0]:g} s and {ts[1]:g} s after the first defender starts retreating)")
    fig.text(0.0, -0.06, f"{when}. Top: from above, his own goal to the right{note}.\n"
             f"Bottom: in 3D, {view}; on the ground where he runs (white), where his chest points (yellow) and his head (purple).\n"
             "Both keep the ball in view: what differs is how they move. Players without pose are not drawn. The two duels were chosen by a rule:\n"
             "clear cases in open play (own half, outside the box, the defender in front of the carrier; in the first 0.4 s the chest never turned away\n"
             "from the ball, and at one instant the chest at the ball or where he runs, with the head on the ball), then the pair whose tracking is the most similar.",
             fontsize=8.5, color=viz.MUTED, ha="left")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
