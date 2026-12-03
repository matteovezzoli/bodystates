"""Static figures (matplotlib) for the notebooks and, later, the README.

One colour mapping across the project: orange = defenders and where the
presser's chest faces, black = where the presser runs, blue = the ball carrier
and the pass played, grey = other attackers and options. Pitches are drawn with
the attack towards +x.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from . import match, pose
from .geometry import angdiff, circular_mean

RED, GRAY, BLUE = "#c8323c", "#898781", "#2a78d6"        # defending team / facing the play: red; attacking team: blue
INK, MUTED, LINE, GRID = "#0b0b0b", "#51555b", "#c3c6cc", "#e2e4e8"
POSE_FPS = 25


def style() -> None:
    """Recessive axes and grid, left-aligned titles."""
    plt.rcParams.update({
        "figure.dpi": 110, "figure.figsize": (8, 3.6), "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False,
    })


def draw_pitch(ax, length: float = 105.0, width: float = 68.0, color: str = LINE, lw: float = 0.8) -> None:
    L, W = length / 2, width / 2
    kw = dict(color=color, lw=lw, zorder=0)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec=color, lw=lw, zorder=0))
    for s in (-1, 1):
        for depth, half in ((16.5, 20.16), (5.5, 9.16)):
            ax.plot([s * L, s * (L - depth), s * (L - depth), s * L], [-half, -half, half, half], **kw)
        ax.plot([s * L, s * (L + 1.5), s * (L + 1.5), s * L], [-3.66, -3.66, 3.66, 3.66], **kw)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _zoom(ax, points, margin: float = 6.0, min_hw: float = 14.0, min_hh: float = 10.0) -> None:
    """Zoom on `points` with the same aspect ratio in every panel."""
    pts = np.vstack(points)
    pts = pts[~np.isnan(pts).any(axis=1)]
    (x0, y0), (x1, y1) = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    hw, hh = max((x1 - x0) / 2, min_hw), max((y1 - y0) / 2, min_hh)
    hw, hh = max(hw, hh * 1.45), max(hh, hw / 1.45)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set_xlim(cx - hw, cx + hw)
    ax.set_ylim(cy - hh, cy + hh)


def _arrow(ax, origin, heading_deg: float, length: float, color: str, lw: float = 1.4) -> None:
    tip = origin + length * np.array([np.cos(np.radians(heading_deg)), np.sin(np.radians(heading_deg))])
    ax.annotate("", xy=tuple(tip), xytext=tuple(origin), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10))


def _flip(heading: float, sign: int) -> float:
    """Heading in the attack-towards-+x frame."""
    return heading if sign > 0 else float(angdiff(heading, 180))


HEAD = "#7b4fc9"  # purple: where the head points

#: Segments drawn in the top view: (joint, joint, line width). Arms and legs are
#: left out on purpose: seen from above they hide the orientation.
TOP_SEGMENTS = (("lShoulder", "rShoulder", 3.0), ("lHip", "rHip", 1.6), ("lEar", "rEar", 1.4),
                ("lAnkle", "lBigToe", 1.2), ("rAnkle", "rBigToe", 1.2))


def body_panel(ax, match_id: int, player_id: int, first: int, last: int, *, attacking_team: int,
               period: int, every: int = 5, focus_color: str = RED, show_head: bool = False,
               arrows: bool = True, title: str | None = None) -> None:
    """One player's movement between two frames with chest and run every `every` frames.

    Attack of `attacking_team` towards +x. Line: the player's path (`focus_color`);
    orange arrows: where the chest faces; purple arrows (if `show_head`): where
    the head points; black arrows: where the player runs (last 0.4 s). Chest and
    head are smoothed as in :mod:`bodystates.states`. Dots: everyone at `last`
    (blue = player in possession, orange = the other team of `attacking_team`,
    grey = its teammates), white = ball.
    """
    from . import motion  # local import keeps viz importable without the motion helpers

    pl = match.pose_players(match_id)
    w = int(round(motion.WINDOW_S * POSE_FPS))
    rows = match.frame_rows(pl, first - w, last).copy()
    sign = match.attack_sign(match_id, attacking_team, period)
    rows[["x", "y"]] *= sign
    me = rows[rows.player_id == player_id].copy()
    me = me.join(pose.smooth_headings(me, frames=5, columns=("torso", "head")))
    me = me.join(motion.run_table(me))
    draw_pitch(ax, *match.pitch_size(match_id))
    path = me[me.frame >= first]
    ax.plot(path.x, path.y, color=focus_color, lw=1.6, alpha=0.8, zorder=2)
    for s in (path.iloc[::every].itertuples() if arrows else ()):
        p = np.array([s.x, s.y])
        if not np.isnan(s.torso):
            _arrow(ax, p, _flip(s.torso, sign), 1.5, RED, lw=1.6)
        if show_head and not np.isnan(s.head):
            _arrow(ax, p, _flip(s.head, sign), 1.5, HEAD, lw=1.2)
        if not np.isnan(s.run_deg) and s.run_speed >= 1:
            _arrow(ax, p, s.run_deg, 1.5, INK, lw=1.0)  # run computed on flipped positions already
    now = rows[rows.frame == last]
    fr = match.pose_frames(match_id)
    holder = fr.possession_player_id.get(last, -1)
    attackers, others = now[now.team_id == attacking_team], now[now.team_id != attacking_team]
    for df, color in ((attackers[attackers.player_id != holder], GRAY), (others, RED),
                      (attackers[attackers.player_id == holder], BLUE)):
        if len(df):
            ax.scatter(df.x, df.y, s=60, color=color, alpha=np.where(df.detected, 1.0, 0.45), lw=0, zorder=3)
    focus = now[now.player_id == player_id]
    ax.scatter(focus.x, focus.y, s=180, facecolors="none", edgecolors=INK, lw=1.1, zorder=3)
    points = [path[["x", "y"]].to_numpy(float), focus[["x", "y"]].to_numpy(float)]
    if last in fr.index:
        b = fr.loc[last, ["ball_x", "ball_y"]].to_numpy(float) * sign
        ax.scatter([b[0]], [b[1]], s=26, color="white", edgecolors=INK, lw=1, zorder=5)
        if len(focus) and np.hypot(*(b - focus[["x", "y"]].to_numpy(float)[0])) < 20:
            points.append(b[None, :])  # keep the ball in view when it is close
    _zoom(ax, points, margin=5.0, min_hw=9.0, min_hh=6.0)
    if title:
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)


RUN = BLUE          # where a player runs, in the compass views (distinct from every black element)
SHOULDERS = "#bcc0c6"


def compass(ax, joints: dict, *, sign: int = 1, ball_xy=None, run_deg: float = np.nan,
            show: tuple = ("chest", "run"), labels: bool = True, title: str | None = None) -> None:
    """One player at one instant, seen from above and centred, with few large arrows.

    Light grey bar: the shoulders (from the raw joints). Arrows of length 1:
    chest (orange) and head (purple) computed from the same joints, run (blue,
    `run_deg` already in the +x frame), each named at its tip if `labels`. Grey
    dotted line + white dot: where the ball is (`ball_xy`, raw pitch
    coordinates). `show` picks the arrows to draw. Attack of the reference team
    towards +x.
    """
    xy = {k: np.array(v["xyz"][:2], dtype=float) * sign for k, v in joints.items()}
    torso, _, head, *_ = pose.orientation(joints)
    if "lShoulder" in xy and "rShoulder" in xy:
        mid = (xy["lShoulder"] + xy["rShoulder"]) / 2
        half = (xy["rShoulder"] - xy["lShoulder"]) / 2
        half = half / max(np.hypot(*half), 1e-9) * 0.42
        ax.plot([-half[0], half[0]], [-half[1], half[1]], color=SHOULDERS, lw=5, solid_capstyle="round", zorder=2)
    else:
        mid = np.mean(list(xy.values()), axis=0)
    if ball_xy is not None:
        d = np.asarray(ball_xy, dtype=float) * sign - mid
        d = d / max(np.hypot(*d), 1e-9)
        ax.plot([0, 1.25 * d[0]], [0, 1.25 * d[1]], color=MUTED, lw=1.5, ls=":", zorder=1)
        ax.scatter([1.25 * d[0]], [1.25 * d[1]], s=40, color="white", edgecolors=INK, lw=1, zorder=4)
        ax.text(1.25 * d[0], 1.25 * d[1] - 0.22, "ball", fontsize=8, color=MUTED, ha="center", va="center")
    arrows = {"chest": (torso, RED, 2.6, "chest"), "head": (head, HEAD, 2.6, "head"),
              "run": (run_deg, RUN, 2.2, "run")}
    for name in show:
        angle, color, lw, label = arrows[name]
        if not np.isnan(angle):
            a = angle if name == "run" else _flip(angle, sign)
            _arrow(ax, np.zeros(2), a, 1.0, color, lw=lw)
            if labels:
                tip = 1.12 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
                ax.text(tip[0], tip[1], label, fontsize=8, color=color, ha="center", va="center", zorder=5,
                        fontweight="bold")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Circle((0, 0), 1.45, fill=False, ec=GRID, lw=0.8))
    if title:
        ax.set_title(title, fontsize=9, color=INK)


def frame_snapshot(ax, match_id: int, frame: int, *, attacking_team: int, focus: int | None = None,
                   show_chest: bool, radius_m: float = 14.0, title: str | None = None) -> None:
    """Players around the ball (or around `focus`, if given) at one frame, attack of `attacking_team` towards +x.

    Every player within `radius_m` of the ball with an arrow for where they run
    (black, as tracking sees it); with `show_chest`, defenders also get an orange
    arrow for where their chest faces (as pose sees it). `focus` is ringed.
    """
    from . import motion

    pl = match.pose_players(match_id)
    w = int(round(motion.WINDOW_S * POSE_FPS))
    rows = match.frame_rows(pl, frame - w, frame).copy()
    period = int(match.pose_frames(match_id).loc[frame, "period"])
    sign = match.attack_sign(match_id, attacking_team, period)
    rows[["x", "y"]] *= sign
    rows = rows.join(motion.run_table(rows))
    rows = rows.join(pose.smooth_headings(rows, frames=5, columns=("torso",)))
    now = rows[rows.frame == frame]
    ball = match.pose_frames(match_id).loc[frame, ["ball_x", "ball_y"]].to_numpy(float) * sign
    centre = ball
    if focus is not None and focus in set(now.player_id):  # centre on the player in focus
        centre = now.loc[now.player_id == focus, ["x", "y"]].to_numpy(float)[0]
    near = now[np.hypot(now.x - centre[0], now.y - centre[1]) < radius_m]
    draw_pitch(ax, *match.pitch_size(match_id))
    for p in near.itertuples():
        defender = p.team_id != attacking_team
        ax.scatter([p.x], [p.y], s=90, color=RED if defender else GRAY, zorder=3)
        if not np.isnan(p.run_deg) and p.run_speed >= 1:
            _arrow(ax, np.array([p.x, p.y]), p.run_deg, max(0.5 * p.run_speed, 1.2), INK, lw=1.3)
        if show_chest and defender and not np.isnan(p.torso):
            _arrow(ax, np.array([p.x, p.y]), _flip(p.torso, sign), 2.2, RED, lw=2.2)
    if focus is not None and focus in set(near.player_id):
        f = near[near.player_id == focus]
        ax.scatter(f.x, f.y, s=260, facecolors="none", edgecolors=INK, lw=1.2, zorder=3)
    ax.scatter([ball[0]], [ball[1]], s=36, color="white", edgecolors=INK, lw=1.2, zorder=5)
    ax.set_xlim(centre[0] - radius_m, centre[0] + radius_m)
    ax.set_ylim(centre[1] - radius_m * 0.7, centre[1] + radius_m * 0.7)
    if title:
        ax.set_title(title, fontsize=10, loc="left", color=INK)


def filmstrip(axs, records: dict, states_df: pd.DataFrame, match_id: int, player_id: int, moments, *,
              attacking_team: int, period: int, show=("chest", "run")) -> None:
    """One :func:`compass` per (frame, label) in `moments`, for one player.

    `records` are full pose records (:func:`bodystates.extract.read_frames`) for
    those frames; `states_df` is :func:`bodystates.states.body_states` of the
    match, for the run direction and speed.
    """
    sign = match.attack_sign(match_id, attacking_team, period)
    fr = match.pose_frames(match_id)
    st = states_df.set_index(["player_id", "frame"])
    for ax, (f, label) in zip(axs, moments):
        player = next((p for p in records.get(int(f), {}).get("player_data") or [] if p["player_id"] == player_id), None)
        if player and player.get("joints") and f in fr.index:
            run = st["run_deg"].get((player_id, int(f)), np.nan)
            speed = st["speed"].get((player_id, int(f)), np.nan)
            compass(ax, player["joints"], sign=sign, ball_xy=fr.loc[f, ["ball_x", "ball_y"]].to_numpy(float),
                    run_deg=_flip(float(run), sign) if pd.notna(run) and speed >= 1 else np.nan, show=show, title=label)
        else:
            ax.axis("off")
            ax.set_title(f"{label}\nno pose", fontsize=8)


def body_legend(fig, focus_color: str = RED, loc: str = "outside lower center", show_head: bool = False,
                **kwargs) -> None:
    """Legend for :func:`body_panel` figures (needs ``layout="constrained"``)."""
    handles = [
        Line2D([], [], color=focus_color, lw=1.6, label="path of the player in focus"),
        Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=INK, label="player in focus (at the end)"),
        Line2D([], [], color=RED, lw=1.6, marker=">", ms=5, label="where the chest points"),
        *([Line2D([], [], color=HEAD, lw=1.2, marker=">", ms=5, label="where the head points")] if show_head else []),
        Line2D([], [], color=INK, lw=1.0, marker=">", ms=5, label="where he runs"),
        Line2D([], [], ls="", marker="o", ms=7, color=BLUE, label="ball carrier"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK, label="ball"),
    ]
    fig.legend(handles=handles, loc=loc, ncol=3, fontsize=8, **kwargs)


def chain_panel(ax, o, *, length: float = 105.0, width: float = 68.0, title: str | None = None) -> None:
    """The main outcome of one episode (a row of :func:`bodystates.outcomes.controlled_gain`), attack towards +x.

    Black circle: the carrier at the start; solid lines: players carrying the
    ball; dashed blue arrows: completed passes; star: the last point where the
    attack controlled the ball; grey square: the first defender at the start.
    The arrow at the bottom measures the metres gained towards goal.
    """
    draw_pitch(ax, length, width)
    pts = [(o.x0, o.y0), (o.x1, o.y1), (o.xd, o.yd)]
    prev = None
    for _, _, _, xa, ya, xb, yb in o.steps:
        if prev is not None:
            ax.annotate("", xy=(xa, ya), xytext=prev, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, ls="--"))
        ax.plot([xa, xb], [ya, yb], color=INK, lw=2.2, solid_capstyle="round")
        prev = (xb, yb)
        pts += [(xa, ya), (xb, yb)]
    ax.scatter([o.xd], [o.yd], marker="s", s=60, color=GRAY, zorder=4)
    ax.scatter([o.x0], [o.y0], s=90, color=INK, zorder=5)
    ax.scatter([o.x1], [o.y1], marker="*", s=220, color=RED, ec=INK, lw=0.6, zorder=6)
    _zoom(ax, [np.array(pts)], margin=5, min_hw=12, min_hh=8)
    y_lo = ax.get_ylim()[0] + 1.5
    ax.annotate("", xy=(o.x1, y_lo), xytext=(o.x0, y_lo), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.6))
    for x in (o.x0, o.x1):
        ax.plot([x, x], [y_lo, ax.get_ylim()[1]], color=RED, lw=0.6, ls=":")
    ax.text((o.x0 + o.x1) / 2, y_lo + 0.8, f"{o.gain_m:+.1f} m", ha="center", va="bottom", fontsize=10,
            color=RED, fontweight="bold")
    ax.set_title(title or "", fontsize=9, loc="left")


def duel_panel(ax, o, d, *, length: float = 105.0, width: float = 68.0, horizon_s: float = 3.0,
               title: str | None = None) -> None:
    """The whole duel of one episode, attack towards +x.

    `o` is its row of :func:`bodystates.outcomes.controlled_gain` (at the horizon),
    `d` its row of :func:`bodystates.duel.duel_record`. Attack in black and blue:
    black circle = the carrier at the start, black lines = players carrying the
    ball, dashed blue arrows = completed passes, white star = the last point
    controlled within the horizon, × = where the defender is beaten. Defence in
    orange: square = the first defender at the start and his path, circles = his
    teammates at the horizon (filled if behind the ball). White dot = the ball at
    the horizon; the dotted line marks "behind the ball" (to its right).
    """
    draw_pitch(ax, length, width)
    pts = [(o.x0, o.y0), (o.x1, o.y1)]
    prev = None
    for _, _, _, xa, ya, xb, yb in o.steps:
        if prev is not None:
            ax.annotate("", xy=(xa, ya), xytext=prev, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, ls="--"))
        ax.plot([xa, xb], [ya, yb], color=INK, lw=2.2, solid_capstyle="round", zorder=4)
        prev = (xb, yb)
        pts += [(xa, ya), (xb, yb)]
    px, py = d.path_d
    ax.plot(px, py, color=RED, lw=1.6, zorder=3)
    ax.scatter([px[0]], [py[0]], marker="s", s=55, color=RED, zorder=5)
    pts += list(zip(px, py))
    mates = np.array(d.mates_end, dtype=float) if isinstance(d.mates_end, list) else np.empty((0, 3))
    if len(mates):
        ax.scatter(mates[:, 0], mates[:, 1], s=34, facecolors=np.where(mates[:, 2] > 0, RED, "white"),
                   edgecolors=RED, lw=1.2, zorder=3)
        pts += [tuple(r[:2]) for r in mates]
    bx, by = d.ball_end
    ax.axvline(bx, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.scatter([bx], [by], s=40, color="white", ec=INK, lw=1.0, zorder=6)
    ax.scatter([o.x0], [o.y0], s=80, color=INK, zorder=6)
    ax.scatter([o.x1], [o.y1], marker="*", s=200, color="white", ec=INK, lw=0.9, zorder=7)
    if np.isfinite(d.beaten_x):
        ax.scatter([d.beaten_x], [d.beaten_y], marker="X", s=110, color=INK, ec="white", lw=0.8, zorder=8)
    _zoom(ax, [np.array(pts)], margin=3, min_hw=14, min_hh=9)
    ax.set_title(title or "", fontsize=8.5, loc="left")


def duel_text(d, horizon_s: float = 3.0) -> str:
    """The events of one duel (a row of :func:`bodystates.duel.duel_record`) in three short lines."""
    def when(t, extra=""):
        return f"{t:.1f} s{extra}" if np.isfinite(t) else "no"
    line = {"first_line_break": "first line", "second_last_line_break": "second-last line",
            "last_line_break": "last line"}.get(d.line, "")
    dbl = f" ({d.double_subtype.replace('_', ' ')})" if np.isfinite(d.t_double) else ""
    other = (f" · engagement on another attacker: {d.t_double_any:.1f} s"
             if np.isfinite(d.t_double_any) and not d.double_any_on_carrier else "")
    return (f"beaten: {when(d.t_beaten, f' ({d.beaten_via})' if np.isfinite(d.t_beaten) else '')} · "
            f"line broken: {when(d.t_line, f' ({line})' if line else '')} · recovered: {when(d.t_recovered)}\n"
            f"double-team on the carrier: {when(d.t_double, dbl)}{other}"
            f"{' · a teammate already on him at the start' if d.engaged_at_start else ''}\n"
            f"teammates behind the ball: {d['behind_-1']:.0f} at −1 s → {d[f'behind_{horizon_s:g}']:.0f} at {horizon_s:g} s")
