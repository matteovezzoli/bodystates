"""Blind check of the study's groups (validation v4): does the author see the same choice as the tool?

The study splits the duels by what the first defender does in the first 0.4 s of
his retreat: ``runs back`` (he runs with his chest where he runs) or ``facing`` (he
moves sideways or backwards, facing the play). This script draws 40 of the 541
duels (20 per group, seed 2027) for a blind check: the author watches each duel in
3D, from 0.5 s before to 1.2 s after the start, and says how the defender moves
between the marks "inizio" and "fine" (the 0.4 s that decide the group), without
knowing the tool's group.

Duels already shown to the author are left out: the chapters and the random
examples of the 3D viewer and the two duels of figure 1.

Output: ``validation/v4/key.csv`` (the tool's group is in the column ``gruppo``; the
labelling page reads only id, tipo, match_id, player_id, start and end). Then:
``.venv/bin/python scripts/make_validation_3d.py v4`` writes the labelling page.
The answers use the same words as validation v2: corre (= runs back), lato or
indietro (= facing), ? (cannot tell).

Usage: .venv/bin/python scripts/make_validation_duels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import make_figure1  # noqa: E402
import make_viewer  # noqa: E402

OUT = ROOT / "validation" / "v4"
SEED = 2027
PER_GROUP = 20


# The 18 duels the author had seen when the sample was drawn (1 December 2026): the four chapters and the
# twelve random examples of the 3D viewer, and the two duels of figure 1. Written out because the viewer's
# chapters may change later (the "no help" chapter did on 2 December); `shown_keys()` gives the same set
# with the rules of 1 December.
SHOWN_ON_1_DECEMBER = {
    "1925299:11897:117372", "1925299:11897:126400", "1925299:287934:46207", "1925299:51043:39742", "1925299:51694:143016",
    "1925299:51694:6770", "1925299:560989:26465", "1925299:560989:74590", "1925299:809869:136440", "1925299:966114:80912",
    "1925299:966115:143192", "1996435:50949:56585", "1996435:51000:135680", "1996435:51644:135608", "1996435:51646:55548",
    "1996435:560893:95348", "1996435:795547:20088", "1996435:808608:140192"}


def shown_keys() -> set[str]:
    """The same set recomputed: viewer chapters with the rules of 1 December, random examples, figure 1."""
    d = make_viewer.duels()
    old = [((d.group == "facing") & (d.t_double <= 2) & (d.double_player != d.mate_id), "both"),
           ((d.group == "runs back") & ~(d.t_double <= 3), "defender"),
           ((d.group == "facing") & (d.release == "line-breaking pass"), "defender"),
           ((d.group == "runs back") & (d.beaten_via == "carrier"), "defender")]
    keys = set()
    for sel, by in old:
        c = d[sel].copy()
        c["score"] = c.cov_defender if by == "defender" else c.cov_defender + c.cov_doubler.fillna(0)
        keys.add(c.sort_values(["score", "key"], ascending=[False, True]).iloc[0].key)
    keys |= set(pd.concat([g.sample(3, random_state=make_viewer.SEED) for _, g in d.groupby("kind")]).key)
    f, t, _ = make_figure1.best_pair(make_figure1.candidates())
    return keys | {f.key, t.key}


def main() -> None:
    from bodystates import paths, retreat

    eps = pd.concat([retreat.episodes(m) for m in paths.POSE_MATCHES], ignore_index=True)
    eps = eps[eps.group != "unknown"]
    seen = SHOWN_ON_1_DECEMBER
    pool = eps[~eps.key.isin(seen)]
    print(f"{len(eps)} duels, {len(seen)} already shown, {len(pool)} in the pool "
          f"({(pool.group == 'facing').sum()} facing, {(pool.group == 'runs back').sum()} runs back)")
    s = pd.concat([g.sample(PER_GROUP, random_state=SEED) for _, g in pool.groupby("group")])
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)          # mixed order on the page
    key = pd.DataFrame({"id": [f"d{k:03d}" for k in range(1, len(s) + 1)], "tipo": "duello", "gruppo": s.group,
                        "match_id": s.match_id, "player_id": s.defender_id, "name": s.defender, "role": s.role,
                        "start": s.start, "end": s.start + retreat.CLASSIFY_FRAMES - 1,
                        "share_sideways": s.share_sideways.round(2), "share_backward": s.share_backward.round(2),
                        "key": s.key})
    OUT.mkdir(parents=True, exist_ok=True)
    key.to_csv(OUT / "key.csv", index=False)
    print(f"{OUT / 'key.csv'}: {len(key)} duels ({(key.gruppo == 'facing').sum()} facing, {(key.gruppo == 'runs back').sum()} runs back)")


if __name__ == "__main__":
    main()
