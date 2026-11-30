"""Validation v3 (23 November 2026): the stricter rule for checks of the ball, on new cases.

After validation v2 the rule of :func:`bodystates.states.ball_checks` was made
stricter (head away for at least 0.2 s before and after, ball at least 5 m away).
This set checks it on cases never seen before, labelled blind by the author:

* 15 checks kept by the new rule (``gruppo = tenuto``);
* 10 checks of the first rule that the new rule drops (``gruppo = tolto``).

Outfield defenders whose team is out of possession, ball within 30 m; cases
that overlap a case of validation v2 are excluded. The page is built with
``scripts/make_validation_3d.py v3`` and shows no proposed reading.

Outputs in ``validation/v3/``: ``key.csv`` (not to be opened before labelling).
Usage: .venv/bin/python scripts/make_validation_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bodystates import paths, states  # noqa: E402

OUT = ROOT / "validation" / "v3"
SEED = 2028
N_KEPT, N_DROPPED = 15, 10


def main() -> None:
    S = pd.concat([states.body_states(m) for m in paths.POSE_MATCHES], ignore_index=True)
    near = lambda e: e[(e.phase == "out of possession") & (e.role != "GK") & (e.ball_m < 30)]  # noqa: E731
    new = near(states.ball_checks(S))
    old = near(states.ball_checks(S, strict=False))
    dropped = old[~old.key.isin(set(new.key))]
    v2 = pd.read_csv(ROOT / "validation" / "key.csv")

    def fresh(e: pd.DataFrame) -> pd.DataFrame:
        m = e.merge(v2[["match_id", "player_id", "start"]], on=["match_id", "player_id"], how="left",
                    suffixes=("", "_v2"))
        clash = m[(m.start_v2 - m.start).abs() < 75].key            # within 3 s of a v2 case
        return e[~e.key.isin(set(clash))]

    rng = np.random.default_rng(SEED)
    kept, drop = fresh(new), fresh(dropped)
    parts = [kept.loc[rng.choice(kept.index, N_KEPT, replace=False)].assign(gruppo="tenuto"),
             drop.loc[rng.choice(drop.index, N_DROPPED, replace=False)].assign(gruppo="tolto")]
    out = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out["id"] = [f"w{i + 1:03d}" for i in range(len(out))]
    out["tipo"] = "sguardo"
    out["mid"] = ((out.start + out.end) // 2).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    out[["id", "tipo", "gruppo", "match_id", "player_id", "name", "role", "start", "end", "mid"]].to_csv(
        OUT / "key.csv", index=False)
    print(f"{len(out)} cases in {OUT} (available: {len(kept)} kept, {len(drop)} dropped)")


if __name__ == "__main__":
    main()
