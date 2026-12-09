"""Download the data of the project from the official sources and prepare them (run once).

The command-line form of :func:`bodystates.download` (module :mod:`bodystates.fetch`):

* SkillCorner open data (github.com/SkillCorner/opendata, A-League 2024/25): for each match only
  ``<id>_match.json`` and ``<id>_dynamic_events.csv`` (~5 MB per match);
* SkillCorner Body Pose (huggingface.co/datasets/SkillCorner/opendata-bodypose):
  ``<id>.jsonl.zip`` (~630 MB per match);

then :func:`bodystates.prepare` turns each pose archive into two parquet tables (~1 min per match).
Files already present are not downloaded again. The data are SkillCorner's and keep their terms.

Where: the data folder of :mod:`bodystates.paths` (``data/`` in the repository, or ``BODYSTATES_DATA``),
or ``--data DIR``.
Usage: python scripts/get_data.py [--data DIR] [--match 1925299 ...] [--no-pose] [--no-prepare]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bodystates  # noqa: E402
from bodystates import paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="data folder (default: data/ in the repository or BODYSTATES_DATA)")
    ap.add_argument("--match", type=int, nargs="*", default=list(paths.POSE_MATCHES), help="match ids (default: both pose matches)")
    ap.add_argument("--no-pose", action="store_true", help="skip the Body Pose archives (~630 MB each)")
    ap.add_argument("--no-prepare", action="store_true", help="do not extract the pose archives to parquet")
    args = ap.parse_args()
    if args.data:
        bodystates.set_data_dir(args.data)
    bodystates.download(args.match, pose=not args.no_pose, prepare=not args.no_prepare)
    print("done")


if __name__ == "__main__":
    main()
