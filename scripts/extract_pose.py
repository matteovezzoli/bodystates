"""Extract the Body Pose archives to compact parquet tables (run once).

Reads <data>/bodypose/<match>.jsonl.zip in streaming and writes
<data>/derived/<match>_players.parquet and <data>/derived/<match>_frames.parquet
with :func:`bodystates.prepare`. See bodystates/extract.py for what the tables contain.

Usage: python scripts/extract_pose.py [match_id ...]   (default: both pose matches)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bodystates  # noqa: E402

for mid in [int(a) for a in sys.argv[1:]] or list(bodystates.POSE_MATCHES):
    bodystates.prepare(mid)
