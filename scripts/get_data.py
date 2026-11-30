"""Download the data of the project from the official sources and prepare them (run once).

* SkillCorner open data (github.com/SkillCorner/opendata, A-League 2024/25): for each match only
  ``<id>_match.json`` and ``<id>_dynamic_events.csv`` (~5 MB per match). The tracking files are not
  needed: the Body Pose files already contain every player's position at 25 fps.
* SkillCorner Body Pose (huggingface.co/datasets/SkillCorner/opendata-bodypose):
  ``<id>.jsonl.zip`` (~630 MB per match).

Then :func:`bodystates.prepare` turns each pose archive into two parquet tables (~1 min per match).
Files already present are not downloaded again. The data are SkillCorner's and keep their terms.

Where: the data folder of :mod:`bodystates.paths` (``data/`` in the repository, or ``BODYSTATES_DATA``),
or ``--data DIR``.
Usage: python scripts/get_data.py [--data DIR] [--match 1925299 ...] [--no-pose] [--no-prepare]
"""

from __future__ import annotations

import argparse
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bodystates  # noqa: E402
from bodystates import paths  # noqa: E402

OPENDATA_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{m}/{f}"
OPENDATA_FILES = ("{m}_match.json", "{m}_dynamic_events.csv")
POSE_URL = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw/{m}.jsonl.zip"
HEADERS = {"User-Agent": "bodystates-get-data"}
CHUNK = 1 << 20


def _urllib(url: str, tmp: Path) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while True:
            block = r.read(CHUNK)
            if not block:
                break
            fh.write(block)
            done += len(block)
            if total > 50 * CHUNK and int(20 * done / total) != shown:      # progress for the big files
                shown = int(20 * done / total)
                print(f"    {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", flush=True)
    if total and tmp.stat().st_size != total:
        raise OSError(f"incomplete download of {url}: {tmp.stat().st_size} of {total} bytes")


def _curl(url: str, tmp: Path) -> None:
    if not shutil.which("curl"):
        raise OSError("Python cannot verify HTTPS certificates here and curl is not available: "
                      "install certificates for Python (on macOS: 'Install Certificates.command') and retry")
    subprocess.run(["curl", "-fL", "--retry", "3", "-A", HEADERS["User-Agent"], "-o", str(tmp), url], check=True)


def download(url: str, out: Path) -> None:
    """Download `url` to `out` (through a .part file, so an interrupted download is never mistaken for a file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    print(f"  {out.name} <- {url}", flush=True)
    try:
        _urllib(url, tmp)
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
        print("    (Python cannot verify the certificate: using curl)", flush=True)
        _curl(url, tmp)
    tmp.replace(out)


def is_zip(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            return bool(z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", help="data folder (default: data/ in the repository or BODYSTATES_DATA)")
    ap.add_argument("--match", type=int, nargs="*", default=list(paths.POSE_MATCHES), help="match ids (default: both pose matches)")
    ap.add_argument("--no-pose", action="store_true", help="skip the Body Pose archives (~630 MB each)")
    ap.add_argument("--no-prepare", action="store_true", help="do not extract the pose archives to parquet")
    args = ap.parse_args()
    if args.data:
        bodystates.set_data_dir(args.data)
    print(f"data folder: {paths.DATA}")
    for m in args.match:
        print(f"match {m}")
        for name in OPENDATA_FILES:
            out = paths.match_dir(m) / name.format(m=m)
            if out.exists():
                print(f"  {out.name}: already there")
            else:
                download(OPENDATA_URL.format(m=m, f=out.name), out)
        if args.no_pose:
            continue
        archive = paths.pose_archive(m)
        if is_zip(archive):
            print(f"  {archive.name}: already there")
        else:
            download(POSE_URL.format(m=m), archive)
            if not is_zip(archive):
                raise OSError(f"{archive} is not a valid zip archive: delete it and run again")
        if not args.no_prepare:
            bodystates.prepare(m)
    print("done")


if __name__ == "__main__":
    main()
