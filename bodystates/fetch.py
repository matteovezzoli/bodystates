"""Download the data of a match from the official sources (once per match).

* SkillCorner open data (github.com/SkillCorner/opendata, A-League 2024/25): for each match only
  ``<id>_match.json`` and ``<id>_dynamic_events.csv`` (~5 MB per match). The tracking files are not
  needed: the Body Pose files already contain every player's position at 25 fps.
* SkillCorner Body Pose (huggingface.co/datasets/SkillCorner/opendata-bodypose):
  ``<id>.jsonl.zip`` (~630 MB per match).

Then :func:`bodystates.prepare` turns each pose archive into two parquet tables (~1 min per match).
Files already there are not downloaded again. The data are SkillCorner's and keep their terms (MIT).
Everything goes to the data folder of :mod:`bodystates.paths`. Only the Python standard library is
used; if Python cannot verify HTTPS certificates, ``curl`` is used instead.
"""

from __future__ import annotations

import shutil
import ssl
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, Union

from . import paths
from .extract import prepare as _prepare

OPENDATA_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{m}/{f}"
OPENDATA_FILES = ("{m}_match.json", "{m}_dynamic_events.csv")
POSE_URL = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw/{m}.jsonl.zip"
HEADERS = {"User-Agent": "bodystates-download"}
CHUNK = 1 << 20


def _urllib(url: str, tmp: Path, verbose: bool) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
        total, done, shown = int(r.headers.get("Content-Length") or 0), 0, -1
        while True:
            block = r.read(CHUNK)
            if not block:
                break
            fh.write(block)
            done += len(block)
            if verbose and total > 50 * CHUNK and int(20 * done / total) != shown:      # progress for the big files
                shown = int(20 * done / total)
                print(f"    {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", flush=True)
    if total and tmp.stat().st_size != total:
        raise OSError(f"incomplete download of {url}: {tmp.stat().st_size} of {total} bytes")


def _curl(url: str, tmp: Path) -> None:
    if not shutil.which("curl"):
        raise OSError("Python cannot verify HTTPS certificates here and curl is not available: "
                      "install certificates for Python (on macOS: 'Install Certificates.command') and retry")
    subprocess.run(["curl", "-fL", "--retry", "3", "-A", HEADERS["User-Agent"], "-o", str(tmp), url], check=True)


def fetch_file(url: str, out: Path, verbose: bool = True) -> None:
    """Download `url` to `out` (through a .part file, so an interrupted download is never mistaken for a file)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    if verbose:
        print(f"  {out.name} <- {url}", flush=True)
    try:
        _urllib(url, tmp, verbose)
    except urllib.error.URLError as e:
        if not isinstance(getattr(e, "reason", None), ssl.SSLError):
            raise
        if verbose:
            print("    (Python cannot verify the certificate: using curl)", flush=True)
        _curl(url, tmp)
    tmp.replace(out)


def is_zip(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            return bool(z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def download(match_ids: Union[int, Iterable[int]] = paths.POSE_MATCHES, pose: bool = True, prepare: bool = True,
             verbose: bool = True) -> Path:
    """Download one or more matches into the data folder and prepare them, so that
    :func:`bodystates.body_states` can read them. Returns the data folder.

    `match_ids`: a SkillCorner match id or several (default: the two matches with Body Pose in the open data).
    `pose`: also the Body Pose archive (~630 MB per match); `prepare`: then turn it into parquet tables.
    The data folder is ``BODYSTATES_DATA``, ``data/`` of the repository or ``data/`` of the current folder,
    or the one set with :func:`bodystates.set_data_dir`.
    """
    single = isinstance(match_ids, (str, bytes)) or not hasattr(match_ids, "__iter__")
    ids = [int(match_ids)] if single else [int(m) for m in match_ids]
    if verbose:
        print(f"data folder: {paths.DATA}")
    for m in ids:
        if verbose:
            print(f"match {m}")
        for name in OPENDATA_FILES:
            out = paths.match_dir(m) / name.format(m=m)
            if out.exists():
                if verbose:
                    print(f"  {out.name}: already there")
                continue
            try:
                fetch_file(OPENDATA_URL.format(m=m, f=out.name), out, verbose)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(f"match {m} is not in the SkillCorner open data") from None
                raise
        if not pose:
            continue
        archive = paths.pose_archive(m)
        if is_zip(archive):
            if verbose:
                print(f"  {archive.name}: already there")
        else:
            try:
                fetch_file(POSE_URL.format(m=m), archive, verbose)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(f"no Body Pose archive for match {m} (the open data have pose for "
                                            f"{', '.join(map(str, paths.POSE_MATCHES))})") from None
                raise
            if not is_zip(archive):
                raise OSError(f"{archive} is not a valid zip archive: delete it and run again")
        if prepare:
            _prepare(m, verbose=verbose)
    return paths.DATA
