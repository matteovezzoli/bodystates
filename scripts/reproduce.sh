#!/usr/bin/env bash
# Reproduce the whole project from a clean copy of the repository, in six steps:
#   1 environment (.venv with the exact versions of requirements.txt)
#   2 data (SkillCorner open data and Body Pose, ~1.3 GB, downloaded once) and their extraction
#   3 tests
#   4 notebooks 02-09, executed in place, in order (08 reads the results written by 04-07)
#   5 the two README figures (figure 1 needs a Chromium-based browser; skipped with a message otherwise)
#   6 the 3D viewer (viewer/index.html)
#
# Usage:  bash scripts/reproduce.sh                      (python3 on the PATH, version 3.9 or newer)
#         PYTHON=python3.12 bash scripts/reproduce.sh    (a given Python)
# Needs internet. Files already there (environment, data) are reused.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || { echo "Python not found: set PYTHON=/path/to/python3"; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "Python 3.9 or newer is needed ($PY is older)"; exit 1; }

START=$SECONDS
step() { echo; echo "== [$(date +%H:%M:%S)] $* =="; }

step "1/6 environment: .venv with the exact versions of requirements.txt"
[ -d .venv ] || "$PY" -m venv .venv
if [ -x .venv/bin/python ]; then VPY=.venv/bin/python; else VPY=.venv/Scripts/python.exe; fi   # Windows (Git Bash)
"$VPY" -m pip install --quiet --upgrade pip          # old pips cannot install the package in editable mode
"$VPY" -m pip install --quiet -r requirements.txt
"$VPY" -c 'import sys, bodystates; print(f"Python {sys.version.split()[0]}, bodystates {bodystates.__version__}")'

step "2/6 data: SkillCorner open data and Body Pose, then extraction"
"$VPY" scripts/get_data.py

step "3/6 tests"
"$VPY" -m pytest -q

step "4/6 notebooks 02-09"
export JUPYTER_PREFER_ENV_PATH=1                     # the kernel of .venv, not a python3 kernel of the user
for b in build_02_tool build_03_when build_04_effect build_05_duel \
         build_06_second build_07_goal build_08_summary build_09_tracking; do
  t=$SECONDS
  "$VPY" scripts/notebooks/$b.py > /dev/null
  echo "  $b: $((SECONDS - t)) s"
done

step "5/6 README figures"
"$VPY" scripts/make_figure2.py
"$VPY" scripts/make_figure1.py || [ $? -eq 2 ]       # exit code 2: no browser, figure 1 skipped

step "6/6 3D viewer"
"$VPY" scripts/make_viewer.py

echo
echo "Done in $(((SECONDS - START) / 60)) min. Notebooks in notebooks/, estimates in results/, figures in figures/;"
echo "open viewer/index.html in a browser for the 3D viewer (it loads three.js from the internet)."
