# Repository guide

How the repository is organised, how to set it up step by step and how to use the package. The project itself is described in the [README](../README.md); the plan of the tactical study, written before the results, in [PLAN_3B.md](PLAN_3B.md).

## Structure
```
bodystates/        Python package
  extract.py       streaming reader of the Body Pose files → parquet tables
  match.py         metadata, events, players on the pitch, attacking direction
  paths.py         where the raw and derived data live
  pose.py          shoulder, head and hip orientation from the 29 points, with reliability filters
  motion.py        running direction and speed from positions
  geometry.py      angles and circular mean
  states.py        BODY STATES per player and frame: move, facing, gaze, episodes, scans, gaze profile
  retreat.py       episodes of the first defender retreating in front of the carrier (facing / runs back) and their context
  outcomes.py      metres gained by the attack with the ball under control
  duel.py          the whole duel: beaten, line broken, recovery, teammates behind the ball, double-team, second defender
  danger.py        until the end of the attacking possession: shot, ball in the box, EPV, recovery
  stats.py         OLS, logistic regression, SMD, cluster-robust standard errors (numpy only)
  viz.py           figures: pitch, compasses, filmstrips, outcome chains, duels
  from_tracking.py positional features to recognise the defender's choice without pose (notebook 09)
  viewer.py        3D viewer: clips of any pose match with every player's body and body states
  viewer_template.html  the viewer page (three.js), one small file per clip
notebooks/         02_tool_validation, 03_delay_when, 04_delay_effect, 05_duel_picture,
                   06_second_defender, 07_protect_goal, 08_summary, 09_from_tracking
results/           small tables of the main estimates, written by notebooks 04–07 and read by 08
figures/           figure1.png and figure2.png of the README (scripts/make_figure1.py, make_figure2.py)
viewer/            the 3D viewer (index.html + manifest.js + clips/), built by scripts/make_viewer.py (not committed)
scripts/           reproduce.sh, get_data.py, figures, viewer, validation sets; notebooks/ builds and runs the notebooks
tests/             automated tests (no data needed; run on GitHub at every push: .github/workflows/tests.yml)
validation/        validation samples, keys and the author's labels (v1/, v2 at the top level, v3/, v4/)
docs/              project notes; docs/viewer/ is the published copy of the 3D viewer (GitHub Pages)
data/              SkillCorner data (downloaded by scripts/get_data.py, never committed)
```

## Reading order of the notebooks
1. `08_summary`: every finding on one page, with how solid it is (reads the estimates saved by 04–07).
2. `02_tool_validation`: the tool of body states and its validation against the author's labels, including the blind check of the study's groups (section 7e).
3. `04_delay_effect` (metres gained by the attack, the outcome planned first) and `05_duel_picture` (the whole duel: the double-team, with placebo, grid of thresholds and a check by match).
4. Supporting: `03_delay_when` (who delays and when), `06_second_defender` (who brings the help), `07_protect_goal` (until the end of the attack), `09_from_tracking` (how far tracking alone recognises the choice).

## Reproduce everything
One command, from a clean copy of the repository (needs internet and Python 3.9 or newer):
```bash
bash scripts/reproduce.sh                      # or: PYTHON=python3.12 bash scripts/reproduce.sh
```
It creates `.venv` with the exact versions, downloads and extracts the data, runs the tests, executes the notebooks in order,
draws the two README figures (figure 1 needs a Chromium-based browser for its 3D images) and builds the 3D viewer.

Versions: the results were computed with Python 3.9 and the versions pinned in `requirements.txt` (the same results with 3.12).
numpy, pandas, pyarrow and matplotlib at those versions have no ready-made files for Python 3.13 or newer, so there
`requirements.txt` installs newer ones (numpy 2.5, pandas 3.1, pyarrow 26, matplotlib 3.11): the whole reproduction gives the
same tables on Python 3.13, 3.14 and 3.15.

## Setup, step by step
```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip      # old pips cannot install the package in editable mode
.venv/bin/pip install -r requirements.txt          # exact versions of the results + the package (bodystates)
.venv/bin/python scripts/get_data.py               # SkillCorner data (~1.3 GB) into data/, then extraction (~1 min per match)
```
`get_data.py` downloads from the official sources only what the code reads: for matches 1925299 and 1996435, `<id>_match.json` and `<id>_dynamic_events.csv` from github.com/SkillCorner/opendata (no tracking: the pose files already hold every player's position at 25 fps) and `<id>.jsonl.zip` from huggingface.co/datasets/SkillCorner/opendata-bodypose.
To use only the package elsewhere: `pip install git+https://github.com/matteovezzoli/bodystates` (looser minimum versions, see `pyproject.toml`), then `bs.download(match_id)`. Code under the MIT licence (`LICENSE.md`); the SkillCorner data keep their own terms (MIT).

Notebooks are built and executed from their scripts, in order (08 reads the results written by 04–07), e.g.:
```bash
.venv/bin/python scripts/notebooks/build_02_tool.py
```
The two README figures (after the notebooks; figure 1 finds a Chromium-based browser by itself, or takes `--chrome PATH`):
```bash
.venv/bin/python scripts/make_figure1.py      # almost the same run for the tracking, two ways of moving (rule-based choice of the pair)
.venv/bin/python scripts/make_figure2.py      # metres the same, help more often
```

## The 3D viewer
Open `viewer/index.html` in a browser (it loads three.js from the internet). Build it after notebooks 04–08, because it also shows the study's results:
```bash
.venv/bin/python scripts/make_viewer.py                 # the pair of figure 1, four chapters, the 2×2 table of duels, the tool on every player
.venv/bin/python scripts/make_viewer.py --all-duels     # every duel of the study instead of the table
.venv/bin/python scripts/make_viewer.py --clip 1925299:30000:30200   # any window of pose frames
.venv/bin/python scripts/make_viewer.py --out docs/viewer             # the published copy (GitHub Pages, from main /docs)
```
Sections: *Start here* (the two duels of figure 1 side by side, switching between what the tracking sees and what the body shows), *Chapters* (one duel for each finding, chosen by a rule written in `make_viewer.py`), *Explore the 541 duels* (facing / runs back × a teammate steps in or not, with duels drawn at random in each cell), *The tool on every player* (the 5 s before a shot, one per match). The address can open a clip at an instant: `index.html#c=3&t=1.5`; photo mode for still images: `&shot&cam=dx,dy,dz`.

## Using the package
```python
import bodystates as bs

bs.download(1925299)                 # once per match: open data + pose (~630 MB), then the parquet tables (~1 min)
s = bs.body_states(1925299)          # player × frame: move, facing, gaze, angles, speed, position (cached)
runs = bs.episodes(s, "move", 10)    # continuous stretches in the same way of moving, at least 0.4 s
gaze = bs.gaze_profile(s)            # time on the ball, gaze switches per second, Jordet scans per second
```
The data are read from (and downloaded to) the folder in the environment variable `BODYSTATES_DATA` if set, otherwise `data/` in the repository, otherwise `data/` in the current folder; `bs.set_data_dir(path)` changes it from code. `bs.prepare(match_id)` alone turns a pose archive already on disk into the tables.

The study of the retreating first defender uses the other modules:
```python
from bodystates import retreat, outcomes

e = retreat.episodes(1925299)                       # first defender retreating: group facing / runs back / unknown
o = outcomes.controlled_gain(1925299, e, 3.0)        # metres gained by the attack with the ball under control in 3 s
```
Conventions: angles in degrees, 0 = towards +x, counter-clockwise positive; `pose_frame = 2.5 × tracking_frame`;
SkillCorner events have normalised coordinates (attack towards +x), pose and tracking do not (`match.attack_sign`).

## Third-party software

All the code in this repository was written for the Analytics Cup. It relies on these open-source libraries,
installed from `requirements.txt` (exact versions there):

| Library | Used for | Licence |
|---|---|---|
| numpy | arrays, statistics | BSD-3-Clause |
| pandas | tables | BSD-3-Clause |
| pyarrow | parquet files | Apache-2.0 |
| matplotlib | figures | Matplotlib licence (PSF-based) |
| nbformat, nbclient, ipykernel | building and running the notebooks | BSD-3-Clause |
| jinja2 | formatted tables in the notebooks | BSD-3-Clause |
| pytest | tests | MIT |
| three.js 0.160 | the 3D viewer, loaded from jsDelivr | MIT |

Figure 1 takes its 3D images with a Chromium-based browser in headless mode (Chromium is open source; Chrome, Edge
or Brave also work). Data: SkillCorner Open Data and Body Pose (MIT), not included in the repository.
