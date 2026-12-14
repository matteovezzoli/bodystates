# Delaying doesn't save metres. It brings help.

Defenders are taught to delay. To test what it gets them, I built an open tool that reads every player's body from SkillCorner pose (A-League 2024/25, two matches).

![tests](https://github.com/matteovezzoli/bodystates/actions/workflows/tests.yml/badge.svg)

[3-minute video](https://youtu.be/S29N26VXq1Q) · [3D viewer](https://matteovezzoli.github.io/bodystates/viewer/) · [Reproduce](#reproduce)

## In short

An opponent receives in midfield and runs at you. You can turn and sprint back towards your goal, or back off in front of him, facing the ball, and delay. What does delaying actually get you?

To tracking data both choices look like the same run: from positions alone, a delaying defender is recognised only about 6 times in 10. Body pose shows the difference.

Across 541 duels, the attack gains the same ground within 3 seconds either way. But when the defender delays, a teammate steps in on the ball carrier in 44% of duels, against 30% when he runs back.

## Why it matters

Within the core tactical principles of the FUT-SAT framework (Costa et al., 2011), delay is the primary responsibility of the defender closest to the ball: slowing down the ball carrier's progression to limit space and buy time for teammates to organise defensive coverage. Testing this needs the body: positions alone do not reliably show who delays.

## The tool: body states for every player

`bodystates` turns the 29 joints of SkillCorner pose into three states, for every player, 25 times a second:

- **move**: runs forward, sideways, backwards or still, from the angle between his run and his chest (under 60° forward, 60–120° sideways, over 120° backwards);
- **chest**: towards the ball, side-on or turned away;
- **head**: on the ball or away, summed up as time on the ball, gaze switches and scans.

Checked by eye on the bodies in 3D: movement agreed in 42 of 45 cases (with a proposed reading in view); a blind check on the study's duels put 30 of 35 clear cases in the same group (kappa 0.72).

![Figure 1](figures/figure1.png)

*Figure 1. Almost the same run for the tracking, two ways of moving for the body. The pair was chosen by a rule, not by eye.*

## The question and how I measured it

The first defender is the closest defender goal-side of the carrier, within 15 m, retreating towards his goal for at least 0.4 s: 541 duels in the two matches. The first 0.4 s decide the group: **facing the play** (sideways or backwards: he delays, 148 duels) or **runs back** (running forward, chest where he runs, 393). Those who run back usually keep the ball in view: only 4% turn their back to it.

Over the next 3 seconds I measured the metres gained by the attack with the ball under control (the main outcome, fixed in the plan before looking at results), whether a teammate steps in on the carrier (a SkillCorner engagement starting after the duel starts), when the carrier lets the ball go, and passes that break a line.

The groups are compared in the same situation: distance to the carrier, his speed and distance from goal, teammates behind the ball (all 1 second before), his acceleration just before, and the match. Intervals resample possessions. Everything was repeated over 1,215 combinations of thresholds, against shuffled groups (placebo) and match by match. The outcomes beyond metres were added after the first result, as the plan states.

## What I found

![Figure 2](figures/figure2.png)

*Figure 2. Facing the play minus running back, in the same situation, from 0.5 to 3 seconds.*

- **Metres: no difference.** −0.03 m at 3 s (95% interval −1.29 to +1.31): differences beyond about 1.3 m are ruled out.
- **Help: about 10 points more.** A teammate steps in 13.9 points more often at 3 s (+5.2 to +23.0). Over the 1,215 threshold choices the typical value is about +10, positive in 1,214; no placebo run of 1,000 went as far from zero; same direction in both matches.
- **From further away.** The extra help comes mostly from teammates other than the nearest one (at the limit).
- **The carrier releases the ball sooner.** At 3 s he still has the ball in 19% of duels against 28% (at the limit).
- **A possible cost.** Passes that break a line rise by about 5 points, from about 5% to 10%: a signal, not a proven effect.

## What it means

For coaches, delaying does not stop the attack: the first defender buys time, and his teammates have to use it. It may leave some space between the lines. For analysts, tracking alone often misses this choice: it needs the body.

## Use it

The tool is a Python package that works on any SkillCorner match with pose; the [3D viewer](https://matteovezzoli.github.io/bodystates/viewer/) shows every player's body states and the duels of the study. An analyst can run it on their own matches: how their defenders retreat, or new questions like scanning or pressing.

```python
# pip install git+https://github.com/matteovezzoli/bodystates
import bodystates as bs

bs.download(1925299)           # once per match
s = bs.body_states(1925299)    # move, chest, head
gaze = bs.gaze_profile(s)      # gaze in three numbers
```

## Limits

Two matches. Associations, not causes: a defender may delay because he sees help coming (controlling for the nearest teammate did not change the result, but cannot rule it out). Pose only near the ball. One person labelled the validation. Help is defined by SkillCorner engagements, which start when a teammate sets off, not when he arrives.

## Reproduce

One script sets up the exact environment, downloads the data, runs tests and notebooks and rebuilds figures and viewer (about 15 minutes):

```bash
git clone https://github.com/matteovezzoli/bodystates.git
cd bodystates
bash scripts/reproduce.sh      # Python 3.9+, internet; Chromium/Chrome for figure 1
```

Notebooks are stored with their outputs: start from `notebooks/08_summary.ipynb`. Setup step by step and code structure: [docs/REPOSITORY.md](docs/REPOSITORY.md).

## Related work, data and licence

Data: SkillCorner Open Data and Body Pose (MIT). Related: FUT-SAT (Costa et al.), Schepers et al. 2025 (defenders' body angle), Bekkers 2026 (players' vision). Code: MIT ([LICENSE.md](LICENSE.md)).
