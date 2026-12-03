# Plan for question 3b: does delaying slow down the attack?

> **Naming (2 December 2026).** The group called **`turned`** in this plan is called **`runs back`** in the code, the notebooks, the figures and the 3D viewer. The definition is unchanged: in the first 0.4 s of the retreat the defender runs with his chest in the direction of his run (`move == forward`). It was renamed because "turned" suggests a defender with his back to the ball, which is rare: in the first 0.4 s the chest is mostly towards the ball in 66% of these duels, side-on in 30% and turned away from the ball in only 4%. This plan is kept as it was written, as the record of what was decided before the results.

**Status**
- 20 November 2026: approved, with the additions against bias (carrier acceleration among the controls; controls 2–4) and with the correction of the main outcome (ball under control).
- 20 November 2026: added the **grid of choices** with a *specification curve* and the rule for choosing the main specification without looking at the outcomes; approved.
- 23 November 2026: body thresholds confirmed by validation v2 (60°/120°) and horizon fixed from the duration of the duels (**H = 3 s**). **Main specification complete.**
- 23 November 2026: review of all thresholds with analyses that do not use outcomes (notebook 04 § 4–5): all confirmed except the long pass of control 3, for which 30 m (SkillCorner "long" category) is proposed instead of 25 m.
- 24 November 2026: **all thresholds and the change to 30 m confirmed.** Specification and controls final; no outcome computed yet.
- **No outcome had been computed or looked at** (as of 23 November, after step 3).

This document fixes, *before* looking at the data, what we measure, how we compare it and how we interpret it. Every deviation will be declared in the README.

## The question
When the first defender drops back in front of the ball carrier, is **staying facing the play** (delaying) instead of **turning and running** associated with a **slower** attack in the following seconds, **in the same situation**?

## On whom (from step 3a, `bodystates/retreat.py`)
- **Unit**: an episode of the first defender retreating (same carrier, minimum duration: see grid).
- **Groups**: `facing` (sideways or backward in the initial window) against `turned` (forward run). The `unknown` episodes (no pose at the start) are excluded and counted.
- **Time zero**: the start of the episode. All controls are measured there or before.

## The outcomes, within horizon H from time zero
H is fixed with the rule of the section "Main specification"; all values of H in the grid are shown anyway.

### Main outcome
**Metres gained towards the defended goal with the ball under the attack's control.**
- We take the position of the player in possession (`player_possession` events of the attacking team) **in the last frame within H in which an attacker controls the ball**, minus the position of the carrier at time zero (positive = the attack moves forward).
- Pass completed to a teammate within H: it counts up to where the teammate controls the ball.
- Pass still in flight when H expires: it counts up to the point where it was played; the flight does not count until someone receives.
- **Ball lost** (interception, tackle, ball out): we stop at the **last controlled point**. An intercepted long ball does not count as progress; the loss is measured by secondary outcome 3.
- *History*: on 19 November we had said "carrier progression"; on 20 November "ball progression", then corrected to "ball under control", because an intercepted long ball would have counted as progress. All before computing any outcome.
- **Lower = the defender slowed the attack down more.**

### Secondary outcomes
1. **Defender beaten**: within H the controlled ball ends up behind the first defender (at least 1 m closer to goal than him).
2. **Line broken**: within H there is a pass that breaks the last defensive line (SkillCorner events).
3. **Attack stopped**: within H the defence wins the ball back.

## What makes two situations comparable (controls)
**When they are measured (decided on 24 November, before the outcomes, after the timing check of notebook 04 § 8):** **1 second before time zero** (`retreat.context_at`), for the defender and the carrier of the episode. At time zero the defender–carrier distance is already partly a consequence of the way of defending (the difference between groups grows from SMD +0.06 at −2 s to +0.20 at 0 s), while at −1 s the defenders' postures are still the same in the two groups. The carrier's speed instead already differs at −2 s (SMD −0.36): it is a confounder and must be controlled for. The acceleration stays on the last 0.4 s before time zero. *(Until 23 November: everything measured at time zero.)*

The variables:
- distance between defender and carrier;
- carrier speed towards goal;
- carrier distance from goal;
- teammates behind the first defender;
- carrier acceleration towards goal in the 0.4 s before time zero (reduces "reverse causation": the defender who turns because he sees the attacker about to accelerate);
- match.

We do **not** use the defender's speed: it depends on the way itself (moving backward is slow).

## How we compare
- **Estimate**: linear regression of the outcome on group + controls. The number to report is the **difference in metres facing − turned** with the controls held fixed.
- **Control 1, within cells**: the cells of notebook 03 (distance × carrier speed × zone); mean difference within every cell with both groups, then weighted mean.
- **Control 2, carrier progression** (while he has the ball) instead of the controlled ball.
- **Control 3, without long passes**: without the episodes with a SkillCorner "long" pass (over 30 m) within H. *(Until 23 November: 25 m; changed before the outcomes, see table.)*
- **Control 4, players seen**: only episodes with the initial carrier and the player in possession at the end detected by the camera.
- **Uncertainty**: for the main specification, 95% interval with a **bootstrap by possession** (2,000 resamples of whole possessions). For the specification curve, robust standard errors clustered by possession (a bootstrap on every combination would cost too much). With 2 matches we cannot resample by match: we declare it.
- **Checks on the timing of the controls** *(added on 24 November, before the outcomes)*: (a) the same estimate with the context measured **at time zero** (the original plan); (b) the same estimate **without the carrier speed** (if it were partly a consequence, controlling for it would remove a piece of the effect). If the estimates say the same thing, the choice does not matter.
- **Placebo**: the facing/turned labels are shuffled **within each cell**; the estimate must be zero on average.
- **Common support** *(added on 24 November, before looking at the outcomes)*: we **always** report also the estimate with the same model without the episodes with propensity score e(X) outside [0.1, 0.9] (logistic regression of facing/turned on the same covariates and on the match; Crump et al., 2009). If it differs from the main one in sign or by more than 1 m, we say that the main estimate depends on extrapolation. Diagnostics (notebook 04 § 7, no outcomes): largest imbalance on carrier speed (SMD −0.31), e(X) between 0.08 and 0.71, only 6 turned outside the interval.
- **Carrier acceleration** (control): change of his speed towards goal between 0.4 s before and time zero, divided by 0.4 s (m/s²).

## The choices, one by one
| Choice | Values in the grid | Main | Where the main value comes from |
|---|---|---|---|
| Body thresholds (sideways / backward) | 45°/135°, 60°/120°, 75°/105° | from the validation | the combination that **agrees most with the labels by eye** (blind validation); if tied, 60°/120° |
| Window to decide the group (= minimum episode duration) | 0.2 / 0.4 / 0.6 s | 0.4 s | equal to the run and chest windows of the tool |
| Minimum speed for "retreating" | 1.0 / 1.5 / 2.0 m/s | 1.5 | central value, chosen beforehand: below ~1.5 m/s one walks (a football choice: the running direction is measured well even more slowly) |
| Angle of the run towards one's own goal | 45° / 60° / 75° | 60° | central value, chosen beforehand |
| Maximum distance of the first defender from the carrier | 10 / 15 / 20 m | 15 m | central value, chosen beforehand |
| Horizon H | 1 / 1.5 / 2 / 2.5 / 3 s | from the duration of the duels | 75th percentile of the time between the start of the episode and the moment the carrier gets rid of the ball (pass, shot or loss), on **all** episodes together, rounded to the half second and limited to 1–3 s |
| Long pass (control 3 only) | — | 30 m | SkillCorner "long" category (over 30 m); decided on 24 November after the review of the thresholds, before the outcomes (before: 25 m, a convention that fell in the middle of the "medium" passes) |
| "Small in practice" difference | — | 1 m | about a third of a second of the carrier's run (median speed at the start of the episode 3.4 m/s), more or less one stride; confirmed on 24 November |

The grid has 3 × 3 × 3 × 3 × 3 × 5 = **1,215 combinations**.

## Main specification: how we choose it without looking at the outcomes
The "main" choices of the table are fixed **only** with criteria that use neither the outcomes nor the comparison between groups:
1. **Body thresholds**: from the blind validation (agreement with the labels by eye).
2. **Horizon**: from the duration of the duels, measured on all episodes together.
3. **The rest**: the central values fixed above.

Only after fixing the main specification are the outcomes computed.

## Specification curve: the result over all combinations
- For each of the 1,215 combinations we compute the facing − turned difference (main outcome) with its interval.
- The figure shows **all** of them, sorted from the smallest to the largest, with the choices used by each one underneath: one sees immediately whether the result depends on some particular choice.
- **How much to expect by chance**: the whole curve is repeated with the labels shuffled within cells (200 times) and we count how many combinations turn out "significant" by pure chance. The real data are compared with this.
- Combinations with fewer than **30 episodes** in one of the two groups are shown but flagged, and do not count in the reading rule.

## How we will read it (decided now)
- We **always** report the estimate of the main specification with its interval, whatever it is.
- There is **evidence of a difference** if:
  1. the 95% interval of the main specification **does not include zero**;
  2. controls 1–4 go in the same direction;
  3. in the specification curve at least **80%** of the combinations have the **same sign**, and the share of significant combinations is **clearly above** what one gets by chance (above the 95th percentile of the curves with shuffled labels).
- If (1) holds but not (3), we say that the result **depends on the choices** and we show it.
- A difference below 1 m is considered small in practice (see table).
- It is an **association**, not a cause.

## Order of work
1. ~~Fix the grid and the reading rule~~ (this document).
2. ~~Validation → body thresholds~~ (notebook 02 § 7–7c). Version 1 (20 November): first reading without the key, images later judged ambiguous by the author. Version 2 (23 November): the author's labels on the body in 3D, with a proposed reading beside them (declared); agreement with the labels 60°/120° 42/45, 45°/135° 40/45, 75°/105° 37/45 → **main threshold 60°/120°**.
3. ~~Duration of the duels → horizon~~ (23 November, notebook 04 § 2–3): on all 579 episodes together, time from the start of the episode to the end of the carrier's possession: median 1.88 s, 75th percentile 3.08 s (the same without the episodes with no pose and match by match) → **H = 3 s**.
4. Only then: computation of the outcomes, main specification, controls 1–4, placebo, specification curve. Split into steps read one at a time:
   - ~~4a. Check of the measure~~ (24 November, notebook 04 § 6): tests on hand-built scenes and 10 random episodes plus the extreme cases, **without showing the groups**. Rule made explicit: a pass marked as unsuccessful stops the chain even if a teammate later recovers the ball. It matters little: with the alternative rule 3 episodes out of 579 change (in the other cases the ball goes back to the attack only after a stoppage); the alternative is added to the controls of 4c.
   - ~~4b. Main estimate~~ (24 November, notebook 04 § 9–10): **τ = −0.03 m [−1.29, +1.31]**; common support +0.12 [−1.09, 1.40]; context at 0 s −0.26 [−1.51, 0.99]; without carrier speed −1.14 [−2.39, 0.13]; raw −0.54. Criterion 1 not met.
   - ~~4c. Controls 1–4 and placebo~~ (notebook 04 § 11): cells +0.26 [−1.61, 1.69]; cells at 0 s −0.92 [−2.22, 1.13]; carrier only −0.12 [−0.85, 0.67]; without long passes −0.08; players seen only −0.09; alternative rule unchanged; placebo centred (−0.10), true estimate in the middle. Criterion 2 not met.
   - ~~4d. Specification curve~~ (notebook 04 § 12): 1,215 combinations, all ≥ 30 per group; median +0.11 m (90% between −0.32 and +0.87); 69% positive; significant 3.7% (43 positive, 2 negative) against 5.6% on average and 7.1% at the 95th percentile of the placebo (200 curves). Criterion 3 not met.
   - **Conclusion (main outcome):** no demonstrable difference in the metres conceded in 3 s between delaying and turning, in the same situation; differences beyond ~1.3 m excluded; robust to controls, placebo and thresholds. Secondary outcomes not yet computed.

## Analyses added after the results (declared)
*25 November, prompted by the question "is the carrier's speed influenced by how the defender is set?". They were not in the plan: they are exploratory and must be presented as such.*
- **Movement of the defender before time zero** (notebook 04 § 8b, no outcomes): the posture is the same in the two groups up to 0 s, but the movement is not. In the duels that will end up "turned" the defender runs harder towards his own goal and steps towards the carrier; in the "facing" ones he holds his position. The differences grow together with the carrier's slowness between −4 and −2 s (carrier speed SMD from −0.14 to −0.36). The phase of play does not explain the difference. The reading "the slow carrier comes first" of § 8 was too clear-cut: it is also plausible that the defender who holds makes the carrier slow down.
- **Sensitivity to the timing of the context** (notebook 04 § 10c): same estimate with the context at −4, −3, −2, −1, 0 s, with and without the carrier speed. Without: between −0.91 and −1.24 m. With: −0.88 (−4 s), −0.83 (−3 s), −0.46 (−2 s), −0.03 (−1 s, main), −0.26 (0 s). No interval excludes zero (upper ends from +0.03 to +1.31).
- **Reading:** a bracket between "no difference" (−0.03 m) and a **possible effect of about −1 m** (delaying defenders concede about one metre less), not demonstrated. To be placed in the overall picture (attack side: beaten, line broken, recovery; teammates side: getting back behind the ball, double-team), to be written here before computing it.

## What we already know about the sample (notebook 03, specification 60°/120°, 0.4 s, 1.5 m/s, 60°, 15 m)
- 579 episodes: 148 facing, 393 turned, 38 without pose.
- In the cells with both groups: about 115 facing and 228 turned.
- With a few hundred episodes we can see differences of the order of one metre, not smaller.

## What we do not do
- No ranking of players or teams (2 matches).
- No outcome looked at before fixing the main specification.

---

# Part two: the overall picture *(proposal of 25 November, to be approved before computing)*

**Status (26 November).** The definitions below are approved, with one structural change: the five outcomes and the metres are **one analysis**, the duel followed every half second from 0 to 3 s (teammates behind the ball also at −1 s), not separate studies. The measures were checked **without groups** in notebook 05 (`bodystates/duel.py`, `tests/test_duel.py`). Four points raised by that check (notebook 05 § 6: the double-team, the rare events, the precision on teammates, the joint reading) are to be fixed here **before** the comparison. No comparison between groups has been computed.

## Decisions of 26 November (approved before the comparison; they replace the corresponding points below)
1. **Double-team** = a teammate of the first defender starts an `on_ball_engagement` **on the first carrier** (two defenders on the same player; 33% of duels by 3 s). The wider version (any engagement by a teammate on whoever has the ball, 50%) is kept only as a check. "A teammate already engaging the carrier at the start" (30% of duels) enters the double-team model as a **control**, as the count at −1 s does for teammates behind the ball.
2. **Rare events** (beaten 13%, line broken 7%, ball recovered 7%) are kept; the expected half-width of the interval is about ±5–6 percentage points (notebook 05 § 6): only large differences can be seen.
3. **Teammates behind the ball**: the expected precision (±0.5 teammates, ±0.44 with the count at −1 s) is larger than the practical threshold of 0.25 teammates. Declared limit: we can see a difference of about half a teammate.
4. **One analysis, one reading.**
   - Six measures (metres gained, beaten, line broken, ball recovered, teammates behind the ball, double-team) at six instants (0.5, 1, …, 3 s): **36 estimates** of the facing − turned difference, each with the model of the main estimate (context at −1 s, carrier acceleration over the last 0.4 s, match) plus the measure's own starting value where it has one (teammates behind the ball at −1 s; teammate already engaging the carrier at the start). Yes/no measures in percentage points (linear probability model).
   - **One bootstrap by possession** (2,000 replications) for all 36 estimates together, in the two versions (with and without the carrier speed).
   - **Joint 95% band** over the 36 estimates of each version (sup-t band: the bootstrap critical value of the largest standardised deviation, Montiel Olea & Plagborg-Møller, 2019) instead of Holm. Pointwise intervals are also shown, but the reading uses the joint band.
   - **Reading rule**, at H = 3 s, version with the carrier speed, joint band. The picture is **favourable to delaying** only if teammates behind the ball, or at least two of beaten, line broken, teammates behind the ball and double-team, exclude zero in the expected direction (beaten and line broken lower, teammates behind and double-team higher), **and** no measure excludes zero in the opposite direction (for the metres the expected direction is lower; ball recovered has no expected direction). Otherwise we describe the profile (how many estimates go in the expected direction) without speaking of an effect. The other instants describe *when* differences appear; the version without the carrier speed gives the bracket of notebook 04.
   - **Controls**: common support [0.1, 0.9]; teammates behind the ball counting only those detected by the camera; profile of teammates behind the ball up to 5 s (descriptive); double-team with any engagement (the first version).

## Results of 26 November (notebook 05 § 7–9)
- **Reading rule: not met.** At 3 s no measure excludes zero with the joint band (critical value 3.17 over 34 estimates with variation; 3.12 without the carrier speed). Profile at 3 s: 3 of 5 measures in the expected direction.
- At 3 s (with the carrier speed; pointwise 95%): metres −0.03 m (−1.29 … +1.31); beaten +0.8 pp (−5.5 … +7.0); line broken **+7.2 pp** (+1.9 … +12.7; joint −1.6 … +16.0), opposite direction; ball recovered −2.0 pp; teammates behind the ball +0.25 (−0.12 … +0.65); double-team on the carrier **+13.9 pp** (+5.2 … +23.0; joint −0.6 … +28.4).
- **Joint band excludes zero** (valid for all estimates at once): double-team on the carrier at 1.5, 2 and 2.5 s (about +14.5 pp, from 19–28% of turned duels); teammates behind the ball at 0.5 and 1 s (+0.38, +0.45).
- **Added after the results (declared):** the teammates' difference is already there at time zero (+0.35, pointwise +0.19 … +0.51), so it is not counted as an effect of the delay; it fades to about +0.1 at 4–5 s and to +0.07 with detected teammates only.
- Controls: common support unchanged; double-team with any engagement +15.2 pp (+6.0 … +24.3); without the carrier speed the double-team is +14.9 pp.
- **Reading:** no effect on the duel as a whole; one difference robust to the joint correction (more double-teams on the carrier when the defender delays, built up during the duel); a possible cost not robust to it (more line-breaking passes). Association in two matches.

## Added after the results (26 November, declared): does the carrier keep the ball longer?
*Suggested by the results above (it would link the double-team and the line-breaking passes); written here before computing it, exploratory, reported whatever it gives.*
- **Measure**: the time from the start of the episode to the end of the first carrier's possession (SkillCorner `player_possession`), the same measure used to fix H (notebook 04 § 2–3: median 1.88 s, 75th percentile 3.08 s on the 579 episodes).
- **Two forms**: (1) share of duels in which the first carrier **still has the ball** at t = 0.5, 1, …, 3 s; (2) **time on the ball within the first 3 s** (mean of the time capped at 3 s), as a single number.
- **Expected direction** if delaying holds the carrier up: higher.
- **Model and uncertainty**: as for the six measures (context at −1 s, carrier acceleration, match; with and without the carrier speed), bootstrap by possession (2,000); pointwise intervals and a joint band over the six instants of the curve.
- **Result (notebook 05 § 10): not confirmed, the other way.** Check without groups: median 1.88 s, 75th percentile 3.08 s, as in notebook 04. Same behaviour until 1.5 s (59% still on the ball in both groups); from 2 s on, when the defender delays, the carrier has released the ball more often: at 3 s 19% against 28% still on the ball, −10.7 pp in the same context (joint band −20.8 … −0.6; −9.8 without the carrier speed). Time on the ball within 3 s: −0.10 s (−0.26 … +0.07). Order in time: the double-team difference appears at 1–1.5 s, the earlier release at 2–3 s.

## Added after the results (26 November, declared): how does the carrier's possession end?
*Suggested by the earlier release; written here before computing it, exploratory, reported whatever it gives. It asks whether the double-team is a gain for the defence (the ball is lost) or opens a hole (a pass through the lines).*
- **Measure**: the way the first carrier's possession (SkillCorner `player_possession`) ends **within 3 s**, in six mutually exclusive categories: (1) still on the ball at 3 s; (2) completed pass that breaks at least one line (same flags as "line broken"); (3) other completed pass; (4) unsuccessful pass (including offside); (5) possession lost; (6) other (shot, clearance, foul suffered, not given). Shares sum to 100%, so the six differences sum to zero: they show *where* the −10.7 points of "still on the ball" go.
- **Comparison**: same model as the six measures (context at −1 s, carrier acceleration, match; with and without the carrier speed), each category as yes/no in percentage points; bootstrap by possession (2,000); pointwise intervals and a joint band over the six categories. No expected direction is fixed: it is a decomposition.
- **Descriptive, without groups**: on all episodes together, how the carrier's possession ends when a teammate double-teamed him before he released the ball, against when not. Association only (no model, no causal reading).
- Expected precision: categories (2), (4), (5), (6) are rare, so only large differences can be seen.
- **Result (notebook 05 § 11).** Check without groups: still on the ball 26.1%, other completed pass 41.8%, unsuccessful pass 10.5%, possession lost 9.3%, line-breaking pass 6.7%, other 5.5%. Facing − turned at 3 s (with the carrier speed): still on the ball −10.7 pp; **line-breaking pass by the carrier +6.6 pp** (5.3% → 10.8%; pointwise +1.2 … +12.1, joint −0.6 … +13.7; +6.1 without the carrier speed); other completed pass +3.8; unsuccessful pass +1.2; possession lost −2.8; other +1.9 (all with zero inside). Descriptive: double-teamed carriers break lines less often (3.8% against 8.1%), but this is mechanical (an early pass leaves no time for a double-team), so the double-team and the line-breaking pass cannot be linked with these data.
- **Reading:** when the defender delays, the defence does not win the ball more often; the carrier releases it sooner and more often through the lines (not robust to the joint correction). A trade-off between help (double-team, robust) and space (line-breaking pass, signal).

## Added after the results (26 November, declared): placebo and grid on the double-team
*A check of a result already seen (double-team on the carrier, notebook 05 § 7), with the same tests used for the metres in notebook 04 (§ 11–12) and the same reading rules, fixed here before computing.*
- **Outcome**: double-team on the first carrier by H, in percentage points; model of notebook 05 § 7 (context at −1 s, carrier acceleration, match, teammate already engaging the carrier at the start).
- **Placebo of the main estimate** (H = 3 s, main specification): the facing/turned labels are shuffled 1,000 times **within the cells** of notebook 03 (distance × carrier speed × zone, context at −1 s) and the estimate is redone. Reported: mean and 95% range of the placebo estimates and the share at least as far from zero as the true one (+13.9 pp).
- **Grid (specification curve)**: the 1,215 combinations of notebook 04 § 12 (body thresholds 45/135, 60/120, 75/105; window 0.2/0.4/0.6 s; minimum speed 1.0/1.5/2.0 m/s; angle 45/60/75°; distance 10/15/20 m; H 1/1.5/2/2.5/3 s), each estimated with a standard error clustered by possession (CR1); placebo of the curve with 200 shuffles within cells.
- **Reading rule (as notebook 04, criterion 3):** the double-team difference is **robust to the choices** if at least 80% of the combinations have the same sign **and** the share of significant combinations is above the 95th percentile of the placebo curves. Combinations with fewer than 30 episodes in a group are flagged.
- **Result (notebook 05 § 12): robust.** Placebo: mean +1.35 pp, 95% between −7.4 and +9.7, none of 1,000 as far from zero as +13.9. Grid: 1,215 combinations (1,525 distinct episodes, none with fewer than 30 per group), **100% positive**, median +9.5 pp (90% between +3.9 and +20.0), 722 significant (59.4%) against 5.6% on average and 7.9% at the 95th percentile of 200 placebo curves. The main specification is in the upper part of the curve: the number to quote is **about +10 points**. Weaker with the loosest definitions of "facing" (45°/135°: +6.5; window 0.2 s: +7.3), larger with the stricter ones (60°/120°: +11.4; 75°/105°: +12.0).

## Added after the results (26 November, declared): is the help already on its way?
*A threat to the double-team result, noticed after it: a teammate is already engaging the carrier at the start in 43.9% of the facing duels against 26.5% of the turned ones. Defenders may delay **because** they see help coming. The model removes teammates already engaging, not those still arriving. Written here before computing.*
- **Two new controls**, for the teammate of the first defender (outfield, the first defender excluded) **nearest to the carrier at −1 s**: (1) his **distance** from the carrier (m); (2) his **closing speed**, how fast that distance shrinks over the 0.4 s before (m/s, positive = approaching).
- **Sensitivity**: the same two controls measured at **time zero** (distance at 0 s, closing over the last 0.4 s), the latest moment before the group is decided; they may already contain part of the teammates' reaction, so they are a check, not the main version.
- **What is reported**: balance of the new controls between the groups (SMD); the double-team curve (0.5–3 s) with the model of § 7 plus the two controls, same bootstrap (2,000), pointwise intervals and joint band over the six instants; with and without the carrier speed.
- **Reading rule**: the double-team difference **survives** if, with the controls at −1 s, the estimate at 3 s stays positive with its pointwise 95% interval excluding zero **and** the joint band still excludes zero at least at one instant between 1.5 and 3 s. We report how much it shrinks in any case. If it only survives at −1 s and not at 0 s, we say so.
- **Result (notebook 05 § 13): survives.** The concern was justified: in the facing duels the nearest teammate is closer (7.0 against 8.7 m at −1 s, SMD −0.35; 5.9 against 7.9 m at 0 s, SMD −0.45), with a similar closing speed (SMD 0.08, 0.12). But the double-team difference at 3 s goes from +13.9 to **+13.5 pp** (+4.8 … +22.7) with the controls at −1 s and to **+11.9** (+3.7 … +20.4) with those at 0 s; without the carrier speed +14.6 and +12.1. The joint band over the six instants of the curve excludes zero from 1.5 to 3 s in all models.

## Added after the results (26 November, declared): placebo and grid on the line-breaking pass
*The other half of the trade-off: "line broken" (notebook 05 § 7: +7.2 pp at 3 s, pointwise +1.9 … +12.7, not robust to the joint band over the 36 estimates), most of which is the carrier's own pass (§ 11: +6.6). Same tests and reading rules as for the double-team, fixed before computing.*
- **Outcome**: line broken by H (a completed pass of the chain breaks at least one SkillCorner line), in percentage points; model of § 7 (context at −1 s, carrier acceleration, match).
- **Placebo of the main estimate** (H = 3 s): 1,000 shuffles within cells; share of placebo estimates at least as far from zero as +7.2.
- **Grid**: the same 1,215 combinations, CR1 by possession, 200 placebo curves.
- **Reading rule**: robust to the choices if at least 80% of the combinations have the same sign **and** the share of significant combinations is above the 95th percentile of the placebo curves. Note before computing: the event is rare (7% of duels by 3 s, about 2% by 1 s), so the combinations with short horizons rest on very few events.
- **Result (notebook 05 § 14): robust in sign, but small.** Placebo: mean +0.47 pp, 95% between −4.1 and +5.2, 2 of 1,000 as far from zero as +7.2. Grid: 93% positive, 193 significant (15.9%; 190 positive, 3 negative) against 5.5% on average and 7.2% at the 95th percentile of the placebo curves. But the main specification is near the top (only 6% of the combinations give at least as much). "Line broken" is cumulative, so short horizons give small differences mechanically: the median over all combinations (+3.1 pp) mixes horizons; the fair comparison with the main specification is the median of the 243 combinations with H = 3 s, **+4.8 pp**: within 3 s the typical value is **about +5 points** (from about 5% to about 10% of duels); +1.1 with H = 1 s; most estimates over all horizons inside the 5-point practical band. Larger with stricter definitions of "facing" (45/135: +2.3; 60/120: +3.1; 75/105: +4.9). For comparison, the double-team main specification is matched or exceeded by 22% of its combinations.
- **Reading of the trade-off:** help large and robust (double-team about +10 points); space real in sign but smaller (line-breaking pass about +5 points within 3 s, from about 5%). The line-breaking pass remains outside the joint band of the six measures.

## Added after the results (26 November, declared, to be approved before computing): what does the second defender do?
*Suggested by the double-team result: when the first defender delays, a teammate reaches the carrier more often. Here we look at how the nearest teammate behaves. Related work: the principles of "delay" and "defensive coverage" in the FUT-SAT system (Costa et al., coded by hand from video in small-sided games) and observational studies of defensive coordination (T-pattern analysis, 2021).*
- **Who**: the **second defender** is the first defender's outfield teammate nearest to the carrier **at −1 s** (the same player as in the control of notebook 05 § 13). He is fixed before the choice, so his identity does not depend on what happens afterwards.
- **Measures**, every half second from 0.5 to 3 s:
  1. **distance from the ball** (m): how close he gets to the ball;
  2. **covering**: he is goal-side of the first defender (between him and their own goal by more than 0.5 m, as for "teammates behind the defender"), yes/no;
  3. **facing the ball**: his chest points at the ball (body state `facing == ball`), yes/no, on the frames where his chest is known (the share of known frames is reported).
  Descriptive, without a model: among the double-teams on the carrier (notebook 05 § 7), the share made by the second defender.
- **Model**: as in notebook 05 § 7 (context at −1 s, carrier acceleration, match, teammate already engaging the carrier at the start), plus the second defender's state at −1 s: his distance from the carrier and closing speed, and the starting value of each measure (distance from the ball, covering, facing the ball, all at −1 s). Two versions (with and without the carrier speed); bootstrap by possession (2,000); pointwise intervals and a joint band over the 18 estimates.
- **Before the comparison**: the measures are checked without groups (frequencies, missing values, a few duels drawn).
- **Reading**: covering and facing the ball have no expected direction (they describe the second defender's role). For the distance: "the second defender gets closer to the ball when the first delays" only if the joint band excludes zero, in the negative direction, at least at one instant between 1 and 3 s.
- **Status (26 November):** plan approved; measures checked without groups (notebook 06 § 1–6). **Decisions approved before the comparison:**
  1. The distance from the ball also changes when the ball moves (it grows from 8.0 to 11.5 m while the second defender runs towards the ball at about 1.5 m/s), so the measure of "getting closer" becomes the **approach speed** (the part of his running speed that points at the ball, m/s), with its value at −1 s as starting value; the distance stays only as a description. Reading rule: "the second defender runs towards the ball faster when the first delays" only if the joint band of the approach speed excludes zero, in the positive direction, at least at one instant between 1 and 3 s.
  2. The second defender makes 41% of the double-teams on the carrier: the analysis describes the nearest teammate fixed before the choice, not all the help; declared.
  3. Facing the ball is estimated only on the instants in which his chest is known (about 9 out of 10), with the share of known instants reported for each group.
  The joint band therefore covers 18 estimates: approach speed, covering and facing the ball at 0.5, 1, …, 3 s.
- **Result (notebook 06 § 7).** Joint critical value 2.89 (2.88 without the carrier speed). **Approach speed: reading rule not met** (+0.21, +0.36, +0.29 m/s at 1, 2, 3 s; all intervals include zero; raw 1.8–1.9 against 1.4 m/s). **Covering: no difference** (−0.8 to +1.4 pp; the raw gap of about −11 pp is already there at −1 s). **Chest towards the ball**: +3 to +6 pp from 0.5 to 2.5 s (n.s.), an isolated +11.7 pp at 3 s that passes the joint band (+1.2 … +22.3; 464 duels with the chest known); known instants similar in the two groups (90–97%). **Descriptive:** double-teams per 100 duels 43.9 (facing) against 30.3 (turned), of which by the second defender 14.9 against 13.5: the extra double-teams come almost entirely from other teammates (about 29 against 17 per 100). **Reading:** the nearest teammate does not change what he does; the extra help comes mostly from teammates who were farther away (descriptive).

## Added after the results (26 November, declared): does the extra help come from farther teammates? (last analysis)
*Suggested by the descriptive table of notebook 06 § 7; written here before computing it.*
- **Two outcomes**, by t = 0.5, 1, …, 3 s, in percentage points: (1) **double-team by the second defender**: the second defender (nearest teammate at −1 s) starts an `on_ball_engagement` on the first carrier; (2) **double-team by another teammate**: any other teammate of the first defender (himself and the second defender excluded) does. Each counts the first such engagement after the start, so both can happen in the same duel.
- **Model**: as the double-team of notebook 05 § 7 (context at −1 s, carrier acceleration, match, teammate already engaging the carrier at the start) plus the nearest teammate's distance and closing speed at −1 s (notebook 05 § 13). Two versions (with and without the carrier speed); bootstrap by possession (2,000); pointwise intervals and a joint band over the 12 estimates.
- **Reading rule**: "the extra help comes from teammates who were farther away" only if the joint band of outcome (2) excludes zero, in the positive direction, at least at one instant between 1.5 and 3 s; outcome (1) is reported alongside.
- **Result (notebook 06 § 8): met, at the limit.** Without groups: by the second defender 15%, by another teammate 21%, by either 34%. By the second defender: −0.1 to +3.6 pp, all intervals include zero. By another teammate: about +10 pp from 1.5 s (raw at 3 s 18% vs 30%; +10.4 at 1.5 s, +9.8 at 3 s; about +11 without the carrier speed); joint band (critical value 2.67, 12 estimates) excludes zero at 1.5 s (+0.7 … +20.1) and 2.5 s (+0.3 … +21.4), just includes it at 2 s (−0.1) and 3 s (−1.1).

## Next analysis (26 November, approved; written before computing): does delaying protect the goal?
*The duel analyses look at the first 3 s. Here we follow the attack until the end of its possession, to see whether delaying is associated with less danger. Exploratory, reported whatever it gives.*
- **Window**: from the start of the episode to the end of the attacking team's possession (the sequence of SkillCorner `player_possession` events of the same team; SkillCorner's "last player possession in team possession" flag marks the same point), **capped at 10 s**. Measures by t = 2, 4, 6, 8, 10 s.
- **Four measures**:
  1. **shot**: a possession of the attack ends with a shot;
  2. **ball in the box**: a player of the attack has the ball inside the penalty area he attacks (tracking positions of the players in possession);
  3. **EPV gain**: the highest SkillCorner EPV (`possession_epv_for_end`) reached by the attack's possessions ending by t, minus the EPV at the start of the carrier's possession (`possession_epv_for_start`), in EPV points;
  4. **ball recovered**: the defender's team starts a possession (as in notebook 05).
- **Model**: as in notebook 05 § 7 (context at −1 s, carrier acceleration, match), plus the EPV at the start of the carrier's possession for the EPV measure and a yes/no "carrier already in the box at the start" for the box measure. Two versions (with and without the carrier speed); bootstrap by possession (2,000); pointwise intervals and a joint band over the 20 estimates.
- **Expected direction if delaying protects the goal**: shot, ball in the box and EPV gain lower; recovery higher.
- **Reading rule**: "delaying is associated with less danger" only if, at 10 s, the joint band of at least one of shot, ball in the box and EPV gain excludes zero in the negative direction, **and** none of them excludes zero in the positive direction. Otherwise we describe the profile.
- **Check first, without groups**: length of the remaining possession, frequencies of the four measures by t, missing EPV, expected precision with 148 and 393 episodes, a few possessions drawn at random. If the expected precision is too low to see differences that matter, we say so before comparing.
- **Check done (notebook 07 § 1–6) and decisions approved before the comparison:** the possession is still going at 10 s in 54% of the episodes; by 10 s shot 14.7%, ball in the box 23.0% (5.5% already at the start), recovery 32.3%, EPV gain +0.016 on average (starting value 0.037). (a) The EPV gain is missing in 48% of the episodes at 2 s and 16% at 4 s (no possession of the attack has ended yet), so it is estimated **only at 6, 8 and 10 s** (at most 6% missing); the joint band covers **18 estimates**. (b) Expected precision about ±7 points (shot), ±8 (box), ±9 (recovery), ±0.006 EPV: only large differences can be seen, and a null result will be read as "no large difference". (c) "Carrier already in the box at the start" stays as a control for the box measure.
- **Result (notebook 07 § 7): no evidence of less danger.** Joint critical value 2.92 (18 estimates); no estimate excludes zero with the joint band. By 10 s (with the carrier speed): shot **+6.0 pp** (14.2% turned, 18.9% facing; pointwise −0.0 … +12.5; just excludes zero only at 8 s, +0.3 … +11.5), ball in the box +4.9 pp, recovery +5.0 pp (30.8% → 37.2%), EPV gain +0.003; without the carrier speed smaller (shots +4.0). Reading: delaying does not protect the goal in a measurable way within 10 s; the small tendencies point to a more open duel (slightly more shots and more recoveries), consistent with the line-breaking passes, not demonstrated. Only large differences could be excluded (e.g. halving the shots).

## Check by match (27 November, approved; written before computing)
*With two matches, a result could be carried by one of them. Same model as notebook 05 § 7, estimated separately in each match.*
- **Measures**: double-team on the carrier, line broken and metres gained, at 1, 2 and 3 s.
- **Model**: as notebook 05 § 7 (context at −1 s, carrier acceleration; the match dummy drops out), with and without the carrier speed; bootstrap by possession within each match (2,000).
- **Difference between the matches**: match 1925299 − match 1996435, with a percentile interval from the two independent bootstraps.
- **Descriptive, no model**: raw shares by defending team (four team-matches), with the numbers of episodes.
- **Reading rule**: a result "holds in both matches" if its estimate at 3 s has the same sign as the pooled one in both matches; the matches are "consistent" if the interval of their difference includes zero. Each match has about half the episodes, so the intervals will be wide: the check is about direction and consistency, not about significance in each match.
- **Result (notebook 05 § 15).** Match 1925299: 65 facing, 203 turned; match 1996435: 83 facing, 190 turned. At 3 s with the carrier speed: **double-team +11.1** (−1.8 … +23.5) and **+17.1** (+4.0 … +29.9), difference −6.0 (−25.7 … +12.6); line broken +6.1 and +8.2, difference −2.1 (−12.9 … +8.7); metres −0.64 and +0.49, difference −1.13 (−3.66 … +1.33). Same sign in both matches for the double-team and the line-breaking passes, matches consistent for all three. Descriptive by defending team: the double-team gap appears in three of four teams (Brisbane +23, Adelaide +21, Sydney +12 points) and not in Perth Glory (35% in both groups).

## Part three (27 November, approved): can tracking alone recognise the choice? Feasibility
*Goal: if the defender's choice (facing or turned) can be recognised from positions alone, the findings of the two pose matches can be checked on the other 18 matches of the open data, which have tracking and events but no pose. This step only tests whether that is possible; no outcome is used.*
- **Episodes and labels**: the 541 episodes of the main specification of the two pose matches; label = facing (1) or turned (0), from the pose.
- **Information allowed**: only what tracking gives: positions of the players and of the ball over time, and player metadata (position group). No pose joints, no event after the start of the episode.
- **Features** (computed from displacements over fixed windows in seconds, so that they do not depend on the frame rate; attack towards +x, the defender's own goal at +x):
  1. defender speed over [0, 0.4 s] and over [−0.4 s, 0];
  2. change of speed between the two windows;
  3. angle between his run over [0, 0.4 s] and the direction of his own goal;
  4. angle between his run over [0, 0.4 s] and over [−0.4 s, 0] (how sharply he reversed);
  5. angle between his run and the direction carrier → defender (moving straight away from the carrier or across);
  6. share of his speed across the carrier–defender line;
  7. bend of his path within [0, 0.4 s] (angle between the first and the second 0.2 s);
  8. distance from the carrier at 0, carrier speed towards goal over [0, 0.4 s], how fast the distance between them changes;
  9. his distance from his own goal and from the middle of the pitch (|y|); his position group (central defender, full back, midfielder, forward).
- **Model**: logistic regression on standardised features (`stats.logit`), no tuning.
- **Validation**: trained on one match and tested on the other, in both directions. Reported: AUC; at the threshold that reproduces the share of facing in the training match, sensitivity, specificity and accuracy; calibration by tenths of predicted probability; a one-feature model (defender speed) as a simple benchmark.
- **Reading rule (fixed now)**: the replication is **feasible** if, in both directions, the AUC is at least **0.75** and sensitivity + specificity − 1 is at least **0.4**. The second number is the share of a true difference that survives misclassification (a true 10-point difference would appear as at least 4 points). Otherwise it is not feasible with this approach, and we say so.
- **Result (notebook 09): feasible.** Out of match: AUC 0.91 (train 1925299 → test 1996435) and 0.85 (the other way); sensitivity + specificity − 1 = 0.51 and 0.48; accuracy 83% and 78%; specificity 0.95 and 0.82, sensitivity 0.57 and 0.66. Defender speed alone: AUC 0.84 both ways. Probabilities over-confident (94% predicted → 78% observed). What separates the two: facing defenders move away from the carrier along the line between them (47° against 97°) and more slowly (2.7 against 4.2 m/s). Mistakes follow speed: slow turned defenders are called facing, fast facing defenders are called turned, so the predicted label is partly "retreating slowly". Next, to be written before computing: a bridge check in the two pose matches, the comparison of notebook 05 with the predicted (out-of-match) label instead of the true one (expected about half of the true difference).
- **Correction (27 November, declared).** For a comparison between *predicted* groups, the share of a true difference that survives is not sensitivity + specificity − 1 but **PPV + NPV − 1** (positive + negative predictive value − 1): the difference between predicted groups is (PPV + NPV − 1) × the true difference, if the errors do not depend on the outcome. Both are around 0.5 here, so the feasibility verdict does not change; the bridge check uses the correct factor.

## Bridge check (27 November, approved; written before computing)
*In the two pose matches both labels exist. If the predicted label measures the same thing as the posture, the comparison of notebook 05 run with the predicted label should give the true difference shrunk by the factor above; a different number would mean that the predicted label also captures something else (for example retreating slowly).*
- **Labels**: for each episode, the out-of-match prediction of notebook 09 (model trained on the other match, threshold = share of facing in the training match).
- **Episodes**: the 541 with a true label (main), and all 579 including those without pose at the start (as a replication would use them).
- **Measures and model**: double-team on the carrier, line broken and metres gained, at 1, 2 and 3 s; model of notebook 05 § 7 (with and without the carrier speed).
- **Expected value**: f × the true-label estimate, with f = PPV + NPV − 1 of the out-of-match predictions on the 541 episodes (f treated as fixed).
- **Uncertainty**: one bootstrap by possession; in each replicate the true-label and the predicted-label estimates are computed on the same resample, which gives an interval for the **gap** = predicted-label estimate − f × true-label estimate.
- **Reading rule**: the predicted label "measures the right thing" for the double-team if, at 3 s, its estimate has the same sign as the true-label one **and** the interval of the gap includes zero. If the gap is clearly positive, the predicted label carries something more than the posture (and a replication would overstate); if clearly negative, it carries less. The same is reported for the line-breaking passes and the metres.
- **Result (notebook 09 § 5): met.** PPV 0.66, NPV 0.86, **f = 0.52**. Double-team at 3 s (with the carrier speed): true label +13.9, expected f × true +7.2, **predicted label +5.6** (−3.5 … +15.0), gap −1.6 (−9.5 … +6.5); at 2 s predicted +9.2 against expected +7.6. All 579 episodes: +6.2 at 3 s. Line broken: predicted +3.4 against expected +3.7; metres around zero. No sign that the predicted label overstates; the gap intervals (about ±8 points) exclude only a large distortion.
- **Closer look and decision (27 November, notebook 09 § 6–7).** The shrinking factor changes between matches (0.43 and 0.66, because the threshold copies the share of facing of the training match); a 2-feature model (speed and angle of the run to the carrier line) classifies at least as well (AUC 0.93 and 0.87); the defenders facing the attacker are recognised only about 6 in 10 times (20% when they retreat faster than 4 m/s). A replication with the predicted label could not separate the posture from retreating slowly, nor estimate the size of the difference: **the replication on the other 18 matches is not pursued.** Notebook 09 remains as a description of how far the choice can be recognised from tracking alone.

## Blind check of the groups (1 December, added after the results, declared)
*The whole study rests on the split facing / turned in the first 0.4 s; validation v2 checked the way of moving with a proposed reading in view. This check is on the duels of the study, blind. It changes no estimate: it says how much the split can be trusted.*
- **Cases**: 40 of the 541 duels, 20 per group (seed 2027), leaving out the 18 already seen by the author (viewer chapters and examples, figure 1). Shown in 3D from −0.5 to +1.2 s with the 0.4 s window marked; the author labels the way of moving (runs / sideways / backwards / unclear) without the key and without a proposed reading.
- **Measures**: agreement on the clear cases, Cohen's kappa, agreement within each group of the tool (PPV, NPV with the eye as reference), and the dilution factor PPV + NPV − 1 of notebook 09, with intervals from resampling the cases within each group.
- **Result (notebook 02 § 7e)**: same group in 30 of 35 clear cases (kappa 0.72, 0.49–0.94); tool `facing` confirmed in 16/17, tool `turned` in 14/18 (the four exceptions look sideways to the eye while the tool sees the chest within 8–49° of the run); 5 unclear. Dilution factor **0.72** (0.49–0.94; 0.50 with the unclear cases as disagreements): if the errors do not depend on the outcome, the differences of the study are underestimated in size, not overestimated.

## Where the study stands (26 November 2026)
The analyses planned so far are complete; further analyses may follow, each written here before computing. Summary so far: facing the play instead of turning is associated with no change in the metres gained by the attack, about +10 points of double-teams on the carrier (robust), coming mostly from teammates other than the nearest one (at the limit of the joint band), and about +5 points of line-breaking passes within 3 s (robust in sign only). Associations in two matches; the analyses added after the results are declared above.

## Why and when
The main outcome (metres conceded in 3 s) shows no demonstrable difference; the analyses added after the results point to a bracket between zero and about −1 m. We want a **defensive tactical result** and an **overall picture** of delaying against turning, looking both at **the attack** and at the defender's **teammates**. The football reason: one delays not only to take metres away, but to **avoid being beaten**, **avoid conceding line-breaking passes**, **wait for the double-team** and **give teammates time** to get back.

**Transparency statement.** Outcomes 1–3 were already in the plan (secondary outcomes); outcomes 4–5 are **added on 25 November, after seeing the result on metres**. All of them are written here **before** computing them and will **all** be reported, whatever result they give.

## On whom, with what
- **Same episodes** as the main specification: 541 (148 facing, 393 turned), thresholds 60°/120°, 0.4 s, 1.5 m/s, 60°, 15 m.
- **Same horizon**: H = 3 s from time zero.
- **Same model**: OLS with the context at −1 s (defender–carrier distance, carrier speed towards goal, carrier distance from goal, teammates behind), carrier acceleration over the last 0.4 s, match. For yes/no outcomes it is a linear probability model: the estimate is a **difference in probability** (percentage points). 95% interval with a bootstrap by possession (2,000 replications).
- **Two versions for each outcome**, decided now: **with** and **without** the carrier speed (the bracket of § 10c–10d of notebook 04).

## The outcomes
| # | Side | Outcome within 3 s | Exact definition | Expected direction if delaying helps |
|---|---|---|---|---|
| 1 | attack | **Defender beaten** | in at least one frame in which the attack controls the ball (chain of § 6), the player in possession is at least **1 m closer to goal** than the first defender | less frequent |
| 2 | attack | **Line broken** | a **completed** pass played by the chain within 3 s breaks **at least one defensive line** according to SkillCorner (`first_line_break`, `second_last_line_break` or `last_line_break` true). *Change from the original plan ("last line"), decided before computing: breaks of the last line are only 38 in both matches together, too few; their number is reported anyway.* | less frequent |
| 3 | attack | **Ball recovered** | the first possession of the defender's team after the start of the episode begins within 3 s | no expected direction (delaying does not go for the ball, but can favour help) |
| 4 | teammates | **Teammates behind the ball** *(main outcome of the teammates side)* | number of outfield teammates of the first defender (himself excluded, goalkeeper excluded) between the ball and their own goal at 3 s; the model adds as a control the same number at −1 s | higher |
| 5 | teammates | **Double-team** | a teammate of the first defender makes an engagement on the player in possession (SkillCorner `on_ball_engagement` event, any subtype) that starts within 3 s | more frequent |

The metres outcome (already computed) remains the main outcome of the attack side.

## How we will read it (decided now)
- For every outcome: estimate and interval in the two versions.
- **Correction for multiple testing**: Holm over the 5 new outcomes, version with the carrier speed (p-values from the bootstrap).
- "Small in practice" thresholds: **5 percentage points** for yes/no outcomes; **0.25 teammates** for outcome 4 (one extra teammate every four duels).
- **Picture favourable to delaying** only if: outcome 4 **or** at least two of outcomes 1, 2, 4, 5 are significant after Holm in the expected direction, **and** no outcome is significant in the opposite direction.
- If no outcome survives Holm: we will describe the profile of the estimates (how many go in the expected direction), without speaking of an effect.
- Always: it is an association, not a cause.

## Controls
1. **Common support** [0.1, 0.9] as in the main estimate.
2. **Only teammates seen by the camera** (outcome 4): teammates getting back are often off camera and their position is estimated by SkillCorner; the count is redone only with the detected teammates (`detected`).
3. **Profile by horizon** (1–5 s) of outcome 4, descriptive only, as in § 10d.

## Before the outcomes by group (as in step 4a)
For every outcome: frequencies on **all episodes together** and a few episodes drawn at random, to check that the definitions measure what they should. Only afterwards, the facing − turned comparison.
