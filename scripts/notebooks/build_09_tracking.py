from pathlib import Path
NB = Path(__file__).resolve().parents[2] / "notebooks"
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# 09 · Can tracking alone recognise the choice? (feasibility)

**Why.** Everything so far rests on the two matches with pose. The other 18 matches of the open data have tracking and events but no pose. If the defender's choice (facing the play or runs back) can be recognised **from positions alone**, the findings can be checked on those 18 matches, on data that played no part in finding them.

**This notebook only tests whether that is possible.** The plan (`docs/PLAN_3B.md`, part three) was written before computing. The labels come from the pose (the 541 episodes of the main specification); the model sees only what tracking gives: positions over time and the player's position group. No outcome of the duel is used.

**Reading rule (plan):** feasible if, training on one match and testing on the other, in both directions, the AUC is at least **0.75** and sensitivity + specificity − 1 is at least **0.4** (the share of a true difference that survives misclassification)."""))

cells.append(code("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from bodystates import from_tracking as ft, paths, retreat, stats, viz

viz.style()
pd.set_option("display.precision", 3)
P = paths.POSE_MATCHES
EP = pd.concat([retreat.episodes(m) for m in P], ignore_index=True)
K = EP[EP.group != "unknown"].copy()
K["y"] = (K.group == "facing").astype(int)
F = pd.concat([ft.features(m, K[K.match_id == m]) for m in P], ignore_index=True)
D = K[["key", "match_id", "y"]].merge(F, on="key")
print(f"episodes: {len(D)} ({D.y.sum()} facing, {(1 - D.y).sum()} runs back) · missing feature values: {int(D[ft.FEATURES].isna().sum().sum())}")
for m in P:
    print(f"  match {m}: {int((D.match_id == m).sum())} episodes, {D[D.match_id == m].y.mean():.0%} facing")"""))

cells.append(md("""## 1. The features
All from positions, over fixed windows in seconds (0.4 s before and after the start), with the attack towards +x (the defender's own goal at +x). Mean by label, to see what separates the two ways of retreating."""))
cells.append(code("""LABEL = {"speed_post": "defender speed, 0–0.4 s (m/s)", "speed_pre": "defender speed, −0.4–0 s (m/s)", "speed_change": "change of speed (m/s)",
         "angle_to_goal": "angle of the run to his own goal (°)", "reversal": "turn of the run between the two windows (°)",
         "angle_from_carrier": "angle of the run to the line carrier → defender (°)", "across_share": "share of speed across that line",
         "bend": "bend of the path within 0–0.4 s (°)", "dist_carrier": "distance from the carrier (m)", "carrier_speed_goal": "carrier speed towards goal (m/s)",
         "closing": "change of the defender–carrier distance (m/s)", "goal_dist": "distance from his own goal (m)", "abs_y": "distance from the middle (|y|, m)",
         "central_defender": "central defender (share)", "full_back": "full back (share)", "midfielder": "midfielder (share)"}
g1, g0 = D[D.y == 1], D[D.y == 0]
pd.DataFrame({"facing (mean)": g1[ft.FEATURES].mean(), "runs back (mean)": g0[ft.FEATURES].mean(),
              "SMD": [stats.smd(g1[c], g0[c]) for c in ft.FEATURES]}).rename(index=LABEL).round(2)"""))

cells.append(md("""## 2. Train on one match, test on the other
Logistic regression on standardised features, fitted on one match and applied, unchanged, to the other. The threshold for "facing" reproduces the share of facing in the training match. Benchmark: the same model with the defender's speed only."""))
cells.append(code("""def fit(train, cols):
    mu, sd = train[cols].mean(), train[cols].std().replace(0, 1)
    M = np.column_stack([np.ones(len(train)), ((train[cols] - mu) / sd).to_numpy()])
    b = stats.logit(train.y.to_numpy(float), M)
    thr = np.quantile(stats.predict_logit(b, M), 1 - train.y.mean())
    return {"cols": cols, "mu": mu, "sd": sd, "b": b, "thr": thr}

def predict(model, df):
    M = np.column_stack([np.ones(len(df)), ((df[model["cols"]] - model["mu"]) / model["sd"]).to_numpy()])
    return stats.predict_logit(model["b"], M)

def evaluate(model, test):
    p = predict(model, test)
    y = test.y.to_numpy(bool)
    pred = p >= model["thr"]
    sens, spec = (pred & y).sum() / y.sum(), (~pred & ~y).sum() / (~y).sum()
    return {"AUC": stats.auc(y, p), "sensitivity": sens, "specificity": spec, "sens + spec − 1": sens + spec - 1,
            "accuracy": (pred == y).mean(), "predicted facing (%)": 100 * pred.mean(), "true facing (%)": 100 * y.mean()}, p

rows, PRED = [], {}
for a, b_ in [(P[0], P[1]), (P[1], P[0])]:
    tr, te = D[D.match_id == a], D[D.match_id == b_]
    for name, cols in [("all features", ft.FEATURES), ("defender speed only", ["speed_post"])]:
        res, p = evaluate(fit(tr, cols), te)
        rows.append({"train → test": f"{a} → {b_}", "model": name, **res})
        if name == "all features":
            PRED[b_] = p
CV = pd.DataFrame(rows).set_index(["train → test", "model"])
display(CV.round(3))
full = CV.xs("all features", level="model")
ok = (full.AUC >= 0.75).all() and (full["sens + spec − 1"] >= 0.4).all()
print(f"reading rule of the plan: {'FEASIBLE' if ok else 'NOT feasible'} "
      f"(AUC {full.AUC.min():.2f}–{full.AUC.max():.2f}; sens + spec − 1 {full['sens + spec − 1'].min():.2f}–{full['sens + spec − 1'].max():.2f})")"""))

cells.append(code("""D["p_out"] = np.nan
for m in P:
    D.loc[D.match_id == m, "p_out"] = PRED[m]          # each episode predicted by the model trained on the OTHER match
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
ax = axs[0]
for m, col in zip(P, [viz.RED, viz.INK]):
    s = D[D.match_id == m]
    y, p = s.y.to_numpy(bool), s.p_out.to_numpy()
    th = np.r_[np.inf, np.sort(np.unique(p))[::-1], -np.inf]
    tpr = [(p[y] >= t).mean() for t in th]; fpr = [(p[~y] >= t).mean() for t in th]
    ax.plot(fpr, tpr, color=col, lw=2, label=f"tested on {m} (AUC {stats.auc(y, p):.2f})")
ax.plot([0, 1], [0, 1], color=viz.GRAY, ls=":", lw=1)
ax.set(xlabel="runs back predicted as facing (false positive rate)", ylabel="facing recognised (true positive rate)", title="ROC, out of match")
ax.legend(fontsize=8, loc="lower right")
ax = axs[1]
bins = pd.qcut(D.p_out, 10, duplicates="drop")
cal = D.groupby(bins, observed=True).agg(pred=("p_out", "mean"), obs=("y", "mean"), n=("y", "size"))
ax.plot([0, 1], [0, 1], color=viz.GRAY, ls=":", lw=1)
ax.plot(cal.pred, cal.obs, color=viz.RED, marker="o", lw=2)
ax.set(xlabel="predicted probability of facing (out of match)", ylabel="observed share facing", title="calibration, by tenths of prediction",
       xlim=(0, 1), ylim=(0, 1))
plt.show()
cal.round(2)"""))
cells.append(md("""**Reading.** The rule of the plan is met: out of match the AUC is 0.91 (tested on 1996435) and 0.85 (tested on 1925299), and sensitivity + specificity − 1 is 0.51 and 0.48. At the threshold 83% and 78% of the episodes are classified correctly; defenders who run back are recognised well (specificity 0.95 and 0.82), facing ones about six times out of ten (sensitivity 0.57 and 0.66). The defender's speed alone already gives an AUC of 0.84 in both directions: the full model adds something in one direction (0.91), little in the other.

**Calibration**: the out-of-match probabilities are too extreme. Where the model says 94%, 78% are facing; where it says 11%, 28% are. The model is over-confident, as expected with 16 features fitted on about 270 episodes. A replication would use the classification and correct for its errors, not the probabilities as they are."""))

cells.append(md("""## 3. What the model looks at
The model fitted on both matches together (for description only; the validation above uses one match at a time). Coefficients on standardised features: the change in the log-odds of "facing" for one standard deviation."""))
cells.append(code("""both = fit(D, ft.FEATURES)
coef = pd.Series(both["b"][1:], index=[LABEL[c] for c in ft.FEATURES]).sort_values()
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
ax.barh(coef.index, coef.values, color=np.where(coef.values > 0, viz.RED, viz.GRAY))
ax.axvline(0, color=viz.INK, lw=0.8)
ax.set(xlabel="coefficient (log-odds of facing per standard deviation)", title="what pushes towards 'facing the play'")
ax.tick_params(axis="y", labelsize=8)
plt.show()"""))
cells.append(md("""**Reading.** Two things separate the two ways of retreating, and both make football sense. A defender facing the play moves **away from the carrier along the line between them** (angle of the run to that line: 47° on average against 97° for defenders who run back), keeping him in front; a defender who runs back runs across that line, towards the space he is covering. And the facing defender is **slower** (2.7 against 4.2 m/s): backpedalling or sliding is slower than running. Central defenders and a slightly bending path also point towards facing."""))

cells.append(md("""## 4. Where it makes mistakes
Out-of-match predictions at the plan's threshold, by the defender's speed."""))
cells.append(code("""thr = {m: fit(D[D.match_id != m], ft.FEATURES)["thr"] for m in P}
D["pred"] = [p >= thr[m] for p, m in zip(D.p_out, D.match_id)]
D["speed band"] = pd.cut(D.speed_post, [0, 2, 3, 4, 20], labels=["< 2 m/s", "2–3 m/s", "3–4 m/s", "> 4 m/s"])
err = D.groupby("speed band", observed=True).agg(episodes=("y", "size"), facing_share=("y", "mean"), predicted_facing=("pred", "mean"),
                                               facing_recognised=("pred", lambda s: s[D.loc[s.index, "y"] == 1].mean()),
                                               turned_recognised=("pred", lambda s: 1 - s[D.loc[s.index, "y"] == 0].mean()))
(100 * err.drop(columns="episodes")).round(0).assign(episodes=err.episodes)"""))
cells.append(md("""**Reading.** The mistakes follow speed. Below 2 m/s the model calls almost everyone facing (78%), so it misses most of the slow defenders who run back (32% recognised); above 4 m/s it puts almost everyone in the runs-back group, so it misses most of the fast facing defenders (20% recognised). Between 2 and 4 m/s it does better both ways. This matters for a replication: the predicted label is partly "retreating slowly" rather than "facing the play". If slowness itself, and not the posture, went with more double-teams, a replication with the predicted label would mix the two.

## Verdict
**Feasible by the rule of the plan.** Before using the 18 matches, one check is needed, in the two pose matches where both labels exist: does the comparison of notebook 05 give the expected result when it uses the *predicted* label (out of match) instead of the true one? A difference of +10 points should appear shrunk by about half; a very different number would mean that the predicted label measures something else. That is the bridge check of section 5.

*Correction (declared in the plan): for a comparison between predicted groups the share of a true difference that survives is PPV + NPV − 1, not sensitivity + specificity − 1; both are around 0.5 here, so the verdict does not change.*"""))

cells.append(md("""## 5. Bridge check: the comparison of notebook 05 with the predicted label
*Written in the plan (part three, "Bridge check") before computing.* In the two pose matches both labels exist. If the predicted label measures the same thing as the posture, the comparison of notebook 05 run with it should give the true-label difference shrunk by **f = PPV + NPV − 1**. One bootstrap by possession; in each replicate both estimates are computed on the same resample, which gives an interval for the **gap** = predicted-label estimate − f × true-label estimate.

**Reading rule:** the predicted label "measures the right thing" for the double-team if, at 3 s, its estimate has the same sign as the true-label one and the interval of the gap includes zero."""))
cells.append(code("""from bodystates import duel
# out-of-match predictions for ALL 579 episodes (also those without pose at the start), threshold of the training match
FA = pd.concat([ft.features(m, EP[EP.match_id == m]) for m in P], ignore_index=True)
A = EP[["key", "match_id", "possession_id", "group", "c_accel"]].merge(FA, on="key")
A["y_true"] = np.where(A.group == "unknown", np.nan, (A.group == "facing").astype(float))
A["y_pred"] = np.nan
for m in P:
    model = fit(D[D.match_id != m], ft.FEATURES)
    s = A.match_id == m
    A.loc[s, "y_pred"] = (predict(model, A[s]) >= model["thr"]).astype(float)
lab = A.dropna(subset=["y_true"])
ppv = lab[lab.y_pred == 1].y_true.mean(); npv = 1 - lab[lab.y_pred == 0].y_true.mean()
f = ppv + npv - 1
print(f"out-of-match predictions on the 541 labelled episodes: PPV {ppv:.2f}, NPV {npv:.2f} → f = PPV + NPV − 1 = {f:.2f}")
print(f"episodes predicted facing: {int(A.y_pred.sum())} of {len(A)} (of the 38 without pose: {int(A[A.group == 'unknown'].y_pred.sum())})")"""))
cells.append(code("""CTX = pd.concat([retreat.context_at(m, EP[EP.match_id == m]) for m in P], ignore_index=True)
PRE = {c: c + "_pre" for c in ["dist_m", "c_speed_to_goal", "c_dist_to_goal_m", "cover_behind"]}
R = pd.concat([duel.duel_record(m, EP[EP.match_id == m]) for m in P], ignore_index=True)
B = A.merge(CTX.rename(columns=PRE), on="key").merge(R[["key", "t_double", "t_line", "engaged_at_start", "gain_1", "gain_2", "gain_3"]], on="key")
B["poss"] = B.match_id.astype(str) + ":" + B.possession_id.astype(str)
B["engaged_at_start"] = B.engaged_at_start.astype(float)
X_PRE = list(PRE.values()) + ["c_accel"]
VERS = {"with carrier speed": X_PRE, "without carrier speed": [c for c in X_PRE if c != "c_speed_to_goal_pre"]}
OUT = {"double": ("double-team on the carrier", "pp", ["engaged_at_start"], lambda d, t: 100.0 * (d.t_double <= t)),
       "line": ("line broken", "pp", [], lambda d, t: 100.0 * (d.t_line <= t)),
       "metres": ("metres gained", "m", [], lambda d, t: d[f"gain_{t:g}"])}
TB = (1.0, 2.0, 3.0)

def tau_of(df, label, covs, extra, y):
    M, _ = stats.design(df, covs + extra, ["match_id"])
    X = np.column_stack([M[:, :1], df[label].to_numpy(float), M[:, 1:]])
    with np.errstate(all="ignore"):
        return float(np.linalg.lstsq(X, y, rcond=None)[0][1])

def all_taus(df):
    lab_ = df[df.y_true.notna()]
    out = []
    for v, covs in VERS.items():
        for name, (_, _, extra, fy) in OUT.items():
            for t in TB:
                out += [tau_of(lab_, "y_true", covs, extra, fy(lab_, t).to_numpy(float)),
                        tau_of(lab_, "y_pred", covs, extra, fy(lab_, t).to_numpy(float)),
                        tau_of(df, "y_pred", covs, extra, fy(df, t).to_numpy(float))]
    return np.array(out)

idx = [(v, name, t, kind) for v in VERS for name in OUT for t in TB for kind in ("true label (541)", "predicted label (541)", "predicted label (579)")]
B = B.reset_index(drop=True)
est = all_taus(B)
groups = list(B.groupby("poss").indices.values())
rng = np.random.default_rng(2026)
boots = np.array([all_taus(B.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]) for _ in range(2000)])
T = pd.DataFrame({"tau": est, "low": np.percentile(boots, 2.5, axis=0), "high": np.percentile(boots, 97.5, axis=0)},
                 index=pd.MultiIndex.from_tuples(idx, names=["version", "measure", "t", "label"]))
rows = []
for v in VERS:
    for name, (label, unit, _, _) in OUT.items():
        for t in TB:
            k = [i for i, x in enumerate(idx) if x[:3] == (v, name, t)]
            tt, tp, tp579 = est[k[0]], est[k[1]], est[k[2]]
            gap = boots[:, k[1]] - f * boots[:, k[0]]
            lo, hi = np.percentile(gap, [2.5, 97.5])
            fm = (lambda x: f"{x:+.2f}") if unit == "m" else (lambda x: f"{x:+.1f}")
            rows.append({"version": v, "measure": label, "t (s)": t, "true label": f"{fm(tt)} ({fm(T.iloc[k[0]].low)} … {fm(T.iloc[k[0]].high)})",
                         "expected f × true": fm(f * tt),
                         "predicted label (541)": f"{fm(tp)} ({fm(T.iloc[k[1]].low)} … {fm(T.iloc[k[1]].high)})",
                         "gap (predicted − f × true)": f"{fm(tp - f * tt)} ({fm(lo)} … {fm(hi)})",
                         "predicted label, all 579": f"{fm(tp579)} ({fm(T.iloc[k[2]].low)} … {fm(T.iloc[k[2]].high)})",
                         "_gap_ok": lo <= 0 <= hi, "_same_sign": np.sign(tp) == np.sign(tt)})
BR = pd.DataFrame(rows)
display(BR.drop(columns=["_gap_ok", "_same_sign"]).set_index(["version", "measure", "t (s)"]))
d3 = BR[(BR.version == "with carrier speed") & (BR.measure == "double-team on the carrier") & (BR["t (s)"] == 3.0)].iloc[0]
print(f"reading rule (double-team at 3 s, with carrier speed): same sign {d3._same_sign}, gap interval includes zero {d3._gap_ok} → "
      f"{'the predicted label MEASURES THE RIGHT THING' if (d3._same_sign and d3._gap_ok) else 'the predicted label does NOT reproduce the posture result'}")"""))
cells.append(md("""**Reading.**
- The predicted groups are about two-thirds pure on the "facing" side (PPV 0.66) and 86% pure on the "runs back" side (NPV 0.86): f = 0.52, so a true difference should appear about halved.
- **Double-team**: with the true label +13.9 points at 3 s; with the predicted label **+5.6**, close to the expected +7.2 (gap −1.6, from −9.5 to +6.5); at 2 s +9.2 against an expected +7.6. **Reading rule met**: same sign, and the interval of the gap includes zero. Using all 579 episodes, as a replication would, gives the same (+6.2 at 3 s, +9.8 at 2 s).
- **Line-breaking passes and metres** behave the same way: line broken +3.4 against an expected +3.7; metres around zero.
- There is no sign that the predicted label overstates the result. If "retreating slowly" carried more double-teams than the posture does, the predicted-label estimates would sit above f × the true ones; they sit around them, slightly below at 3 s.
- **Limit**: the intervals of the gap are wide (about ±8 points): the check can exclude a large distortion, not a moderate one.

**Consequence for the 18 matches.** With the model trained on the two pose matches, the double-team difference expected there is about half of the true one, around +5 to +7 points; with about nine times as many episodes, a difference of that size can be seen. The replication would test the same comparison on matches that played no part in finding it."""))

cells.append(md("""## 6. Can it really be estimated? A closer look before the 18 matches
Four checks with the data we already have (no new data, no new outcome): (a) how stable the shrinking factor f is from one match to the other; (b) whether a simpler model does as well, since 16 features on about 270 episodes per match may not travel well; (c) whether the mistakes depend on the situation (the situation is in the comparison model); (d) how often a difference of the expected size would be seen with about 5,000 episodes."""))
cells.append(code("""# (a) the shrinking factor, match by match, and its sampling uncertainty
def factor(df):
    ppv = df[df.y_pred == 1].y_true.mean(); npv = 1 - df[df.y_pred == 0].y_true.mean()
    return ppv, npv, ppv + npv - 1
L_ = B[B.y_true.notna()].reset_index(drop=True)
rows = []
for m in P:
    s = L_[L_.match_id == m]
    ppv, npv, fm = factor(s)
    rows.append({"tested on": m, "true facing (%)": 100 * s.y_true.mean(), "predicted facing (%)": 100 * s.y_pred.mean(),
                 "PPV": ppv, "NPV": npv, "f = PPV + NPV − 1": fm})
gp = list(L_.groupby("poss").indices.values())
rng = np.random.default_rng(7)
fb = np.array([factor(L_.iloc[np.concatenate([gp[i] for i in rng.integers(0, len(gp), len(gp))])])[2] for _ in range(2000)])
display(pd.DataFrame(rows).set_index("tested on").round(2))
print(f"pooled f = {f:.2f}, bootstrap 95% interval {np.percentile(fb, 2.5):.2f} … {np.percentile(fb, 97.5):.2f}")"""))
cells.append(code("""# (b) simpler models, judged only on classification (no outcome)
CAND = {"defender speed only": ["speed_post"],
        "speed + angle to the carrier line": ["speed_post", "angle_from_carrier"],
        "speed + angle + bend + central defender": ["speed_post", "angle_from_carrier", "bend", "central_defender"],
        "all 16 features": ft.FEATURES}
rows = []
for name, cols in CAND.items():
    preds, r = [], {"model": name}
    for a, b_ in [(P[0], P[1]), (P[1], P[0])]:
        mdl = fit(D[D.match_id == a], cols); te = D[D.match_id == b_]
        p = predict(mdl, te)
        r[f"AUC on {b_}"] = stats.auc(te.y.to_numpy(bool), p)
        preds.append(pd.DataFrame({"y_true": te.y.to_numpy(float), "y_pred": (p >= mdl["thr"]).astype(float), "p": p}))
    pr = pd.concat(preds)
    r["f (pooled)"] = factor(pr)[2]
    hi = pr[pr.p >= 0.8]
    r["predicted ≥ 0.8: share facing"] = hi.y_true.mean() if len(hi) else np.nan
    rows.append(r)
pd.DataFrame(rows).set_index("model").round(2)"""))
cells.append(code("""# (c) are the mistakes different in different situations?
L_["carrier speed at −1 s"] = pd.cut(L_.c_speed_to_goal_pre, [-np.inf, 1.5, 3.5, np.inf], labels=["< 1.5 m/s", "1.5–3.5", "> 3.5"])
L_["distance at −1 s"] = pd.cut(L_.dist_m_pre, [-np.inf, 5, 8, np.inf], labels=["< 5 m", "5–8 m", "> 8 m"])
L_["zone"] = pd.cut(L_.c_dist_to_goal_m_pre, [-np.inf, 35, 60, np.inf], labels=["< 35 m from goal", "35–60 m", "> 60 m"])
out = []
for var in ["carrier speed at −1 s", "distance at −1 s", "zone"]:
    for lv, s in L_.groupby(var, observed=True):
        fa, tu = s[s.y_true == 1], s[s.y_true == 0]
        out.append({"situation": var, "level": lv, "facing": len(fa), "facing recognised (%)": 100 * fa.y_pred.mean() if len(fa) else np.nan,
                    "runs back": len(tu), "runs back recognised (%)": 100 * (1 - tu.y_pred.mean()) if len(tu) else np.nan,
                    "f": factor(s)[2] if s.y_pred.nunique() == 2 else np.nan})
pd.DataFrame(out).set_index(["situation", "level"]).round(2)"""))
cells.append(code("""# (d) how often would a difference of the expected size be seen on the 18 matches?
from math import erf, sqrt
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
j = idx.index(("with carrier speed", "double", 3.0, "predicted label (579)"))
se2 = boots[:, j].std(ddof=1)
n2, n18 = len(B), int(round(18 * len(B) / 2))
se18 = se2 * np.sqrt(n2 / n18)
print(f"standard error of the predicted-label double-team estimate: {se2:.1f} points with {n2} episodes → about {se18:.1f} with {n18} "
      "(assuming the 18 matches give as many episodes per match as these two)")
rows = []
for true in (6.0, 10.0, 14.0):
    for fx in (0.43, 0.52, 0.66):
        e = fx * true
        rows.append({"true difference (points)": true, "f": fx, "expected with predicted label": e,
                     "power (5% two-sided)": Phi(e / se18 - 1.96) + Phi(-e / se18 - 1.96)})
pd.DataFrame(rows).pivot(index="true difference (points)", columns="f", values="power (5% two-sided)").round(2).rename_axis(columns="f →")"""))
cells.append(md("""**Reading.**
- **(a) The shrinking factor is not stable from match to match**: 0.43 when testing on 1925299, 0.66 when testing on 1996435 (pooled 0.52, bootstrap interval 0.42–0.61). The reason is the threshold: it reproduces the share of facing of the training match, so where the true share differs (24% against 30%) the model over-predicts facing in one match (29%, PPV 0.54) and under-predicts it in the other (21%, PPV 0.82). The **direction** of a difference survives either way; its **size** on new matches could only be corrected roughly (dividing by a factor between about 0.4 and 0.65).
- **(b) A simpler model does better.** Speed plus the angle of the run to the carrier line (2 features) gives an out-of-match AUC of 0.93 and 0.87 and f = 0.58, at least as good as the 16-feature model (0.91, 0.85, f = 0.52). Speed alone gives 0.84 both ways. With so few episodes, the 2-feature model is the safer one to carry to other matches.
- **(c) The mistakes depend little on the situation.** Facing defenders are recognised 57–71% of the time and runs-back ones 83–94% in every band of carrier speed, distance and zone; f goes from 0.45 (slow carriers) to 0.65 (fast carriers). The comparison controls for the situation, so this changes how much the difference shrinks in each situation, not its direction.
- **(d) Power.** On these two matches the predicted-label estimate has a standard error of 4.5 points; with about 5,200 episodes (18 matches, if they give as many episodes as these two) it would be about 1.5. A true difference of 10 points (the typical value of the grid in notebook 05) would be seen 82–99% of the time depending on f; a true difference of 6 points only 41–76% of the time.

**Can it be estimated?** The **direction** of the double-team difference, yes, with good power if the true difference is around 10 points. Its **size** only roughly, because the shrinking factor itself changes between matches. Two things should be settled before the 18 matches: (1) use the simpler 2-feature model, decided now on classification alone, and repeat the bridge check with it; (2) check that the features computed from the raw tracking (10 frames per second) match those computed here from the positions in the pose files, by downloading the tracking of these two matches."""))

cells.append(md("""## 7. Decision: the replication on the other 18 matches is not pursued
*27 November 2026.* The checks above show what tracking alone can and cannot do:
- it recognises the defender who **runs back** well (83–95% out of match), but only about **6 in 10** of those who **face the attacker** (57–66%), and far fewer when they retreat fast (43% at 3–4 m/s, 20% above 4 m/s);
- the predicted "facing" group is therefore mostly "retreating slowly, in line with the carrier", and one in three of its members in fact runs back;
- the shrinking factor changes between matches (0.43 and 0.66).

A replication with the predicted label could say whether a similar **movement** goes with more double-teams, but it could not separate the posture from retreating slowly, and it could not estimate the size of the difference. It would not confirm the result on the posture, so it is not pursued.

**What this notebook keeps:** a description, with validated numbers, of how far the choice can be recognised from positions alone: an AUC of about 0.85–0.9 out of match, mostly from the defender's speed and the angle of his run to the carrier line, with the defenders facing the attacker as the hard case. The findings of the study rest on the two matches with pose."""))

nb.cells = cells
path = str(NB / "09_from_tracking.ipynb")
NotebookClient(nb, timeout=1800, kernel_name="python3",
               resources={"metadata": {"path": str(NB)}}).execute()
nbf.write(nb, path)
print("ok", path)
