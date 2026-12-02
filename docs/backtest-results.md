# Backtest results

Protocol: `docs/backtest-preregistration.md`, revision 2, frozen against commit
`e65c3e0`. Settings frozen in `data/backtest/settings.json` from TUNE only.
Analysis code frozen in `scripts/backtest/report.py` at commit `9c19bda`, before
TEST was read. Console logs in `data/backtest/report_test_*.txt`, machine-readable
results in `data/backtest/results_test_*.json`.

**TEST: 279 players, 2,147 cells on the primary window** (h ∈ {1,2,3}, metric
`ws`), after common support. Attempt rates before intersection were 98.9–100%
for every arm, so no arm bought accuracy by declining the hard cases and the
§7 caveat does not bite.

Everything below is **accuracy conditional on playing three more seasons** — the
estimand declared in §10, not what the dashboard implicitly promises.

---

## The short version

All three questions have answers, and they are not the hoped-for ones.

1. **Is any method statistically significant in predicting?** No. All three are
   significantly *worse* than the benchmark.
2. **Which one is best?** The Model Confidence Set is the single benchmark arm.
   Among the three methods ε-neighborhood is consistently least bad, but none is
   in the set, so no ranking among them is reported.
3. **What are the optimal parameters?** `k = 40` for both k-NN variants,
   `ε = 1.5`, `min_support = 3`, `m = 4` for the benchmark — with the large
   caveat that accuracy improves monotonically in `k` and `ε` all the way to the
   top of the grid, which is itself the finding (see "What the grid shape says").

§12 named the sharpest possible adverse outcome in advance: *Marcel beats all
three shipped methods, and the anchor main effect is large while the matcher main
effect is near zero.* That is what happened, except the matcher effect is not
near zero — it is reliably positive, meaning similarity weighting made things
worse than not using it.

---

## Q1 — does any method beat the benchmark?

Marcel (A2 × `league`, `m = 4`) MAE **1.6947**. One-sided DM, Holm-corrected,
family-wise α = 0.05. Positive difference = the method is worse.

| arm | MAE | t | p (Holm) | MAE difference vs Marcel, 95% CI |
|---|---|---|---|---|
| `A1:standard` | 1.9011 | +5.71 | 1.000 | **+0.2064** [+0.1352, +0.2774] |
| `A1:centroid` | 1.9048 | +5.77 | 1.000 | **+0.2101** [+0.1383, +0.2818] |
| `A1:epsilon` | 1.8747 | +5.05 | 1.000 | **+0.1800** [+0.1110, +0.2512] |

Not a null result. Every interval excludes zero on the *wrong side*: the shipped
methods lose to a weighted three-year average by about 0.18–0.21 win shares of
MAE, a 10.6–12.2% relative degradation. The t-statistics are the one-sided
statistic for "the method is better", so +5.7 is the mirror image of a decisive
rejection in favour of the benchmark.

This reproduces TUNE almost exactly (+0.211, +0.220, +0.211 there), which is
what gives it credibility: the effect is stable across two disjoint player
samples, not a TEST accident.

---

## Q4 — matcher or anchor?

This is where the explanation lives.

| contrast | effect on MAE | 95% CI |
|---|---|---|
| **anchor** (A2 − A1) | **−0.1527** | [−0.2249, −0.0809] |
| **matcher** (methods − `league`) | **+0.0394** | [+0.0176, +0.0618] |
| interaction (matcher given A2 − given A1) | +0.0198 | [+0.0025, +0.0373] |
| — matcher within A1 | +0.0295 | [+0.0057, +0.0537] |
| — matcher within A2 | +0.0493 | [+0.0262, +0.0731] |

Three things, in decreasing order of how much they should change the project:

**The anchor is worth about four times what the matcher is, and in the opposite
direction.** Replacing "start from last season" with "start from a regressed
three-year average" buys 0.153 of MAE. Every delta source improves by a similar
amount when the anchor changes, which is the signature of an effect that has
nothing to do with similarity at all.

**Similarity weighting is not merely useless — it is harmful.** The matcher main
effect is positive with an interval clear of zero. Weighting peer deltas by PCA
distance does worse than weighting all peers equally. The natural reading is
estimation variance: a k-NN mean over 40 neighbors is a noisier estimate of the
same aging curve than a mean over the whole league, and since the similarity
structure contributes no offsetting signal, the noise is all that survives.

**A better anchor makes the matcher *more* harmful, not less.** The interaction
is positive. Once the anchor stops being the dominant error source, the matcher's
added variance becomes a larger share of what is left. So there is no version of
"fix the anchor and then similarity will start paying off" supported here.

---

## Q2 — which is best?

MCS over all ten arms, range statistic, cluster bootstrap over players, 10,000
resamples, α = 0.10.

| arm | MAE | MCS p | in set |
|---|---|---|---|
| `A2:league` — **Marcel** | 1.6947 | 1.000 | **yes** |
| `A2:epsilon` | 1.7242 | 0.004 | no |
| `A2:centroid` | 1.7496 | 0.001 | no |
| `A2:standard` | 1.7584 | 0.000 | no |
| `A2:zero` | 1.8360 | 0.000 | no |
| `A1:league` | 1.8640 | 0.000 | no |
| `A1:epsilon` | 1.8747 | 0.000 | no |
| `A1:standard` | 1.9011 | 0.000 | no |
| `A1:centroid` | 1.9048 | 0.000 | no |
| `A1:zero` | 1.9818 | 0.000 | no |

The set is a **singleton**. §8 pre-committed to the expectation that the MCS
would probably contain all three methods and that the honest answer would be
"the data cannot say" — that expectation was wrong in the direction of the
methods being more clearly separated, not less. The data can say, and it says
the benchmark.

Note the ordering: both anchors sort their five delta sources identically, and
`league` beats all three matchers within each anchor. The anchor split dominates
the table — every A2 arm beats every A1 arm.

---

## The nested-contrast tests

§8 was careful about this, because a naive MSE comparison is biased *against* the
methods: `league` is the limiting case of inverse-distance k-NN as `k` reaches
the pool size, so under the null the methods estimate the same thing with extra
noise and must look worse. Clark–West adds back the expected size of that noise.
Positive = the matcher carries genuine information.

| contrast | CW diff | t | p |
|---|---|---|---|
| A1: `league` → `standard` | −0.0193 | −0.22 | 0.586 |
| A1: `league` → `centroid` | −0.0378 | −0.44 | 0.671 |
| A1: `league` → `epsilon` | +0.0373 | +0.60 | 0.275 |
| A2: `league` → `standard` | −0.1487 | −1.59 | 0.944 |
| A2: `league` → `centroid` | −0.1207 | −1.35 | 0.912 |
| A2: `league` → `epsilon` | −0.0780 | −1.15 | 0.874 |

No contrast is positive and significant. This is the finding that closes the
escape hatch. The one defence available to the methods was "the signal is real
but swamped by estimation variance" — Clark–West is the test designed to detect
exactly that, and it detects nothing. Five of six adjusted differentials are
negative, meaning the methods' MSE is worse by *more* than the estimation-noise
allowance can explain.

---

## What the grid shape says

From TUNE (§8), MAE falls monotonically in `k` across the entire extended grid —
`standard` runs 2.3501 at `k = 3` down to 1.8974 at `k = 100` — and likewise in
`ε`. The one-standard-error rule lands at `k = 40` and `ε = 1.5`, so Q3 has a
nominal answer, but the shape matters more than the argmax:

**The methods improve monotonically as they stop being similarity methods.** `k`
→ pool size *is* the league average. So "accuracy is still rising at the top of
the grid" is the same statement as "the best available setting is the one that
discards the most similarity information." The grid was deliberately not extended
past `k = 100` because the asymptote it approaches is the `league` arm, which is
already in the design as its own cell — and that arm beats every point on the
grid.

This also explains why `epsilon` is consistently the least bad of the three: at
`ε = 1.5` it admits the most neighbors, so it is the method closest to being the
league average.

---

## Secondary endpoints

All reported regardless of direction, per §13 step 7. None of them rescues the
methods; the pattern is identical everywhere.

**MAE by horizon.** The method penalty is present at every horizon and the
anchor advantage grows with h.

| arm | h=1 | h=2 | h=3 | h=4 | h=5 |
|---|---|---|---|---|---|
| `A1:zero` | 1.716 | 2.032 | 2.201 | 2.506 | 2.610 |
| `A1:league` | 1.702 | 1.943 | 1.953 | 2.214 | 2.257 |
| `A1:standard` | 1.733 | 1.994 | 1.982 | 2.274 | 2.328 |
| `A1:centroid` | 1.743 | 1.993 | 1.985 | 2.268 | 2.336 |
| `A1:epsilon` | 1.703 | 1.965 | 1.962 | 2.243 | 2.287 |
| `A2:zero` | 1.594 | 1.867 | 2.053 | 2.228 | 2.261 |
| **`A2:league`** | **1.577** | **1.751** | **1.765** | **1.914** | **1.935** |
| `A2:standard` | 1.639 | 1.833 | 1.808 | 2.022 | 2.021 |
| `A2:centroid` | 1.632 | 1.816 | 1.807 | 2.020 | 2.025 |
| `A2:epsilon` | 1.603 | 1.788 | 1.788 | 1.967 | 1.965 |

h = 4 and h = 5 are outside the primary window and outside the eligibility
guarantee (237 and 209 players), so they are directional only.

**MSE.** Same ordering as MAE: `A2:league` 5.132 best, then `A2:epsilon` 5.343,
`A2:centroid` 5.497, `A2:standard` 5.530; all A1 arms 6.31–6.98.

**MASE** (each player's own mean |Δ`ws`| as scale; 0 pairs needed the pooled
median). `A2:league` 1.270, `A2:epsilon` 1.292, `A2:centroid` 1.324,
`A2:standard` 1.332. Every arm exceeds 1.0, i.e. every arm including the
benchmark is worse than a naive random-walk-sized step. That is a sobering
calibration on the whole exercise, not just on the methods.

**`ws_per_48`.** The one place the picture softens. Marcel 0.0418; the three
methods +0.0034 to +0.0044 worse, intervals still excluding zero, so Q1's verdict
is unchanged. But the MCS here contains **three** arms — `A2:league`,
`A2:epsilon`, `A2:zero` (p = 0.704) — so on a rate metric ε-neighborhood is not
separable from the benchmark. The anchor effect remains dominant (−0.00317
[−0.00494, −0.00147]) and the matcher effect remains positive (+0.00097
[+0.00041, +0.00153]), but the interaction's interval now includes zero. Reading:
much of `ws`'s advantage for the benchmark is about predicting *minutes*, which
a three-year average does well and a comp-based delta path does not.

**Anchor terciles.** The method penalty holds in all three terciles, and is
largest for high-anchor players.

| arm | low | mid | high |
|---|---|---|---|
| `A1:zero` | 1.463 | 2.055 | 2.909 |
| `A1:league` | 1.602 | 1.943 | 2.535 |
| `A1:epsilon` | 1.603 | 1.973 | 2.536 |
| `A1:standard` | 1.639 | 1.983 | 2.572 |
| `A1:centroid` | 1.652 | 1.986 | 2.570 |
| `A2:zero` | 1.487 | 1.916 | 2.250 |
| **`A2:league`** | **1.375** | **1.782** | **2.082** |
| `A2:epsilon` | 1.396 | 1.810 | 2.107 |
| `A2:standard` | 1.443 | 1.819 | 2.151 |
| `A2:centroid` | 1.435 | 1.822 | 2.145 |

One genuine curiosity: for low-anchor players under A1, plain persistence
(`A1:zero`, 1.463) beats every aging-curve arm including `A1:league` (1.602).
Players coming off a bad season are the ones for whom "assume no change" is hard
to improve on, and adding a league-average decline actively hurts. Not
pre-registered, so flagged as an observation rather than a result.

---

## What this means for the project

Per §12, stated plainly: **similarity-based comparison adds nothing detectable
beyond a regressed three-year average, and the forward projection is not
supportable as a predictive claim.** It is worse than that — the matcher is
measurably harmful, not merely neutral.

What survives:

- **The descriptive use case is untouched.** "Who did this player resemble at the
  same stage of their career" is a real question with a real answer, and nothing
  here bears on it. The PCA comparison engine and both dashboards remain valid as
  descriptive tools.
- **The dashboard's manual anchor override is retrospectively the most valuable
  feature in it.** §8 anticipated this: if the anchor main effect dominated, the
  override would be justified as more than a convenience. It does, and it is.
- **There is a clear, specific instruction for what to change.** Replace the
  single-season anchor with a Marcel-style regressed average as the default. That
  is a 0.153 MAE improvement available from the existing design, independent of
  everything else — and the single largest effect measured anywhere in this study.

What should not be claimed:

- Any ranking among the three matchers. None is in the MCS on `ws`.
- That a larger `k`, a wider `ε`, or a different distance metric would fix it.
  The grid already shows accuracy rising monotonically toward the no-similarity
  limit, and Clark–West already rules out a signal hidden under estimation noise.

Principal threat to all of the above, declared in §10 before any of it was run:
every number here is conditional on the player surviving three more seasons.
Correcting that needs survival modelling or inverse-probability weighting, and
remains out of scope.
