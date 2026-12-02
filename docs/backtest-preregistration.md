# Pre-registration: do the comparison methods predict?

**Status:** written before any evaluation code was run. Deviations go in the log
at the bottom.

**TEST was read on 2026-12-02. Results are in `docs/backtest-results.md`.** This
document is the protocol and is not edited to match the outcome; the only
post-TEST change permitted here is an entry in the deviation log.

**Revision 2**, 2026-11-29. Supersedes revision 1 (commit `019fa0d`). The
substantive change is that the benchmark is no longer a league-average aging
curve but a Marcel-style regressed multi-season average, and the anchor is
promoted from a nuisance constant to a treatment arm. Rationale in §14. No
prediction had been computed and TEST had not been read when this revision was
written.

**Frozen against commit:** `e65c3e0`
**Master seed:** `20261119`

---

## 1. What is being asked

1. **Does any of the three comparison methods beat a competent benchmark?**
   Not a strawman — the benchmark is the one this problem's own literature
   settled on (§5).
2. **If more than one does, which is best?** Answered as a *set* of
   statistically indistinguishable methods, not a point ranking (§8).
3. **What are the best settings for each** (`k`, `ε`, `min_support`, and the
   benchmark's shrinkage constant)?
4. **Where does any accuracy come from — the matcher or the anchor?** This is
   new in revision 2 and is the question most likely to produce an actionable
   answer (§4, §8).

Question 3 is answered **first**, on players never used for 1, 2 or 4.
Reporting a p-value from the data used to pick `k` would report the maximum
over a grid as a single pre-specified test.

---

## 2. What is actually being tested

Each method produces a path of *changes*. For player `i` with cutoff `c`, the
forecast at horizon `h` is

```
ŷ(i, c+h) = base(i, c) + Σ(j=1..h) Δ̄(j)
```

Revision 1 asserted that `base(i, c)` is the player's own observed value,
identical across all arms, contributing no error and cancelling in every paired
comparison — and concluded that the dashboard's anchor-override was out of
scope.

**That reasoning was wrong, and in an interesting way.** It is true that a
*common* anchor cancels. It does not follow that the anchor is irrelevant,
because the anchor need not be a single observed season. The shipped methods
anchor on one season, so they inherit that season's noise in full, permanently,
at every horizon. A benchmark that anchors on a regressed multi-season average
can beat all three methods without knowing anything about similarity. If that
happens, the finding is about the architecture, not the matcher.

So revision 2 factorises the forecast into its two independent parts:

| part | what it supplies | arms |
|---|---|---|
| **anchor** `base(i, c)` | the level the path departs from | 2 (§4) |
| **delta source** `Δ̄(j)` | the shape of the path | 5 (§5) |

The two are computationally independent: the matchers never see the anchor, so
all 10 arms come from the same three matcher calls per pair. The factorial is
nearly free.

---

## 3. Data and eligibility

Panel: 20,546 player-seasons, 3,816 players, 1979-80 through 2025-26. `ws` has
no missing values.

A `(player, cutoff)` pair is eligible when:

- `c ≥ 3`. Below three seasons the career centroid is too thin to be a profile.
- **Forward:** observed seasons at every one of `c+1 … c+3`.
- **Backward:** observed seasons at `c-2, c-1, c`. New in revision 2, required
  by the multi-season anchor.
- Gap seasons disqualify a pair rather than being interpolated, in both
  directions.
- `match_*` does not raise `TargetNotComparable`.

The backward requirement is imposed on *every* arm, including the
single-season-anchor arms that do not need it. Letting the one-season arms run
on a larger sample would confound the anchor comparison with a sample
difference. Identical cells for every arm is the point.

Measured eligibility:

| rule | pairs | players |
|---|---|---|
| forward h=3 only (revision 1) | 7,566 | 1,418 |
| **forward h=3 + backward (revision 2)** | **7,138** | **1,335** |

The backward rule is cheap because `c ≥ 3` already implies the career is three
years old; it only bites on players with a gap just behind the cutoff or a
left-censored start. For reference, under forward-only rules: h=1 gives 11,406
pairs / 2,002 players, h=5 gives 4,892 / 1,057.

Careers are short — median 4 seasons, p75 = 10 — so eligibility is the binding
constraint, not compute.

### Sampling and splits

**The unit of clustering is the player, not the player-season.** A single long
career offers up to 18 eligible cutoffs sharing an anchor, a career and largely
the same comparison set. Treating those as independent would overstate
precision badly. Every standard error, test and bootstrap below resamples
**players**.

The split was drawn once under the master seed from the 1,418 players eligible
under revision 1's rules, and is **committed to version control** at
`data/backtest/splits.parquet`. Revision 2's backward rule narrows it:

| split | rev 1 players | rev 2 players | rev 2 pairs | use |
|---|---|---|---|---|
| **TUNE** | 600 | 562 | 3,053 | Q3 grid. Read freely. |
| **TEST** | 300 | 280 | 1,445 | Q1, Q2, Q4. Read **once**, at the end. |
| RESERVE | 518 | 493 | 2,640 | held back; not touched |

The assignment is **reused verbatim**, never redrawn. A tightened rule may
shrink a split but must not move a player between splits: a redraw made after
anything has been learned from the data is no longer independent of it. The
builder enforces this, and refuses to run if a newly eligible player has no
committed assignment. Verified after the rebuild: 0 players changed split, 83
dropped.

Within each sampled player, **up to 3 cutoffs** are drawn uniformly without
replacement, giving 1,486 TUNE and 722 TEST rows. Extra cutoffs buy precision
cheaply but are never counted as independent observations.

TEST is not to be loaded until the tuning grid is finalised and committed.

The gap rule costs more than career length alone suggests, because career year
counts from the true debut and a missed season leaves a real hole. Counting
only career length would claim 9,371 pairs at h=3; requiring genuine
consecutiveness removes 19%, and the loss grows with horizon (26% at h=5). The
h=5 secondary endpoint therefore rests on a thinner and healthier subset of
careers — a selection effect to note when reporting it, not to correct away.

---

## 4. Anchor arms

**A1 — single season.** `base = y(i, c)`. What all three methods ship with.

**A2 — regressed weighted average (Marcel-style).**

```
base = (5·y(i,c) + 4·y(i,c-1) + 3·y(i,c-2) + m·μ(c)) / (12 + m)
```

`μ(c)` is the mean of the metric across all player-seasons at career year `c`,
**excluding player `i`**. `m` is a shrinkage constant in season-equivalents,
tuned on TUNE over `{0, 1, 2, 4, 8}`; `m = 0` is a pure weighted average with no
regression to the mean and is retained as an informative setting.

The 5/4/3 weights are taken from Marcel unchanged rather than tuned, so that A2
is a fixed pre-specified benchmark and not a third thing being optimised. The
one free parameter is `m`.

Minutes-dependent shrinkage — scaling `m` by playing time, as Marcel does with
plate appearances — is **not** in the primary specification. It is reported as a
sensitivity analysis only, because it adds a second free parameter to what is
supposed to be a fixed benchmark.

Note that A2 is not strictly a generalisation of A1: with fixed weights, A1 is
not a special case of A2 for any `m`. Anchor contrasts are therefore treated as
non-nested (§8).

---

## 5. Delta-source arms

Three under test, all from `nba_age_curve.similarity`:

- **standard** — career averages over the window, PCA refit per query.
- **centroid** — global season-level PCA, player centroids.
- **epsilon** — same centroids, fixed radius.

Two reference sources, built with the same delta-accumulation machinery:

- **zero** — all deltas zero. The path is flat.
- **league** — unweighted league-mean change at each career year, over all
  players with that transition, **excluding the target**. This is the three
  methods with their weights spread uniformly over the whole pool.

### The named cells

| | zero | league | standard / centroid / epsilon |
|---|---|---|---|
| **A1** single season | persistence | revision 1's null | **the three methods as shipped** |
| **A2** regressed average | regressed average, no aging | **Marcel — primary benchmark** | methods with a better anchor |

**Marcel (A2 × league) is the primary benchmark.** The reason is empirical, not
aesthetic: this problem is the basketball analogue of baseball player
projection, where nearest-neighbour comparable systems — PECOTA (Silver, 2003)
being the direct ancestor of what is implemented here — repeatedly failed to
clearly beat Marcel, a deliberately crude 3-year regressed average. A system
that cannot beat it has not demonstrated anything. Revision 1's null (A1 ×
league) is retained as a secondary reference, because beating it is a strictly
weaker claim.

Target exclusion is verified for the matchers at `similarity.py:138` and
`similarity.py:238`, and must be implemented for `league` and for `μ(c)`.

---

## 6. Outcome measures

**Primary endpoint.** Mean absolute error on `ws`, averaged over h ∈ {1,2,3}.
One metric, one horizon window, fixed in advance.

**Secondary, no accept/reject role.** MAE at each h = 1…5 separately; mean
squared error on the same (also required by §8's nested tests); the primary
endpoint recomputed on `ws_per_48`; MASE.

`ws` is primary despite scaling with minutes played, because it is the
dashboard's default and the quantity a reader acts on. That scaling means MAE is
mechanically larger for stars, so a raw MAE partly reports who is in the sample.
Two guards: `ws_per_48` as a secondary, and **MASE** (Hyndman & Koehler, 2006)
scaled by each player's own mean `|Δy|` over observed consecutive seasons at or
before `c` — at least two such deltas always exist given §3's backward rule.
Where that denominator is zero, the pooled median is substituted and the
substitution counted.

Results are additionally reported **stratified by anchor tercile**, since
whether these methods help stars or journeymen more is a question a reader will
have and it costs nothing to answer.

---

## 7. Common support

Score only those `(player, cutoff, h)` cells where **all ten arms** produce a
value, where the ten arms are those at the **settings chosen in Q3** — not
across the whole tuning grid. This matters a great deal: at `ε = 0.3` the median
pair has *no* neighbors at all, so intersecting over every grid point would
annihilate the sample. Common support is applied once, after tuning, at the
chosen settings.

This matters more than it looks. ε-neighborhood returns nothing when the radius
is empty, and every method truncates its path once too few comparison players
remain. Those abstentions are not random — they concentrate on unusual players
and late-career seasons, which are the hard cases. Without a common-support
rule, a method that quietly declines the hard cases posts a better MAE for
having attempted less.

Report the **attempt rate** of each arm: the fraction of eligible cells it would
have scored before intersection. An arm that wins on common support while
attempting far fewer cells has bought its accuracy with coverage, and the
write-up must say so.

---

## 8. Hypotheses and tests

All tests operate on **player-level mean loss**: collapse each player's cells to
one number, then test across TEST players. The unit of clustering is the player
throughout — one career supplies up to 18 cutoffs sharing an anchor, a career
and largely the same comparison set.

### Q1 — does any method beat the benchmark?

> H₀: E[loss(method)] ≥ E[loss(Marcel)]   H₁: E[loss(method)] < E[loss(Marcel)]

**Diebold–Mariano (1995)** on the per-player loss differential, with the
**Harvey–Leybourne–Newbold (1997)** small-sample correction, variance clustered
on player. One-sided. Three tests (the three A1 method arms, as shipped),
**Holm-corrected** at family-wise α = 0.05.

Reported alongside, and the number actually quoted: the MAE difference with a
**cluster bootstrap over players**, 10,000 resamples, percentile interval.

### The nested-contrast problem

Any contrast that changes **only the delta source** is nested: inverse-distance
k-NN converges to the league mean as `k` grows to the pool size, so `league` is
the limiting case of `standard`, `centroid` and `epsilon`. Under the null that
similarity carries no signal, the methods still estimate the same quantity with
extra noise, so their expected loss is strictly *higher*. A naive DM test is
therefore **biased against the methods** and cannot distinguish "no signal" from
"signal swamped by estimation variance."

For every delta-source contrast, the **Clark–West (2007)** adjustment is
reported. CW is derived for squared-error loss, so these specific contrasts are
reported on MSE in addition to the primary MAE. Where DM-on-MAE and CW-on-MSE
disagree, both are reported and the disagreement is the finding.

Anchor contrasts (A1 vs A2) are non-nested under §4's fixed weights and need no
adjustment.

### Q2 — which method is best?

**Hansen, Lunde & Nason (2011) Model Confidence Set** over all ten arms, range
statistic, cluster bootstrap over players, 10,000 resamples, α = 0.10. MCS
returns the set of arms that cannot be distinguished as best while controlling
for having searched over many — which is exactly the data-snooping problem a
sequence of pairwise tests creates.

Pre-committed expectation: with ~280 clusters and three variants of one
underlying idea, the MCS very likely contains all three methods. If so, the
answer to "which is best" is **"the data cannot say"**, stated plainly, rather
than a ranking read off decimal places. A point ranking will not be reported
outside the MCS.

### Q4 — matcher or anchor?

Two pre-specified marginal contrasts on player-level loss, each with a cluster
bootstrap interval:

- **anchor main effect** — mean loss over A2 arms minus over A1 arms.
- **matcher main effect** — mean loss over {standard, centroid, epsilon} minus
  over {league}.
- **interaction** — whether the matcher effect differs by anchor, i.e. whether a
  better anchor makes similarity more or less useful.

If the anchor main effect dominates the matcher main effect, the recommendation
is architectural: change what the projection departs from, not how it finds
comps. That would also retrospectively justify the dashboard's manual-override
feature as more than a convenience.

### Q3 — best settings

Grid on TUNE only. `k ∈ {3,5,8,10,15,25,40,60,100}` for the two k-NN methods;
`ε ∈ {0.3,0.5,0.75,1.0,1.5,2.0,3.0}` for the radius method;
`min_support ∈ {1,2,3}` for all three; `m ∈ {0,1,2,4,8}` for A2. Select by
primary-endpoint MAE.

The `k` and `ε` grids were extended past their pre-registered tops of 15 and
1.5 because accuracy was still improving at the boundary, so the original grid
could not locate an optimum (deviation logged). Large `k` is not a throwaway:
as `k` approaches the pool size the method converges on the league average, so
*where the curve flattens measures how much the similarity structure
contributes*. The grid is not extended further than 100, because the asymptote
it is approaching is the `league` arm, which is already in the design as its
own cell.

**`min_support` is not chosen by MAE**, because MAE cannot see it.
`min_support` only truncates the path; it never reweights a step. So on any
cell that two settings both answer, they answer *identically* — and holding the
cell set fixed, which is what makes the accuracy comparison fair, removes every
cell where it could have mattered. Measured differences are exactly zero to six
decimal places. It is a coverage knob, and is set to the strongest evidence
requirement that still clears the coverage floor.

**`m` gets no tie-break.** It belongs to the benchmark the methods are being
asked to beat, so any rule nudging it away from its best setting hands the
methods an advantage they did not earn. The one-standard-error rule guards
against overfitting a claim; no claim is being made on the benchmark's behalf.
The benchmark is simply given its strongest configuration.

**Coverage gate.** Settings differ enormously in how often they answer at all —
measured on TUNE, coverage of primary-endpoint cells runs from 1.4%
(`ε = 0.3, min_support = 3`) to 100% (`k = 15, min_support = 1`). Selecting on
raw MAE would therefore reward settings that decline the hard cases, which is
the §7 problem reappearing inside the tuning step. So:

- A setting is **selectable** only if it produces a value for **≥ 80%** of
  primary-endpoint cells. This disqualifies a setting for refusing to answer,
  which is the honest ground, rather than for a flattering MAE computed on an
  easy subsample.
- Among a method's selectable settings, MAE is computed on the **intersection**
  of cells all of them attempt, so coverage is held fixed while the setting
  varies.

The 80% threshold was chosen after inspecting TUNE coverage, which is what TUNE
is for, and before computing any loss.

**What is tuned against what.** `k` and `min_support` are tuned on the **A1**
arm — the shipped configuration — and the chosen values are then applied
unchanged to the A2 arms. Holding matcher settings constant across anchor arms
is required for §8's Q4 to mean anything: tuning them separately per anchor
would confound the anchor main effect with a different `k`. The shrinkage
constant `m` is tuned on the **Marcel** arm (A2 × `league`), since it belongs to
the benchmark rather than to any method.

Ties are broken by the **one-standard-error rule**: among settings within one
cluster-bootstrap standard error of the best, take the most conservative —
smaller `k`, smaller `ε`, these being the weaker claim about how far the pool
can be smoothed. This is the standard guard against selecting a grid maximum
that is mostly noise.

### Settings chosen on TUNE

Committed to `data/backtest/settings.json`. TEST has not been read.

| arm | setting | TUNE MAE | best on grid |
|---|---|---|---|
| standard | `k=40, min_support=3` | 1.9169 | 1.8974 at `k=100` |
| centroid | `k=40, min_support=3` | 1.9181 | 1.8976 at `k=100` |
| epsilon | `ε=1.5, min_support=3` | 1.8851 | 1.8718 at `ε=3.0` |
| Marcel | `m=4` | 1.7032 | 1.7032 |

For all three methods MAE falls monotonically in `k` or `ε` across the whole
extended grid — standard runs 2.3501 at `k=3` down to 1.8974 at `k=100` — and
the one-standard-error rule lands at an interior value in each case, so Q3 has
an answer despite the raw optimum sitting at the boundary.

---

## 9. Power

With ~280 clusters a paired test detects roughly **0.17 SD** at 80% power,
α = 0.05 two-sided — essentially unchanged from the 300 clusters of revision 1.

If the true edge is smaller, the correct outcome is an interval containing zero.
That is a result, not a failure. Pre-committed interpretation: an interval that
excludes zero but whose upper bound is under **0.1 win shares** of MAE
improvement is statistically detectable and practically negligible, and will be
described that way.

The nested-contrast bias of §8 means a null result against `league` arms is
weak evidence of no signal. A null result against **Marcel** does not have that
problem in the anchor dimension and is the more interpretable failure.

---

## 10. Survivorship, declared as the estimand

§3 requires observed seasons at `c+1 … c+3`. This **conditions on surviving
three more years**, and it is not a technicality: it is the known central defect
of delta-method aging curves. Players who decline get cut and never produce a
`c+1` row, so the surviving sample systematically understates decline.

The gap-rule finding is a symptom — 19% of pairs dropped at h=3, 26% at h=5,
leaving a healthier subset each time.

The estimand is therefore **accuracy conditional on playing three more
seasons**, which is *not* what the dashboard implicitly promises when it draws a
projection for a player who may be out of the league. This is reported under
that label wherever results appear. Correcting it properly means modelling
survival and inverse-probability-weighting, or jointly forecasting availability
— a larger project, explicitly out of scope, and named as the main threat to
external validity.

---

## 11. Known leakage, declared rather than fixed

**The estimand is retrospective, not prospective.** Two distinct problems:

1. The comparison pool contains players whose careers were in progress at the
   simulated forecast date. Projecting 1998 from a pool including careers
   finishing in 2024 is not something a 1998 analyst could have done.
2. The global season-level PCA (`fit_season_pca` over all 20,546 rows) is fit on
   the entire panel, including the test player's own post-cutoff seasons.

Problem 2 is asymmetric and is a genuine confound: `match_standard_knn` refits
PCA on the window's career averages only (`similarity.py:169`), whereas
`match_centroid_knn` and `match_epsilon` read the globally-fit space
(`similarity.py:190`). **Standard k-NN is less leaky than the other two**, so
any Q2 result favouring centroid or ε is partly an artifact of peeking. Stated
wherever Q2 is reported.

Because §8 answers Q2 with a confidence set rather than a ranking, this
asymmetry is less damaging than it would be to a "centroid wins" headline — but
it is the reason no ranking is reported outside the MCS.

Genuine prospectivity means restricting each forecast to careers complete as of
that date, which collapses the early-year pool to uselessness. Rolling-origin
evaluation (Tashman, 2000) is the standard tool and is noted as the right next
step, not adopted here.

---

## 12. What would falsify the project's premise

Stated now so it cannot be renegotiated later. If no method's bootstrap interval
for MAE improvement over **Marcel** excludes zero at the primary endpoint, the
conclusion is that similarity-based comparison adds nothing detectable beyond a
regressed 3-year average at this sample size.

The dashboards remain useful as descriptive tools — "who did this player
resemble" is a real question with a real answer — but the forward projection
would not be supportable as a predictive claim, and the write-up would say so
plainly.

The sharpest possible adverse outcome is specifically anticipated: **Marcel
beats all three shipped methods, and the Q4 anchor main effect is large while
the matcher main effect is near zero.** That would mean the projection's error
is dominated by anchoring on one noisy season. It is a publishable finding and a
clear instruction for what to change.

---

## 13. Analysis order

1. Rebuild the eligible-pair frame under §3's backward rule, **preserving the
   committed player→split assignment** rather than redrawing it.
2. Build the prediction harness: three matchers per pair, 10 arms assembled from
   the cached deltas.
3. Run the Q3 grid on TUNE. Commit the chosen settings.
4. Compute predictions for all arms on TEST under those settings.
5. Apply common support; record attempt rates.
6. Run Q1, then Q4, then Q2.
7. Write up, including every secondary endpoint regardless of direction.

Steps 4–6 are run exactly once.

---

## 14. Why revision 2 exists

Revision 1 would have produced a defensible but uninformative result. Three
specific defects, found by asking what the established approach to this problem
is rather than by inspecting the code:

1. **The benchmark was too weak.** Persistence and a league-average aging curve
   are both weaker than the standard benchmark in the field this method comes
   from. Beating them is a low bar, and clearing a low bar would have been
   reported as a success.
2. **The nesting was unhandled.** `league` is the limiting case of the k-NN
   methods, which makes the naive paired test biased against them. Revision 1
   would have reported a conservative null as though it were neutral evidence.
3. **The anchor was declared out of scope on a faulty argument.** A common
   anchor cancels; that does not make the choice of anchor irrelevant. The
   single-season anchor is plausibly the dominant error source, and revision 1
   had no way to see it.

Revision 2 also replaces ad-hoc Wilcoxon/Friedman testing with the standard
forecast-comparison toolkit (DM/HLN, Clark–West, MCS), which handles
multiplicity and nesting properly instead of approximately.

---

## 15. Deviation log

Any departure from the above is recorded here with a date and a reason, before
the affected result is reported.

| date | deviation | reason |
|---|---|---|
| 2026-11-29 | §3 eligibility counts corrected: h=1 13,473→11,406 pairs, h=3 9,371→7,566, h=5 6,190→4,892. Reserve 786→518. | The original table came from a scratch probe that derived pair counts from career length, which assumes seasons are contiguous. They are not: career year counts from the true debut, so a missed season leaves a gap, and §3's own gap rule disqualifies pairs spanning one. The implemented builder enforces that rule; the table did not. No design parameter changed, and the correction preceded any prediction. |
| 2026-11-30 | `k` grid extended from top 15 to top 100; `ε` grid from 1.5 to 3.0. | The pre-registered grids put their optimum at the boundary — MAE was still falling at `k=15` and `ε=1.5` — so they could not answer Q3 at all, and reporting `k=15` as "optimal" would have been an artifact of where the grid stopped. Extended on TUNE only, before TEST was read. Not extended beyond 100 because the asymptote being approached is the `league` arm, already in the design as its own cell. |
| 2026-11-30 | `min_support` removed from MAE-based selection; set instead to the largest value clearing the coverage floor. | `min_support` only truncates the path, never reweights a step, so two settings that both answer a cell answer it identically. Fixing the cell set — required for a fair accuracy comparison — deletes every cell where it could matter, and the measured MAE differences are exactly zero to six decimals. Selecting it by MAE was therefore selecting on noise-free ties, i.e. arbitrary. |
| 2026-11-30 | One-standard-error tie-break removed for `m`; the benchmark takes its MAE-minimising setting. | The original rule called "larger `m`" conservative, and on the first run it duly selected `m=8` (MAE 1.7400) over the optimum `m=4` (1.7032). But `m` parameterises the benchmark the methods must beat, so weakening it inflates the methods' apparent edge — the opposite of conservative. The one-standard-error rule exists to avoid overfitting a claim, and no claim is being made on the benchmark's behalf. |
| 2026-11-30 | §8 Q3 extended with a coverage gate (selectable settings must attempt ≥80% of primary-endpoint cells; MAE compared on the intersection of selectable settings), and with an explicit statement that `k`/`min_support` are tuned on A1 and reused for A2 while `m` is tuned on the Marcel arm. | Revision 2 said only "select by primary-endpoint MAE", which is underspecified in a way that would have mattered. TUNE coverage runs from 1.4% to 100% across the grid, so raw-MAE selection would have rewarded settings for declining hard cases — the §7 problem recurring inside tuning. Separately, tuning matcher settings independently per anchor arm would have confounded Q4's anchor main effect with a different `k`. The 80% threshold was set after inspecting TUNE coverage, which is TUNE's purpose, and before any loss was computed. |
| 2026-11-29 | §7 clarified: common support is taken over the ten arms *at the Q3-chosen settings*, not over every point of the tuning grid. | A clarification of an ambiguity, not a design change — the analysis order in §13 already implied it. Flagged because the two readings differ enormously: measured on TUNE, `ε = 0.3` leaves the median pair with zero neighbors, so intersecting across the whole grid would have left almost nothing to score. Recorded before any scoring was run. |
| 2026-12-02 | `report.py` was invoked three times on TEST rather than once, with `--force` on the second and third. | §13 allows steps 4–6 one run, and the guard in `report.py` did its job by refusing the repeats until overridden. The repeats were for paging and logging console output, not for changing anything: no code, settings file, or input table was modified between them, and every fixed-seed bootstrap in the pipeline makes the output deterministic — the three runs produced byte-identical results (`results_test_ws.json` md5 `bddbe652…`). Recorded because "the numbers came out the same" is only verifiable if the reruns are disclosed. A second harness run on TEST was also needed for the `ws_per_48` secondary, which §6 requires and which reuses the `ws`-tuned settings unchanged rather than retuning. |
| 2026-12-02 | §8's "DM with the Harvey–Leybourne–Newbold correction" is implemented as DM referred to a t distribution on n−1 degrees of freedom, *without* the HLN variance factor. | The HLN factor corrects a time-series DM statistic for the autocorrelation that overlapping h-step-ahead forecasts induce in the loss differential. Here the overlap is removed before any variance is taken: §6 averages horizons within a cutoff and cutoffs within a player, so the tested series has one independent observation per player and the factor has nothing left to correct. Applying its formula anyway would transplant a time-series adjustment onto a cross-section, and since the factor is below 1 for h>1 it would *shrink* the statistic — loosening the test on the methods' behalf, which is the wrong direction to err. What is kept is HLN's other recommendation, the t reference distribution, which matters at these sample sizes. Decided while implementing `scripts/backtest/stats.py`, before TEST was read. |
| 2026-12-02 | **Post-hoc, not pre-registered:** a prevalence-balanced loss (`scripts/backtest/balanced.py`), added after the primary result was known and run on TEST a second time. Reported as exploratory, never as a test of §8. | Motivated by a fair objection to the primary endpoint: plain MAE is dominated by the quiet majority of player-seasons, on which "regress to the mean and stop" is near-optimal by construction, so Marcel's win is partly a statement about the mixture being scored rather than about similarity carrying no signal. This is the base-rate problem that makes raw accuracy useless for a screening test, and the standard fix is to change the loss — weight each outcome stratum by the inverse of its prevalence, as balanced accuracy does. Cells are cut into five bands by realised change at the 10/30/70/90th percentiles; the cut points were frozen on TUNE before TEST was scored, and the bands depend only on the outcome, so the comparison stays paired and the bands are identical across arms. This cannot be confirmatory, because the endpoint was chosen after seeing that the pre-registered one went against the methods. It is recorded because it was run — and because it also goes against the methods, more strongly than the pre-registered endpoint did. |
| 2026-11-29 | **Revision 2**, a substantive redesign: Marcel replaces the league-average aging curve as primary benchmark; the anchor becomes a treatment arm giving a 2×5 factorial; DM/HLN + Clark–West + MCS replace Wilcoxon/Friedman; MASE and anchor-tercile strata added; survivorship promoted to its own section as the declared estimand. | Reasons in §14. Legitimate because TEST had not been read and no prediction existed — which is what pre-registering bought. Cost: the backward eligibility rule drops TEST from 300 to 280 players (7,566→7,138 pairs overall), with power effectively unchanged at ~0.17 SD. The player→split assignment from `e65c3e0` is preserved; only pair eligibility tightened, so no reassignment could be informed by anything learned since. |
