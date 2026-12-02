"""Forecast-comparison tests: Diebold-Mariano, Clark-West, Holm, and the MCS.

All four operate on **player-level** loss, one row per player. Collapsing cells
to players before testing is what handles the dependence between a career's
cutoffs and between its overlapping horizons; across players the observations
are independent, so no HAC variance is needed and none is used.

One honest departure from the pre-registration, which named "DM with the
Harvey-Leybourne-Newbold correction". The HLN factor corrects a time-series
Diebold-Mariano statistic for the autocorrelation induced by *overlapping*
h-step-ahead forecasts. Here the overlap is already absorbed by averaging
horizons within a player before any variance is taken, so the HLN factor has
nothing left to correct and applying its formula would be cargo-culting a
time-series adjustment onto a cross-section. What survives of HLN's advice, and
is kept, is to refer the statistic to a t distribution on n-1 degrees of
freedom rather than to the normal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps


@dataclass
class TestResult:
    statistic: float
    p_value: float
    mean_diff: float
    std_error: float
    n: int

    def __str__(self) -> str:
        return (
            f"diff={self.mean_diff:+.4f} se={self.std_error:.4f} "
            f"t={self.statistic:+.3f} p={self.p_value:.4g} n={self.n}"
        )


def diebold_mariano(
    loss_a: pd.Series, loss_b: pd.Series, alternative: str = "less"
) -> TestResult:
    """Test whether ``loss_a`` differs from ``loss_b`` across players.

    ``alternative='less'`` is the one-sided test that A has *lower* loss than
    B, which is the direction Q1 asks about.
    """
    paired = pd.concat([loss_a.rename("a"), loss_b.rename("b")], axis=1).dropna()
    d = (paired["a"] - paired["b"]).to_numpy()
    n = len(d)
    if n < 2:
        raise ValueError("need at least two players to test")

    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    if se == 0:
        # Identical forecasts. No evidence of a difference, by construction.
        return TestResult(0.0, 1.0 if alternative != "two-sided" else 1.0, 0.0, 0.0, n)

    t = mean / se
    if alternative == "less":
        p = float(sps.t.cdf(t, df=n - 1))
    elif alternative == "greater":
        p = float(sps.t.sf(t, df=n - 1))
    else:
        p = float(2 * sps.t.sf(abs(t), df=n - 1))
    return TestResult(t, p, mean, se, n)


def clark_west(
    actual: pd.Series,
    pred_restricted: pd.Series,
    pred_unrestricted: pd.Series,
    player: pd.Series,
) -> TestResult:
    """Clark-West test for a nested pair, on player-level squared error.

    ``pred_restricted`` must be the *special case*: here the league-average
    delta, which is what the k-NN methods converge to as ``k`` grows to the
    pool size. Under the null that the extra flexibility adds nothing, the
    unrestricted model still estimates the same quantity with extra noise, so
    its MSE is strictly *higher* and a naive comparison is biased against it.
    Clark-West adds back the squared distance between the two forecasts, which
    is exactly the expected size of that estimation noise.

    Inputs are per-cell and share an index; ``player`` carries the player id
    for each cell, and the adjusted differential is averaged within player
    before testing. The grouping is passed in rather than inferred from the
    index, because inferring it is the kind of mistake that does not announce
    itself: cells treated as independent would simply report a standard error
    several times too small. A positive mean is evidence the unrestricted model
    carries genuine information.
    """
    frame = pd.concat(
        [
            actual.rename("y"),
            pred_restricted.rename("r"),
            pred_unrestricted.rename("u"),
            player.rename("player"),
        ],
        axis=1,
    ).dropna()

    frame["f"] = (
        (frame["y"] - frame["r"]) ** 2
        - (frame["y"] - frame["u"]) ** 2
        + (frame["r"] - frame["u"]) ** 2
    )
    d = frame.groupby("player")["f"].mean().to_numpy()
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    if se == 0:
        return TestResult(0.0, 1.0, mean, 0.0, n)
    t = mean / se
    # One-sided: the unrestricted model is better than the restricted one.
    return TestResult(t, float(sps.t.sf(t, df=n - 1)), mean, se, n)


def holm(p_values: dict[str, float], alpha: float = 0.05) -> pd.DataFrame:
    """Holm step-down correction. Returns adjusted p-values and decisions."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = [], 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, (m - i) * p)
        adjusted.append((name, p, min(running, 1.0)))
    out = pd.DataFrame(adjusted, columns=["arm", "p_raw", "p_holm"])
    out["reject"] = out["p_holm"] < alpha
    # Holm is step-down: once one test fails, every later one fails too.
    first_fail = out.index[~out["reject"]].min()
    if pd.notna(first_fail):
        out.loc[first_fail:, "reject"] = False
    return out


def model_confidence_set(
    losses: pd.DataFrame,
    alpha: float = 0.10,
    n_bootstrap: int = 10_000,
    seed: int = 20261119,
) -> pd.DataFrame:
    """Hansen-Lunde-Nason Model Confidence Set, range statistic.

    ``losses`` has one row per player and one column per arm. Returns every arm
    with its MCS p-value and whether it survives at ``alpha``.

    The point of the MCS is that it answers "which is best" while controlling
    for having searched over many candidates. A sequence of pairwise tests does
    not: with ten arms there are 45 pairs, and the best-looking one will look
    good partly by luck. The MCS instead returns the *set* that cannot be
    separated, which is often the honest answer.
    """
    frame = losses.dropna()
    names = list(frame.columns)
    matrix = frame.to_numpy()
    n = len(frame)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_bootstrap, n))
    # Same player resamples for every arm, which is what makes the pairwise
    # differences validly paired.
    boot_means = matrix[draws].mean(axis=1)  # (n_bootstrap, n_arms)
    observed = matrix.mean(axis=0)

    alive = list(range(len(names)))
    records: dict[str, float] = {}
    running_p = 0.0

    while len(alive) > 1:
        idx = np.array(alive)
        obs = observed[idx]
        boot = boot_means[:, idx]

        # Pairwise differences and their bootstrap standard deviations.
        d_obs = obs[:, None] - obs[None, :]
        d_boot = boot[:, :, None] - boot[:, None, :]
        sd = d_boot.std(axis=0, ddof=1)
        np.fill_diagonal(sd, np.inf)  # self-pairs contribute nothing

        with np.errstate(invalid="ignore", divide="ignore"):
            t_obs = np.abs(d_obs) / sd
            # Recentre: under the null of equal predictive ability the
            # bootstrap differences have mean zero.
            t_boot = np.abs(d_boot - d_obs[None, :, :]) / sd[None, :, :]

        stat = float(np.nanmax(t_obs))
        stat_boot = np.nanmax(t_boot, axis=(1, 2))
        p = float((stat_boot >= stat).mean())

        running_p = max(running_p, p)
        if p >= alpha:
            for i in alive:
                records.setdefault(names[i], running_p)
            break

        # Eliminate the worst arm: largest average standardised excess loss.
        with np.errstate(invalid="ignore", divide="ignore"):
            t_row = np.where(np.isfinite(sd), d_obs / sd, np.nan)
        score = np.nanmean(t_row, axis=1)
        worst = int(np.nanargmax(score))
        records[names[alive[worst]]] = running_p
        alive.pop(worst)

    for i in alive:
        records.setdefault(names[i], max(running_p, 1.0 if len(alive) == 1 else running_p))

    out = pd.DataFrame(
        {
            "arm": names,
            "mean_loss": observed,
            "mcs_p": [records.get(name, np.nan) for name in names],
        }
    )
    out["in_mcs"] = out["mcs_p"] >= alpha
    return out.sort_values("mean_loss").reset_index(drop=True)
