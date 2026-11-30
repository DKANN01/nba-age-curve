"""Assembling arms into predictions, and the loss machinery shared by all tests.

Kept separate from the harness so that scoring can be rerun without recomputing
matchers, and separate from the tests so that Q1, Q2, Q3 and Q4 all score the
same way.

Everything here collapses to **player-level** loss before any statistic is
taken. One career contributes up to three cutoffs that share an anchor and
largely the same comparison set, so treating cells as independent would
overstate precision badly. The player is the unit of resampling throughout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY_HORIZONS = (1, 2, 3)
OUT_DIR = Path("data/backtest")

#: Fixed so every bootstrap in the project draws the same resamples.
BOOTSTRAP_SEED = 20261119
N_BOOTSTRAP = 10_000


def load_tables(
    split: str, metric: str = "ws", out_dir: Path = OUT_DIR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    suffix = f"{split.lower()}_{metric}"
    return (
        pd.read_parquet(out_dir / f"deltas_{suffix}.parquet"),
        pd.read_parquet(out_dir / f"anchors_{suffix}.parquet"),
        pd.read_parquet(out_dir / f"actuals_{suffix}.parquet"),
    )


SETTING_COLS = ["source", "k", "epsilon", "min_support"]


def coverage(deltas: pd.DataFrame, horizons=PRIMARY_HORIZONS) -> pd.DataFrame:
    """Share of cells each setting actually produces a value for."""
    window = deltas[deltas["h"].isin(horizons)]
    return (
        window.groupby(SETTING_COLS)["cumdelta"]
        .apply(lambda s: s.notna().mean())
        .reset_index(name="coverage")
    )


def common_cells(
    deltas: pd.DataFrame, settings: pd.DataFrame, horizons=PRIMARY_HORIZONS
) -> pd.MultiIndex:
    """Cells that every one of ``settings`` produces a value for.

    Holding the cell set fixed while the setting varies is what stops a
    narrower setting from looking accurate merely for having skipped the hard
    cases.
    """
    window = deltas[deltas["h"].isin(horizons)].merge(settings[SETTING_COLS], on=SETTING_COLS)
    present = window[window["cumdelta"].notna()]
    counts = present.groupby(["PLAYER_ID", "cutoff", "h"]).size()
    return counts[counts == len(settings)].index


def assemble(
    deltas: pd.DataFrame,
    anchors: pd.DataFrame,
    actuals: pd.DataFrame,
    anchor: str,
    m: int,
) -> pd.DataFrame:
    """Join one anchor arm onto delta paths and compute per-cell loss.

    The prediction is ``base + cumdelta`` because the shipped projection is
    linear in its anchor; ``scripts/backtest/validate.py`` checks that this
    reproduces ``project_metric`` exactly rather than approximately.
    """
    base = anchors[(anchors["anchor"] == anchor) & (anchors["m"] == m)][
        ["PLAYER_ID", "cutoff", "base"]
    ]
    out = deltas.merge(base, on=["PLAYER_ID", "cutoff"], how="inner").merge(
        actuals, on=["PLAYER_ID", "cutoff", "h"], how="inner"
    )
    out["pred"] = out["base"] + out["cumdelta"]
    out["abs_err"] = (out["pred"] - out["actual"]).abs()
    out["sq_err"] = (out["pred"] - out["actual"]) ** 2
    return out


def player_loss(
    frame: pd.DataFrame,
    loss: str = "abs_err",
    horizons=PRIMARY_HORIZONS,
    cells: pd.MultiIndex | None = None,
) -> pd.Series:
    """Mean loss per player over the primary horizon window.

    Averaging within player before averaging across players also keeps a
    20-season career from dominating a 4-season one.
    """
    window = frame[frame["h"].isin(horizons)].dropna(subset=[loss, "actual"])
    if cells is not None:
        keyed = window.set_index(["PLAYER_ID", "cutoff", "h"])
        window = keyed[keyed.index.isin(cells)].reset_index()
    per_pair = window.groupby(["PLAYER_ID", "cutoff"])[loss].mean()
    return per_pair.groupby("PLAYER_ID").mean()


def cluster_bootstrap(
    values: pd.Series | pd.DataFrame,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Resample players with replacement, returning the resampled means.

    Accepts a DataFrame to bootstrap several arms on the *same* player draws,
    which is what makes a paired interval for a difference valid.
    """
    frame = values.to_frame() if isinstance(values, pd.Series) else values
    matrix = frame.to_numpy()
    rng = np.random.default_rng(seed)
    n = len(frame)
    draws = rng.integers(0, n, size=(n_resamples, n))
    return matrix[draws].mean(axis=1)


def bootstrap_interval(
    values: pd.Series, alpha: float = 0.05, **kwargs
) -> tuple[float, float, float]:
    """Point estimate and percentile interval for a player-level mean."""
    means = cluster_bootstrap(values, **kwargs).ravel()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(lo), float(hi)


def bootstrap_se(values: pd.Series, **kwargs) -> float:
    """Cluster-bootstrap standard error, used by the one-standard-error rule."""
    return float(cluster_bootstrap(values, **kwargs).ravel().std(ddof=1))
