"""Compute predictions for all ten arms over a list of (player, cutoff) pairs.

Step 2 of ``docs/backtest-preregistration.md``. Emits three tables and scores
nothing -- separating prediction from scoring means the tests can be rerun
without paying for the matchers again.

The design turns on one fact about the shipped projection: it is *linear in the
anchor*. ``project_metric`` accumulates peer deltas onto a running total that
starts at the anchor, so calling it with ``anchor=0.0`` returns the cumulative
delta path by itself, and any anchor can be added back afterwards. That is what
makes the 2x5 factorial cheap, and it means the harness exercises the real
library code rather than a reimplementation of it that could silently drift.

Two further economies, both exact rather than approximate:

* A k-NN query at ``k=15`` contains the answers for every smaller ``k`` as a
  prefix, because neighbors come back sorted by distance. One call per method
  per pair covers the whole ``k`` grid.
* An epsilon query at the widest radius contains every narrower one as a
  distance filter.

So each pair costs three matcher calls regardless of grid size.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nba_age_curve.data import load_player_seasons
from nba_age_curve.pca import attach_scores, fit_season_pca
from nba_age_curve.projection import project_metric
from nba_age_curve.similarity import (
    NeighborMatch,
    TargetNotComparable,
    match_centroid_knn,
    match_epsilon,
    match_standard_knn,
)

METRIC = "ws"

HORIZONS = (1, 2, 3, 4, 5)

#: Extended past the pre-registered top of 15 because accuracy was still
#: improving at the boundary, so the original grid could not locate an optimum
#: at all -- see the deviation log. Large k is not a throwaway: as k approaches
#: the pool size the method converges on the league average, so where the curve
#: flattens is itself the measurement of how much the similarity structure is
#: contributing.
K_GRID = (3, 5, 8, 10, 15, 25, 40, 60, 100)
EPS_GRID = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MIN_SUPPORT_GRID = (1, 2, 3)

#: Shrinkage constants for the Marcel anchor, in season-equivalents.
M_GRID = (0, 1, 2, 4, 8)

#: Marcel's weights on seasons c, c-1, c-2. Fixed, never tuned -- the point of
#: a benchmark is that it is not also being optimised.
MARCEL_WEIGHTS = (5.0, 4.0, 3.0)

STANDARD, CENTROID, EPSILON = "standard", "centroid", "epsilon"
LEAGUE, ZERO = "league", "zero"

OUT_DIR = Path("data/backtest")


def load_frame() -> pd.DataFrame:
    """The panel with global season-level PC scores attached, as the app does."""
    df = load_player_seasons()
    return attach_scores(df, fit_season_pca(df))


# --------------------------------------------------------------------------
# Leave-one-out league quantities
# --------------------------------------------------------------------------


def league_tables(df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-career-year sums and counts of levels and of year-over-year deltas.

    Returned as totals rather than means so a single player can be subtracted
    out. Leaving the target in would leak the answer directly: the league mean
    change at career year ``c+j`` would include the target's own change at
    ``c+j``, which is the very thing being predicted.
    """
    hist = df[["PLAYER_ID", "Season_No", metric]].sort_values(
        ["PLAYER_ID", "Season_No"]
    )
    levels = (
        hist.groupby("Season_No")[metric].agg(["sum", "count"]).add_prefix("level_")
    )

    grouped = hist.groupby("PLAYER_ID")
    hist = hist.assign(
        prev_value=grouped[metric].shift(1),
        prev_season=grouped["Season_No"].shift(1),
    )
    consecutive = hist["prev_season"] == hist["Season_No"] - 1
    steps = hist[consecutive].copy()
    steps["delta"] = steps[metric] - steps["prev_value"]
    deltas = (
        steps.groupby("Season_No")["delta"].agg(["sum", "count"]).add_prefix("delta_")
    )
    return levels, steps.set_index(["PLAYER_ID", "Season_No"])["delta"], deltas


def _loo_mean(total: float, count: int, own: float | None) -> float:
    """Mean with one observation removed, or the plain mean if it is absent."""
    if own is None or pd.isna(own):
        return total / count if count else np.nan
    if count <= 1:
        return np.nan
    return (total - own) / (count - 1)


# --------------------------------------------------------------------------
# Anchors
# --------------------------------------------------------------------------


def anchor_rows(
    history: pd.Series, cutoff: int, levels: pd.DataFrame, metric: str
) -> list[dict]:
    """Both anchor arms for one pair: single-season, and Marcel at each ``m``.

    ``history`` maps Season_No to the metric for this player alone.
    """
    y = [history.get(cutoff - lag) for lag in range(len(MARCEL_WEIGHTS))]
    if any(v is None or pd.isna(v) for v in y):
        # §3's backward rule should make this unreachable; if it fires, the
        # sample and the harness disagree about eligibility.
        raise ValueError(f"missing lookback seasons at cutoff {cutoff}")

    weighted = float(np.dot(MARCEL_WEIGHTS, y))
    denom = float(sum(MARCEL_WEIGHTS))

    row = levels.loc[cutoff]
    mu = _loo_mean(row["level_sum"], int(row["level_count"]), y[0])

    out = [{"anchor": "A1", "m": -1, "base": float(y[0])}]
    for m in M_GRID:
        out.append(
            {
                "anchor": "A2",
                "m": m,
                "base": (weighted + m * mu) / (denom + m),
            }
        )
    return out


# --------------------------------------------------------------------------
# Delta paths
# --------------------------------------------------------------------------


def _truncate(match: NeighborMatch, k: int | None, eps: float | None) -> NeighborMatch:
    """A narrower view of an already-computed match.

    Exact, not approximate: ``_knn_query`` returns neighbors sorted by distance,
    so the first ``k`` of a wider query are precisely the ``k`` nearest.
    """
    nb = match.neighbors
    if k is not None:
        nb = nb.head(k)
    if eps is not None:
        nb = nb[nb["distance"] <= eps]
    return NeighborMatch(
        match.method, match.target_id, match.n_seasons, nb, match.pool_size
    )


def delta_rows(
    df: pd.DataFrame, match: NeighborMatch, cutoff: int, source: str, metric: str
) -> list[dict]:
    """Cumulative peer-delta path for every grid setting of one delta source."""
    settings: list[tuple[int | None, float | None]]
    if source == EPSILON:
        settings = [(None, e) for e in EPS_GRID]
    else:
        settings = [(k, None) for k in K_GRID]

    rows = []
    for k, eps in settings:
        view = _truncate(match, k, eps)
        for min_support in MIN_SUPPORT_GRID:
            projection = project_metric(
                df, view, metric, cutoff=cutoff,
                min_support=min_support, anchor=0.0,
            )
            by_h = {
                s - cutoff: (v, n)
                for s, v, n in zip(
                    projection.seasons, projection.values, projection.neighbors_used
                )
            }
            for h in HORIZONS:
                value, support = by_h.get(h, (np.nan, 0))
                rows.append(
                    {
                        "source": source,
                        "k": k if k is not None else -1,
                        "epsilon": eps if eps is not None else -1.0,
                        "min_support": min_support,
                        "h": h,
                        "cumdelta": value,
                        "support": support,
                        "n_neighbors": len(view),
                    }
                )
    return rows


def reference_delta_rows(
    cutoff: int,
    own_deltas: pd.Series,
    delta_totals: pd.DataFrame,
) -> list[dict]:
    """The ``zero`` and ``league`` delta paths, both leave-one-out by target."""
    rows = [
        {
            "source": ZERO, "k": -1, "epsilon": -1.0, "min_support": -1,
            "h": h, "cumdelta": 0.0, "support": -1, "n_neighbors": -1,
        }
        for h in HORIZONS
    ]

    running = 0.0
    for h in HORIZONS:
        season = cutoff + h
        if season not in delta_totals.index:
            running = np.nan
        else:
            row = delta_totals.loc[season]
            running += _loo_mean(
                row["delta_sum"], int(row["delta_count"]), own_deltas.get(season)
            )
        rows.append(
            {
                "source": LEAGUE, "k": -1, "epsilon": -1.0, "min_support": -1,
                "h": h, "cumdelta": running, "support": -1, "n_neighbors": -1,
            }
        )
    return rows


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def run(
    df: pd.DataFrame, pairs: pd.DataFrame, metric: str = METRIC
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    levels, own_delta_lookup, delta_totals = league_tables(df, metric)
    histories = {
        pid: g.set_index("Season_No")[metric]
        for pid, g in df[["PLAYER_ID", "Season_No", metric]].groupby("PLAYER_ID")
    }
    # Indexed by player once, rather than re-scanning the MultiIndex per pair.
    own_deltas = {
        pid: g.droplevel(0) for pid, g in own_delta_lookup.groupby(level=0)
    }
    no_deltas = pd.Series(dtype=float)

    delta_out, anchor_out, actual_out = [], [], []
    skipped = []
    started = time.perf_counter()

    for i, pair in enumerate(pairs.itertuples(), start=1):
        pid, cutoff = pair.PLAYER_ID, int(pair.cutoff)
        history = histories[pid]

        try:
            matches = {
                STANDARD: match_standard_knn(df, pid, cutoff, k=max(K_GRID)),
                CENTROID: match_centroid_knn(df, pid, cutoff, k=max(K_GRID)),
                EPSILON: match_epsilon(df, pid, cutoff, epsilon=max(EPS_GRID)),
            }
        except TargetNotComparable as exc:
            skipped.append({"PLAYER_ID": pid, "cutoff": cutoff, "reason": str(exc)})
            continue

        for source, match in matches.items():
            for row in delta_rows(df, match, cutoff, source, metric):
                delta_out.append({"PLAYER_ID": pid, "cutoff": cutoff, **row})

        own = own_deltas.get(pid, no_deltas)
        for row in reference_delta_rows(cutoff, own, delta_totals):
            delta_out.append({"PLAYER_ID": pid, "cutoff": cutoff, **row})

        for row in anchor_rows(history, cutoff, levels, metric):
            anchor_out.append({"PLAYER_ID": pid, "cutoff": cutoff, **row})

        for h in HORIZONS:
            value = history.get(cutoff + h)
            actual_out.append(
                {
                    "PLAYER_ID": pid, "cutoff": cutoff, "h": h,
                    "actual": np.nan if value is None else float(value),
                }
            )

        if i % 200 == 0:
            rate = i / (time.perf_counter() - started)
            print(f"  {i}/{len(pairs)} pairs  {rate:.1f}/s", flush=True)

    if skipped:
        print(f"skipped {len(skipped)} pairs as not comparable")
    return (
        pd.DataFrame(delta_out),
        pd.DataFrame(anchor_out),
        pd.DataFrame(actual_out),
    )


def validate_linearity(df: pd.DataFrame, pairs: pd.DataFrame, metric: str) -> None:
    """Confirm the anchor really is additive, which the whole design assumes.

    If ``project_metric`` were ever changed so the anchor entered non-linearly,
    assembling arms as ``base + cumdelta`` would quietly become wrong while
    still producing plausible numbers. Worth an explicit check.
    """
    worst = 0.0
    for pair in pairs.head(25).itertuples():
        pid, cutoff = pair.PLAYER_ID, int(pair.cutoff)
        match = match_centroid_knn(df, pid, cutoff, k=10)
        zero = project_metric(df, match, metric, cutoff=cutoff, anchor=0.0)
        for base in (0.0, 3.5, -2.0, 11.0):
            shifted = project_metric(
                df, match, metric, cutoff=cutoff, anchor=base
            )
            if not zero.values:
                continue
            gap = max(
                abs((z + base) - s)
                for z, s in zip(zero.values, shifted.values)
            )
            worst = max(worst, gap)
    print(f"anchor linearity: worst deviation {worst:.3e}")
    assert worst < 1e-9, "anchor is not additive; the factorial assembly is invalid"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="TUNE", choices=["TUNE", "TEST"])
    parser.add_argument("--metric", default=METRIC)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    df = load_frame()
    sample = pd.read_parquet(OUT_DIR / "sample.parquet")
    pairs = sample[sample["split"] == args.split].reset_index(drop=True)
    if args.limit:
        pairs = pairs.head(args.limit)

    validate_linearity(df, pairs, args.metric)
    if args.validate_only:
        return

    print(f"{args.split}: {len(pairs)} pairs, metric={args.metric}")
    deltas, anchors, actuals = run(df, pairs, args.metric)

    suffix = f"{args.split.lower()}_{args.metric}"
    args.out.mkdir(parents=True, exist_ok=True)
    deltas.to_parquet(args.out / f"deltas_{suffix}.parquet", index=False)
    anchors.to_parquet(args.out / f"anchors_{suffix}.parquet", index=False)
    actuals.to_parquet(args.out / f"actuals_{suffix}.parquet", index=False)
    print(
        f"wrote {len(deltas)} delta rows, {len(anchors)} anchor rows, "
        f"{len(actuals)} actual rows to {args.out}"
    )


if __name__ == "__main__":
    main()
