"""Q3: choose settings for each method, on TUNE only.

Step 3 of ``docs/backtest-preregistration.md``. Writes the chosen settings to
``data/backtest/settings.json`` so that the TEST run has nothing left to decide.

Three rules from §8, all of which exist to stop a setting from winning for the
wrong reason:

* A setting must answer for at least 80% of primary-endpoint cells to be
  selectable at all. Otherwise the narrowest settings win by declining the hard
  cases.
* Among selectable settings, MAE is compared on the cells all of them attempt,
  so coverage is fixed while the setting varies.
* Ties within one cluster-bootstrap standard error go to the more conservative
  setting, rather than to whichever grid point happened to catch the noise.

``k`` and ``min_support`` are tuned on the single-season anchor -- the shipped
configuration -- and reused unchanged for the regressed-anchor arms, because
Q4's anchor main effect is only interpretable if the matcher is held fixed
across it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from scoring import (  # noqa: E402
    OUT_DIR,
    PRIMARY_HORIZONS,
    SETTING_COLS,
    assemble,
    bootstrap_se,
    common_cells,
    coverage,
    load_tables,
    player_loss,
)

COVERAGE_FLOOR = 0.80

METHODS = ("standard", "centroid", "epsilon")
M_GRID = (0, 1, 2, 4, 8)


def tune_method(
    method: str,
    deltas: pd.DataFrame,
    anchors: pd.DataFrame,
    actuals: pd.DataFrame,
) -> dict:
    """Best (k | epsilon, min_support) for one delta source, on the A1 anchor.

    ``min_support`` is deliberately *not* chosen by MAE. It only truncates the
    path -- it never reweights a step -- so on any cell that two settings both
    answer, they answer identically. Holding the cell set fixed, which is what
    makes the accuracy comparison fair, therefore removes every cell where
    ``min_support`` could have mattered, and its MAE differences are exactly
    zero. It is a coverage knob masquerading as an accuracy knob, so it is set
    to the strongest evidence requirement that still clears the coverage floor.
    """
    own = deltas[deltas["source"] == method]
    cov = coverage(own)
    selectable = cov[cov["coverage"] >= COVERAGE_FLOOR]

    print(f"\n{method}: {len(selectable)}/{len(cov)} settings clear the "
          f"{COVERAGE_FLOOR:.0%} coverage floor")
    if selectable.empty:
        raise ValueError(f"no setting for {method} clears the coverage floor")

    knob = "epsilon" if method == "epsilon" else "k"

    # Compare accuracy at a single min_support so the grid is one-dimensional,
    # then pick min_support separately on coverage.
    accuracy_grid = selectable[selectable["min_support"] == 1]
    cells = common_cells(own, accuracy_grid)
    print(f"  common cells across {len(accuracy_grid)} selectable {knob} values:"
          f" {len(cells)}")

    frame = assemble(own, anchors, actuals, anchor="A1", m=-1)
    rows = []
    for setting in accuracy_grid[SETTING_COLS].itertuples(index=False):
        mask = pd.Series(True, index=frame.index)
        for col, value in zip(SETTING_COLS, setting):
            mask &= frame[col] == value
        losses = player_loss(frame[mask], cells=cells)
        rows.append(
            {**dict(zip(SETTING_COLS, setting)), "mae": losses.mean(), "losses": losses}
        )

    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    best = table.iloc[0]
    se = bootstrap_se(best["losses"])
    within = table[table["mae"] <= best["mae"] + se]
    # Smaller is the conservative direction for both knobs: fewer, closer
    # comparisons is the weaker claim about how much the pool can be smoothed.
    chosen = within.sort_values(knob).iloc[0]

    at_boundary = bool(best[knob] == accuracy_grid[knob].max())

    print(f"  MAE by {knob}:")
    for row in table.sort_values(knob).itertuples():
        marker = "  <- best" if getattr(row, knob) == best[knob] else ""
        print(f"    {knob}={getattr(row, knob):<6g} {row.mae:.4f}{marker}")
    print(f"  best MAE {best['mae']:.4f}, bootstrap SE {se:.4f}; "
          f"{len(within)} within 1 SE")
    if at_boundary:
        print(f"  WARNING: optimum sits at the top of the {knob} grid")

    # Largest evidence requirement that still answers often enough.
    ms_ok = selectable[selectable[knob] == chosen[knob]]["min_support"]
    min_support = int(ms_ok.max())

    print(f"  CHOSEN {knob}={chosen[knob]:g}, min_support={min_support} "
          f"(MAE {chosen['mae']:.4f})")

    return {
        "k": int(chosen["k"]),
        "epsilon": float(chosen["epsilon"]),
        "min_support": min_support,
        "tune_mae": float(chosen["mae"]),
        "tune_mae_best": float(best["mae"]),
        "best_setting": float(best[knob]),
        "optimum_at_grid_boundary": at_boundary,
        "bootstrap_se": float(se),
        "n_within_1se": int(len(within)),
        "n_selectable": int(len(selectable)),
        "n_common_cells": int(len(cells)),
        "mae_by_setting": {
            f"{row[knob]:g}": round(float(row["mae"]), 4)
            for _, row in table.sort_values(knob).iterrows()
        },
    }


def tune_marcel(
    deltas: pd.DataFrame, anchors: pd.DataFrame, actuals: pd.DataFrame
) -> dict:
    """Best shrinkage constant for the benchmark anchor, on the league arm.

    No one-standard-error tie-break here, unlike the methods: ``m`` belongs to
    the thing the methods are being asked to beat. Any rule that nudges the
    benchmark away from its best setting hands the methods an advantage they
    did not earn, so the benchmark is simply given its strongest configuration.
    The one-standard-error rule guards against overfitting a *claim*; there is
    no claim being made on the benchmark's behalf.
    """
    league = deltas[deltas["source"] == "league"]
    rows = []
    for m in M_GRID:
        frame = assemble(league, anchors, actuals, anchor="A2", m=m)
        losses = player_loss(frame)
        rows.append({"m": m, "mae": losses.mean(), "losses": losses})

    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    best = table.iloc[0]
    se = bootstrap_se(best["losses"])

    print("\nMarcel anchor (A2 x league):")
    for row in table.sort_values("m").itertuples():
        marker = "  <- best" if row.m == best["m"] else ""
        print(f"  m={row.m:<2d}  MAE {row.mae:.4f}{marker}")
    print(f"  CHOSEN m={int(best['m'])} (MAE {best['mae']:.4f}, SE {se:.4f}) "
          "-- strongest setting, no tie-break")

    return {
        "m": int(best["m"]),
        "tune_mae": float(best["mae"]),
        "bootstrap_se": float(se),
        "mae_by_m": {
            str(int(row["m"])): round(float(row["mae"]), 4)
            for _, row in table.sort_values("m").iterrows()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", default="ws")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "settings.json")
    args = parser.parse_args()

    deltas, anchors, actuals = load_tables("TUNE", args.metric)
    print(f"TUNE: {deltas['PLAYER_ID'].nunique()} players, "
          f"{len(deltas.groupby(['PLAYER_ID', 'cutoff']))} pairs, "
          f"horizons {PRIMARY_HORIZONS}")

    settings = {
        "metric": args.metric,
        "coverage_floor": COVERAGE_FLOOR,
        "methods": {
            method: tune_method(method, deltas, anchors, actuals)
            for method in METHODS
        },
        "marcel": tune_marcel(deltas, anchors, actuals),
    }

    args.out.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
