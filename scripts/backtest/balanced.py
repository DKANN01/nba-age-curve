"""A prevalence-balanced loss, by analogy with diagnostic testing.

Plain MAE on this panel is dominated by the quiet majority of player-seasons,
whose win shares barely move from the cutoff. On those cells the optimal
forecast is almost exactly "regress to the mean and stop", which is what
Marcel is. So the headline result -- Marcel wins, similarity adds nothing --
is partly a statement about the *mixture* being scored rather than about
similarity carrying no information. This is the same pathology as accuracy in
a screening test: with 1% prevalence, "nobody is sick" scores 99%.

Diagnostics solves it by changing the loss, not the model. Balanced accuracy
weights each class by the inverse of its prevalence, so the rare class cannot
be ignored for free. The regression analogue used here:

  1. Cut cells into five bands by *realised* change d = y(c+h) - y(c), at
     quantiles frozen from TUNE: the 10th, 30th, 70th and 90th percentiles.
     Prevalences are therefore 10/20/40/20/10.
  2. Report MAE within each band.
  3. Aggregate as the unweighted mean of the five band MAEs. That is the
     balanced loss: a forecaster that is excellent on the stable 40% and
     hopeless on the moving 20% can no longer hide.

Two properties make this a fair comparison rather than a thumb on the scale:

  * The bands depend only on the outcome, never on any arm's prediction, and
    are identical for every arm. The comparison stays paired cell-for-cell.
  * The cut points come from TUNE, so the loss function is not fitted to the
    outcomes it will be used to score.

What it is NOT: this does not overturn Q1. It answers a different question.
Plain MAE asks "how wrong will this tool be on a randomly drawn player-season",
which is the right question for the shipped product and the one Marcel wins.
The balanced loss asks "how wrong will it be on a player-season drawn evenly
across the range of things that actually happen", which is the right question
for whether the comparison engine knows anything. Both are reported.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from report import (  # noqa: E402
    CELL,
    MARCEL,
    METHODS,
    SHIPPED,
    SOURCES,
    arm_frames,
    arm_specs,
    common_support,
)
from scoring import (  # noqa: E402
    OUT_DIR,
    PRIMARY_HORIZONS,
    bootstrap_interval,
    load_tables,
)
from stats import diebold_mariano, holm, model_confidence_set  # noqa: E402

#: Frozen on TUNE, applied unchanged to TEST. See the module docstring.
QUANTILES = (0.10, 0.30, 0.70, 0.90)
BAND_LABELS = ("big_decline", "decline", "stable", "improve", "big_improve")

Q1_ALPHA = 0.05
MCS_ALPHA = 0.10


def realised_change(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """d = y(c+h) - y(c) per cell, taken from the A1 base.

    Any A1 arm carries the same base and the same actual, so which one supplies
    it is immaterial; ``A1:zero`` is used because its prediction *is* the base,
    which makes the arithmetic easy to check by eye.
    """
    frame = frames["A1:zero"].set_index(CELL)
    return (frame["actual"] - frame["base"]).rename("change")


def band_edges(change: pd.Series) -> list[float]:
    return [float(q) for q in change.quantile(QUANTILES)]


def assign_bands(change: pd.Series, edges: list[float]) -> pd.Series:
    """Label each cell by its realised change, using externally frozen edges."""
    return pd.Series(
        pd.cut(
            change,
            bins=[-np.inf, *edges, np.inf],
            labels=list(BAND_LABELS),
        ),
        index=change.index,
        name="band",
    ).astype("object")


def band_loss_table(
    frames: dict[str, pd.DataFrame],
    cells: pd.MultiIndex,
    bands: pd.Series,
    loss: str = "abs_err",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Player-level mean loss within each band, one row per arm.

    Collapsing to the player inside the band keeps the resampling unit intact:
    a band mean is an average over players who have at least one cell in that
    band, not over cells.
    """
    keep = bands.reindex(cells).dropna()
    table, counts = {}, {}

    for label in BAND_LABELS:
        members = keep[keep == label].index
        counts[label] = len(members)
        per_arm = {}
        for name, frame in frames.items():
            sub = frame.set_index(CELL)
            idx = members.intersection(sub.index)
            per_player = (
                sub.loc[idx]
                .dropna(subset=[loss])
                .groupby(level="PLAYER_ID")[loss]
                .mean()
            )
            per_arm[name] = per_player
        table[label] = pd.DataFrame(per_arm).dropna().mean()

    return pd.DataFrame(table), counts


def player_balanced_loss(
    frames: dict[str, pd.DataFrame],
    cells: pd.MultiIndex,
    bands: pd.Series,
    loss: str = "abs_err",
) -> pd.DataFrame:
    """Per-player balanced loss: band means first, then averaged over bands.

    Inference needs one number per player per arm, on identical players. A
    player contributes only if he has a cell in every band he is credited
    with, so the within-player band average is taken over the bands he
    actually occupies and players are then compared on common bands. Dropping
    to players present in all five bands would cut the sample to the few long
    careers that swing wildly, which is a different population again.
    """
    keep = bands.reindex(cells).dropna()
    weight = 1.0 / keep.map(keep.value_counts(normalize=True))

    out = {}
    for name, frame in frames.items():
        sub = frame.set_index(CELL)
        idx = keep.index.intersection(sub.index)
        cell = sub.loc[idx, [loss]].copy()
        cell["w"] = weight.reindex(idx)
        cell = cell.dropna()
        grouped = cell.groupby(level="PLAYER_ID")
        num = grouped.apply(lambda g: float((g["w"] * g[loss]).sum()))
        den = grouped["w"].sum()
        out[name] = num / den

    return pd.DataFrame(out).dropna()


def describe(name: str, series: pd.Series) -> dict:
    point, lo, hi = bootstrap_interval(series)
    print(f"  {name:<34} {point:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return {"estimate": point, "ci_lo": lo, "ci_hi": hi, "n": int(len(series))}


def run_tests(losses: pd.DataFrame) -> dict:
    """Same Q1/Q2 machinery as the primary analysis, on the balanced loss."""
    print(f"\nBalanced-loss Q1: shipped methods vs {MARCEL}, one-sided DM, "
          f"Holm at alpha={Q1_ALPHA}")
    print(f"  benchmark {losses[MARCEL].mean():.4f} on {len(losses)} players")

    tests, diffs = {}, {}
    for arm in SHIPPED:
        result = diebold_mariano(losses[arm], losses[MARCEL], alternative="less")
        tests[arm] = result
        diffs[arm] = losses[arm] - losses[MARCEL]
        print(f"  {arm:<16} {losses[arm].mean():.4f}  {result}")

    adjusted = holm({arm: r.p_value for arm, r in tests.items()}, alpha=Q1_ALPHA)
    print("\n  Holm-adjusted:")
    for row in adjusted.itertuples():
        verdict = "REJECT H0" if row.reject else "fail to reject"
        print(f"    {row.arm:<16} p_raw={row.p_raw:.4g}  "
              f"p_holm={row.p_holm:.4g}  {verdict}")

    print("\n  Balanced-loss difference vs benchmark (negative favours method):")
    intervals = {arm: describe(arm, diffs[arm]) for arm in SHIPPED}

    print(f"\nBalanced-loss Q2: model confidence set, alpha={MCS_ALPHA}")
    mcs = model_confidence_set(losses, alpha=MCS_ALPHA)
    for row in mcs.itertuples():
        print(f"  {row.arm:<16} {row.mean_loss:.4f}  "
              f"p={row.mcs_p:.3f}  {'IN' if row.in_mcs else 'out'}")

    print("\nBalanced-loss Q4: marginal effects")
    a1 = losses[[f"A1:{s}" for s in SOURCES]].mean(axis=1)
    a2 = losses[[f"A2:{s}" for s in SOURCES]].mean(axis=1)

    def matcher_effect(anchor: str) -> pd.Series:
        methods = losses[[f"{anchor}:{s}" for s in METHODS]].mean(axis=1)
        return methods - losses[f"{anchor}:league"]

    within_a1, within_a2 = matcher_effect("A1"), matcher_effect("A2")
    marginals = {
        "anchor_main_effect": describe("anchor  (A2 - A1)", a2 - a1),
        "matcher_main_effect": describe(
            "matcher (methods - league)", (within_a1 + within_a2) / 2
        ),
        "matcher_within_A1": describe("  matcher within A1", within_a1),
        "matcher_within_A2": describe("  matcher within A2", within_a2),
    }

    return {
        "benchmark": MARCEL,
        "benchmark_loss": float(losses[MARCEL].mean()),
        "n_players": int(len(losses)),
        "balanced_loss": {k: float(v) for k, v in losses.mean().items()},
        "tests": {
            arm: {
                "loss": float(losses[arm].mean()),
                "statistic": r.statistic,
                "p_raw": r.p_value,
                "mean_diff": r.mean_diff,
            }
            for arm, r in tests.items()
        },
        "holm": adjusted.to_dict(orient="records"),
        "bootstrap": intervals,
        "any_rejected": bool(adjusted["reject"].any()),
        "mcs": mcs.to_dict(orient="records"),
        "survivors": list(mcs.loc[mcs["in_mcs"], "arm"]),
        "q4": marginals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="TEST", choices=["TUNE", "TEST"])
    parser.add_argument("--metric", default="ws")
    parser.add_argument("--settings", type=Path, default=OUT_DIR / "settings.json")
    parser.add_argument(
        "--edges",
        type=Path,
        default=OUT_DIR / "balanced_bands.json",
        help="frozen band edges; written when --split TUNE, read otherwise",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    settings = json.loads(args.settings.read_text())
    deltas, anchors, actuals = load_tables(args.split, args.metric)

    specs = arm_specs(settings)
    frames = arm_frames(deltas, anchors, actuals, specs)
    cells, _ = common_support(frames, actuals)
    primary = cells[cells.get_level_values("h").isin(PRIMARY_HORIZONS)]

    change = realised_change(frames).reindex(primary).dropna()
    print(f"{args.split} / {args.metric}: {len(primary)} primary cells, "
          f"{len(change)} with a realised change")

    if args.split == "TUNE":
        edges = band_edges(change)
        args.edges.write_text(
            json.dumps(
                {"quantiles": list(QUANTILES), "edges": edges, "split": "TUNE"},
                indent=2,
            )
            + "\n"
        )
        print(f"froze band edges to {args.edges}")
    else:
        stored = json.loads(args.edges.read_text())
        edges = stored["edges"]
        print(f"using band edges frozen on {stored['split']}")

    print("  edges at " + ", ".join(
        f"p{int(q * 100)}={e:+.3f}" for q, e in zip(QUANTILES, edges)
    ))

    bands = assign_bands(change, edges)
    table, counts = band_loss_table(frames, primary, bands)

    print("\nMAE within each band of realised change")
    print("  arm              " + "".join(f"{l:>13}" for l in BAND_LABELS)
          + "    balanced     plain")
    print("  cells            " + "".join(
        f"{counts[l]:>13}" for l in BAND_LABELS))

    balanced = table.mean(axis=1)
    plain = table.mul([counts[l] for l in BAND_LABELS], axis=1).sum(
        axis=1
    ) / sum(counts.values())
    order = balanced.sort_values().index
    for name in order:
        cells_row = "".join(f"{table.loc[name, l]:>13.3f}" for l in BAND_LABELS)
        print(f"  {name:<16} {cells_row}  {balanced[name]:>10.4f}"
              f"{plain[name]:>10.4f}")

    losses = player_balanced_loss(frames, primary, bands)
    print(f"\n  player-level balanced loss on {len(losses)} players")
    results = {
        "split": args.split,
        "metric": args.metric,
        "band_edges": edges,
        "band_cells": counts,
        "band_mae": {
            name: {l: float(table.loc[name, l]) for l in BAND_LABELS}
            for name in table.index
        },
        "balanced_mae_cellweighted": {k: float(v) for k, v in balanced.items()},
        "plain_mae_check": {k: float(v) for k, v in plain.items()},
        **run_tests(losses),
    }

    out_path = args.out or OUT_DIR / f"balanced_{args.split.lower()}_{args.metric}.json"
    out_path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
