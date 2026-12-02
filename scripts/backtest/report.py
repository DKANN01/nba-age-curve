"""Steps 5-7: common support, then Q1, Q4, Q2, then every secondary endpoint.

Run once, on TEST, after ``tune.py`` has frozen the settings. The order here is
the order in ``docs/backtest-preregistration.md`` §13 and is not negotiable:
common support is applied before any loss is read, the three questions are
answered in the order they were asked, and the secondaries are printed whichever
way they come out.

This script is deliberately written and reviewed *before* any TEST number
exists, because that is the only point at which the analysis can be specified
without being influenced by the answer. By default it refuses to overwrite an
existing results file, since §13 allows steps 4-6 exactly one run and a second
run that quietly replaced the first would destroy the only thing
pre-registration buys.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_age_curve.data import load_player_seasons

sys.path.insert(0, str(Path(__file__).parent))
from harness import league_tables  # noqa: E402
from scoring import (  # noqa: E402
    OUT_DIR,
    PRIMARY_HORIZONS,
    SETTING_COLS,
    assemble,
    bootstrap_interval,
    load_tables,
    player_loss,
)
from stats import (  # noqa: E402
    clark_west,
    diebold_mariano,
    holm,
    model_confidence_set,
)

CELL = ["PLAYER_ID", "cutoff", "h"]
ALL_HORIZONS = (1, 2, 3, 4, 5)

ANCHORS = ("A1", "A2")
SOURCES = ("zero", "league", "standard", "centroid", "epsilon")
METHODS = ("standard", "centroid", "epsilon")

#: The benchmark of record, and the three arms Q1 tests against it.
MARCEL = "A2:league"
SHIPPED = tuple(f"A1:{s}" for s in METHODS)

Q1_ALPHA = 0.05
MCS_ALPHA = 0.10


# --------------------------------------------------------------------------
# Arm assembly at the frozen settings
# --------------------------------------------------------------------------


def arm_specs(settings: dict) -> dict[str, dict]:
    """The ten arms, each pinned to one row of the delta grid.

    ``k`` and ``min_support`` come from the A1 tuning and are reused unchanged
    for A2, so that Q4's anchor main effect is not confounded with a different
    matcher.
    """
    methods = settings["methods"]
    selectors = {
        "zero": {"source": "zero", "k": -1, "epsilon": -1.0, "min_support": -1},
        "league": {"source": "league", "k": -1, "epsilon": -1.0, "min_support": -1},
    }
    for name in METHODS:
        chosen = methods[name]
        selectors[name] = {
            "source": name,
            "k": int(chosen["k"]),
            "epsilon": float(chosen["epsilon"]),
            "min_support": int(chosen["min_support"]),
        }

    m_marcel = int(settings["marcel"]["m"])
    return {
        f"{anchor}:{source}": {"anchor": anchor, "m": m, **selectors[source]}
        for anchor, m in (("A1", -1), ("A2", m_marcel))
        for source in SOURCES
    }


def arm_frames(
    deltas: pd.DataFrame,
    anchors: pd.DataFrame,
    actuals: pd.DataFrame,
    specs: dict[str, dict],
) -> dict[str, pd.DataFrame]:
    """One per-cell prediction frame per arm."""
    frames = {}
    for name, spec in specs.items():
        mask = pd.Series(True, index=deltas.index)
        for col in SETTING_COLS:
            mask &= deltas[col] == spec[col]
        subset = deltas[mask]
        if subset.empty:
            raise ValueError(f"no delta rows match arm {name}: {spec}")
        frames[name] = assemble(
            subset, anchors, actuals, anchor=spec["anchor"], m=spec["m"]
        )
    return frames


def common_support(
    frames: dict[str, pd.DataFrame], actuals: pd.DataFrame
) -> tuple[pd.MultiIndex, pd.DataFrame]:
    """Cells every arm answers, plus each arm's attempt rate before intersection.

    An arm that wins on common support while attempting far fewer cells has
    bought its accuracy with coverage, which is why the attempt rate is reported
    next to the loss rather than in a footnote.
    """
    eligible = (
        actuals[actuals["h"].isin(ALL_HORIZONS)]
        .dropna(subset=["actual"])
        .set_index(CELL)
        .index
    )

    answered, rates = {}, []
    for name, frame in frames.items():
        idx = frame.dropna(subset=["pred", "actual"]).set_index(CELL).index
        answered[name] = idx
        rates.append(
            {
                "arm": name,
                "attempted": len(idx),
                "attempt_rate": len(idx) / len(eligible),
            }
        )

    shared = eligible
    for idx in answered.values():
        shared = shared.intersection(idx)

    attempts = pd.DataFrame(rates)
    attempts["eligible"] = len(eligible)
    return shared, attempts.sort_values("attempt_rate", ascending=False)


# --------------------------------------------------------------------------
# Loss tables
# --------------------------------------------------------------------------


def mase_scale(pairs: pd.DataFrame, metric: str) -> tuple[pd.Series, int]:
    """Each pair's own mean |Δy| over consecutive seasons at or before the cutoff.

    §3's backward rule guarantees at least two such deltas, so the denominator
    exists; it can still be zero for a player whose metric never moved, and
    those get the pooled median instead. The count of substitutions is returned
    because a scale-free measure that quietly rescaled a tenth of the sample
    would not be scale-free.
    """
    panel = load_player_seasons()
    own = league_tables(panel, metric)[1].abs().rename("abs_delta").reset_index()

    merged = pairs.merge(own, on="PLAYER_ID", how="left")
    merged = merged[merged["Season_No"] <= merged["cutoff"]]
    scale = merged.groupby(["PLAYER_ID", "cutoff"])["abs_delta"].mean()

    degenerate = scale <= 0
    pooled = float(scale[~degenerate].median())
    scale = scale.where(~degenerate, pooled)
    return scale, int(degenerate.sum())


def loss_table(
    frames: dict[str, pd.DataFrame],
    cells: pd.MultiIndex,
    loss: str = "abs_err",
    horizons=PRIMARY_HORIZONS,
) -> pd.DataFrame:
    """Player-level mean loss, one column per arm, on identical cells."""
    return pd.DataFrame(
        {
            name: player_loss(frame, loss=loss, horizons=horizons, cells=cells)
            for name, frame in frames.items()
        }
    ).dropna()


def describe(name: str, series: pd.Series) -> dict:
    point, lo, hi = bootstrap_interval(series)
    print(f"  {name:<34} {point:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return {"estimate": point, "ci_lo": lo, "ci_hi": hi, "n": int(len(series))}


# --------------------------------------------------------------------------
# The three questions
# --------------------------------------------------------------------------


def run_q1(losses: pd.DataFrame) -> dict:
    """Does any shipped method beat Marcel? One-sided DM, Holm at α=0.05."""
    print(f"\nQ1  three shipped methods vs {MARCEL}, one-sided DM, "
          f"Holm at alpha={Q1_ALPHA}")
    print(f"  benchmark MAE {losses[MARCEL].mean():.4f} "
          f"on {len(losses)} players")

    tests, diffs = {}, {}
    for arm in SHIPPED:
        result = diebold_mariano(losses[arm], losses[MARCEL], alternative="less")
        tests[arm] = result
        diffs[arm] = losses[arm] - losses[MARCEL]
        print(f"  {arm:<16} MAE {losses[arm].mean():.4f}  {result}")

    adjusted = holm({arm: r.p_value for arm, r in tests.items()}, alpha=Q1_ALPHA)
    print("\n  Holm-adjusted:")
    for row in adjusted.itertuples():
        verdict = "REJECT H0" if row.reject else "fail to reject"
        print(f"    {row.arm:<16} p_raw={row.p_raw:.4g}  "
              f"p_holm={row.p_holm:.4g}  {verdict}")

    print("\n  MAE difference vs benchmark (negative favours the method):")
    intervals = {arm: describe(arm, diffs[arm]) for arm in SHIPPED}

    if not adjusted["reject"].any():
        print("\n  No shipped method beats the benchmark. Q2 is then a question "
              "about relative\n  standing among arms none of which has cleared "
              "the bar, and is reported as such.")

    return {
        "benchmark": MARCEL,
        "benchmark_mae": float(losses[MARCEL].mean()),
        "n_players": int(len(losses)),
        "tests": {
            arm: {
                "mae": float(losses[arm].mean()),
                "statistic": r.statistic,
                "p_raw": r.p_value,
                "mean_diff": r.mean_diff,
                "std_error": r.std_error,
            }
            for arm, r in tests.items()
        },
        "holm": adjusted.to_dict(orient="records"),
        "bootstrap": intervals,
        "any_rejected": bool(adjusted["reject"].any()),
    }


def run_q4(losses: pd.DataFrame) -> dict:
    """Marginal contrasts: is the anchor or the matcher doing the work?"""
    print("\nQ4  marginal effects on player-level MAE (negative = improvement)")

    a1 = losses[[f"A1:{s}" for s in SOURCES]].mean(axis=1)
    a2 = losses[[f"A2:{s}" for s in SOURCES]].mean(axis=1)

    def matcher_effect(anchor: str) -> pd.Series:
        methods = losses[[f"{anchor}:{s}" for s in METHODS]].mean(axis=1)
        return methods - losses[f"{anchor}:league"]

    within_a1, within_a2 = matcher_effect("A1"), matcher_effect("A2")

    out = {
        "anchor_main_effect": describe("anchor  (A2 - A1)", a2 - a1),
        "matcher_main_effect": describe(
            "matcher (methods - league)", (within_a1 + within_a2) / 2
        ),
        "interaction": describe(
            "interaction (matcher|A2 - |A1)", within_a2 - within_a1
        ),
        "matcher_within_A1": describe("  matcher within A1", within_a1),
        "matcher_within_A2": describe("  matcher within A2", within_a2),
    }

    anchor, matcher = out["anchor_main_effect"], out["matcher_main_effect"]
    if abs(anchor["estimate"]) > abs(matcher["estimate"]):
        print("\n  The anchor effect is the larger of the two, so the "
              "recommendation is\n  architectural: change what the projection "
              "departs from, not how it finds comps.")
    return out


def run_q2(losses: pd.DataFrame) -> dict:
    """Which arm is best? MCS over all ten, α=0.10."""
    print(f"\nQ2  model confidence set over {losses.shape[1]} arms, "
          f"alpha={MCS_ALPHA}")
    mcs = model_confidence_set(losses, alpha=MCS_ALPHA)
    for row in mcs.itertuples():
        print(f"  {row.arm:<16} MAE {row.mean_loss:.4f}  "
              f"p={row.mcs_p:.3f}  {'IN' if row.in_mcs else 'out'}")

    survivors = list(mcs.loc[mcs["in_mcs"], "arm"])
    if len(survivors) > 1:
        print(f"\n  {len(survivors)} arms cannot be separated. "
              "The answer to 'which is best' is\n  that the data cannot say; "
              "no point ranking is reported outside the set.")
    return {"table": mcs.to_dict(orient="records"), "survivors": survivors}


def run_clark_west(
    frames: dict[str, pd.DataFrame], cells: pd.MultiIndex
) -> dict:
    """Clark-West on MSE for every nested delta-source contrast.

    ``league`` is the restricted model in each pair: it is what inverse-distance
    k-NN becomes as ``k`` reaches the pool size. A naive MSE comparison is
    biased against the unrestricted model, so this is the test that can tell
    "similarity carries no signal" from "signal swamped by estimation noise".
    """
    print("\nClark-West on MSE, nested delta-source contrasts "
          "(positive = the matcher carries information)")
    out = {}
    for anchor in ANCHORS:
        restricted = frames[f"{anchor}:league"].set_index(CELL)
        for method in METHODS:
            unrestricted = frames[f"{anchor}:{method}"].set_index(CELL)
            keep = cells.intersection(restricted.index).intersection(
                unrestricted.index
            )
            actual = restricted.loc[keep, "actual"]
            result = clark_west(
                actual,
                restricted.loc[keep, "pred"],
                unrestricted.loc[keep, "pred"],
                pd.Series(
                    keep.get_level_values("PLAYER_ID"), index=keep, name="player"
                ),
            )
            label = f"{anchor}: league -> {method}"
            print(f"  {label:<28} {result}")
            out[label] = {
                "statistic": result.statistic,
                "p_value": result.p_value,
                "mean_diff": result.mean_diff,
                "n": result.n,
            }
    return out


# --------------------------------------------------------------------------
# Secondaries
# --------------------------------------------------------------------------


def run_secondaries(
    frames: dict[str, pd.DataFrame],
    cells: pd.MultiIndex,
    primary_cells: pd.MultiIndex,
    anchors: pd.DataFrame,
    pairs: pd.DataFrame,
    metric: str,
) -> dict:
    """Every secondary endpoint, reported regardless of which way it points.

    ``cells`` is common support over all five horizons and ``primary_cells``
    its h=1..3 subset. The by-horizon table needs the former; everything
    declared "on the primary window" needs the latter.
    """
    out = {}

    print("\nSecondary: MAE by horizon")
    by_h = {h: loss_table(frames, cells, horizons=(h,)) for h in ALL_HORIZONS}
    print("  arm                " + "".join(f"  h={h}  " for h in ALL_HORIZONS))
    print("  players            " + "".join(
        f"{len(by_h[h]):>6} " for h in ALL_HORIZONS))
    for name in frames:
        row = "".join(
            f"{by_h[h][name].mean():>6.3f} " if len(by_h[h]) else "     - "
            for h in ALL_HORIZONS
        )
        print(f"  {name:<18} {row}")
    out["mae_by_horizon"] = {
        str(h): {k: float(v) for k, v in table.mean().items()}
        for h, table in by_h.items()
    }

    print("\nSecondary: MSE on the primary window")
    mse = loss_table(frames, primary_cells, loss="sq_err").mean().sort_values()
    for name, value in mse.items():
        print(f"  {name:<16} {value:.4f}")
    out["mse"] = {k: float(v) for k, v in mse.items()}

    print("\nSecondary: MASE (own mean |delta| as scale)")
    scale, substituted = mase_scale(pairs, metric)
    scaled = {}
    for name, frame in frames.items():
        keyed = frame.set_index(["PLAYER_ID", "cutoff"])
        denom = scale.reindex(keyed.index)
        scaled[name] = (
            keyed.assign(abs_err=keyed["abs_err"] / denom.to_numpy())
            .reset_index()
        )
    mase = loss_table(scaled, primary_cells).mean().sort_values()
    for name, value in mase.items():
        print(f"  {name:<16} {value:.4f}")
    print(f"  {substituted} pairs had a zero scale and took the pooled median")
    out["mase"] = {k: float(v) for k, v in mase.items()}
    out["mase_substituted"] = substituted

    print("\nSecondary: MAE by anchor tercile (A1 base)")
    base = (
        anchors[anchors["anchor"] == "A1"]
        .set_index(["PLAYER_ID", "cutoff"])["base"]
    )
    tercile = pd.qcut(base, 3, labels=["low", "mid", "high"])
    pair_keys = pd.MultiIndex.from_arrays(
        [primary_cells.get_level_values("PLAYER_ID"),
         primary_cells.get_level_values("cutoff")]
    )
    labels = ("low", "mid", "high")
    strata, counts = {}, {}
    for label in labels:
        members = tercile[tercile == label].index
        table = loss_table(frames, primary_cells[pair_keys.isin(members)])
        strata[label], counts[label] = table.mean(), len(table)

    print("  arm                   low     mid    high")
    print("  players          " + "".join(f"{counts[l]:>7} " for l in labels))
    for name in frames:
        print(f"  {name:<18} " + "".join(
            f"{strata[label][name]:>6.3f} " for label in labels
        ))
    out["mae_by_anchor_tercile"] = {
        label: {k: float(v) for k, v in series.items()}
        for label, series in strata.items()
    }
    out["anchor_tercile_players"] = counts
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="TEST", choices=["TUNE", "TEST"])
    parser.add_argument("--metric", default="ws")
    parser.add_argument("--settings", type=Path, default=OUT_DIR / "settings.json")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing results file (see §13: steps 4-6 run once)",
    )
    args = parser.parse_args()

    out_path = args.out or OUT_DIR / f"results_{args.split.lower()}_{args.metric}.json"
    if out_path.exists() and not args.force:
        raise SystemExit(
            f"{out_path} already exists. Steps 4-6 of the pre-registration are "
            "allowed exactly one\nrun, so this script will not silently replace "
            "a previous result. Pass --force if the\nrerun is intended, and log "
            "it as a deviation."
        )

    settings = json.loads(args.settings.read_text())
    if settings["metric"] != args.metric:
        # §6's ws_per_48 secondary is the same configuration re-scored, not a
        # second tuning run, so reusing ws-tuned settings here is intended.
        # Retuning per metric would make it a third family of claims.
        print(f"NOTE: settings were tuned on {settings['metric']} and are "
              f"reused unchanged for {args.metric}")

    deltas, anchors, actuals = load_tables(args.split, args.metric)
    pairs = (
        deltas[["PLAYER_ID", "cutoff"]].drop_duplicates().reset_index(drop=True)
    )
    print(f"{args.split} / {args.metric}: {pairs['PLAYER_ID'].nunique()} players, "
          f"{len(pairs)} pairs")

    specs = arm_specs(settings)
    print("\nArms at the frozen settings:")
    for name, spec in specs.items():
        knob = (
            f"eps={spec['epsilon']:g}" if spec["source"] == "epsilon"
            else f"k={spec['k']}" if spec["k"] > 0 else "--"
        )
        print(f"  {name:<16} m={spec['m']:<3} {knob:<9} "
              f"min_support={spec['min_support']}")

    frames = arm_frames(deltas, anchors, actuals, specs)

    print("\nStep 5: attempt rates before intersection")
    cells, attempts = common_support(frames, actuals)
    for row in attempts.itertuples():
        print(f"  {row.arm:<16} {row.attempted:>5}/{row.eligible} "
              f"= {row.attempt_rate:6.1%}")
    primary_cells = cells[cells.get_level_values("h").isin(PRIMARY_HORIZONS)]
    print(f"  common support: {len(cells)} cells over h=1..5, "
          f"{len(primary_cells)} on the primary window")

    losses = loss_table(frames, primary_cells)
    print(f"  primary endpoint computed on {len(losses)} players")

    results = {
        "split": args.split,
        "metric": args.metric,
        "settings_source": str(args.settings),
        "n_players": int(losses.shape[0]),
        "n_cells_primary": int(len(primary_cells)),
        "attempt_rates": attempts.to_dict(orient="records"),
        "primary_mae": {k: float(v) for k, v in losses.mean().items()},
        "q1": run_q1(losses),
        "q4": run_q4(losses),
        "q2": run_q2(losses),
        "clark_west": run_clark_west(frames, primary_cells),
        "secondary": run_secondaries(
            frames, cells, primary_cells, anchors, pairs, args.metric
        ),
    }

    out_path.write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
