"""Correctness checks for the prediction harness.

The harness takes four shortcuts for speed, each of which is supposed to be
*exact* rather than approximate. Exact shortcuts that turn out to be
approximate are the worst kind of bug in an evaluation: nothing crashes, the
numbers stay plausible, and the conclusion is wrong. So each one is checked
against the shipped library code directly.

1. Truncating a wide k-NN query reproduces a narrow one.
2. Filtering a wide epsilon query reproduces a narrow one.
3. Assembling ``base + cumdelta`` reproduces ``project_metric(anchor=base)``.
4. The league and Marcel quantities really exclude the target player.

Run after any change to the harness or to ``nba_age_curve``.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from nba_age_curve.projection import project_metric
from nba_age_curve.similarity import (
    match_centroid_knn,
    match_epsilon,
    match_standard_knn,
)

sys.path.insert(0, "scripts/backtest")
from harness import (  # noqa: E402
    EPS_GRID,
    K_GRID,
    M_GRID,
    MARCEL_WEIGHTS,
    _loo_mean,
    _truncate,
    anchor_rows,
    league_tables,
    load_frame,
)

N_PAIRS = 15
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


def main() -> None:
    df = load_frame()
    pairs = (
        pd.read_parquet("data/backtest/sample.parquet")
        .query("split == 'TUNE'")
        .head(N_PAIRS)
    )
    levels, own_deltas, delta_totals = league_tables(df, "ws")

    print("\n1. k-NN truncation is exact")
    worst_knn = 0.0
    for matcher, label in ((match_standard_knn, "standard"), (match_centroid_knn, "centroid")):
        for pair in pairs.itertuples():
            wide = matcher(df, pair.PLAYER_ID, int(pair.cutoff), k=max(K_GRID))
            for k in K_GRID:
                narrow = matcher(df, pair.PLAYER_ID, int(pair.cutoff), k=k)
                cut = _truncate(wide, k, None)
                same_ids = cut.ids == narrow.ids
                gap = (
                    float(np.abs(cut.distances - narrow.distances).max())
                    if same_ids and len(cut) else 0.0
                )
                worst_knn = max(worst_knn, gap)
                if not same_ids:
                    check(f"{label} k={k} ids match", False, f"player {pair.PLAYER_ID}")
                    return
    check("ids identical for every k", True)
    check("distances identical", worst_knn < 1e-12, f"worst {worst_knn:.2e}")

    print("\n2. epsilon filtering is exact")
    worst_eps = 0.0
    for pair in pairs.itertuples():
        wide = match_epsilon(df, pair.PLAYER_ID, int(pair.cutoff), epsilon=max(EPS_GRID))
        for eps in EPS_GRID:
            narrow = match_epsilon(df, pair.PLAYER_ID, int(pair.cutoff), epsilon=eps)
            cut = _truncate(wide, None, eps)
            if sorted(cut.ids) != sorted(narrow.ids):
                check(f"epsilon={eps} ids match", False, f"player {pair.PLAYER_ID}")
                return
            if len(cut):
                worst_eps = max(
                    worst_eps,
                    float(np.abs(np.sort(cut.distances) - np.sort(narrow.distances)).max()),
                )
    check("ids identical for every epsilon", True)
    check("distances identical", worst_eps < 1e-12, f"worst {worst_eps:.2e}")

    print("\n3. base + cumdelta == project_metric(anchor=base)")
    worst_assembly = 0.0
    for pair in pairs.itertuples():
        cutoff = int(pair.cutoff)
        match = match_standard_knn(df, pair.PLAYER_ID, cutoff, k=8)
        zero = project_metric(df, match, "ws", cutoff=cutoff, min_support=2, anchor=0.0)
        for base in (-4.25, 0.0, 2.5, 13.75):
            direct = project_metric(
                df, match, "ws", cutoff=cutoff, min_support=2, anchor=base
            )
            assert direct.seasons == zero.seasons, "path length changed with anchor"
            if zero.values:
                worst_assembly = max(
                    worst_assembly,
                    max(abs((z + base) - d) for z, d in zip(zero.values, direct.values)),
                )
    check("assembly reproduces the shipped projection", worst_assembly < 1e-9,
          f"worst {worst_assembly:.2e}")

    print("\n4. leave-one-out really excludes the target")
    hist = df[["PLAYER_ID", "Season_No", "ws"]]
    pair = pairs.iloc[0]
    pid, cutoff = int(pair["PLAYER_ID"]), int(pair["cutoff"])

    # Level mean at the cutoff, recomputed the slow and obvious way.
    at_cutoff = hist[hist["Season_No"] == cutoff]
    brute = at_cutoff[at_cutoff["PLAYER_ID"] != pid]["ws"].mean()
    own = hist[(hist["PLAYER_ID"] == pid) & (hist["Season_No"] == cutoff)]["ws"].iloc[0]
    row = levels.loc[cutoff]
    fast = _loo_mean(row["level_sum"], int(row["level_count"]), own)
    check("level LOO mean matches brute force", abs(brute - fast) < 1e-10,
          f"{brute:.6f} vs {fast:.6f}")

    included = at_cutoff["ws"].mean()
    check("LOO differs from the naive mean", abs(included - fast) > 0,
          f"naive {included:.6f}, LOO {fast:.6f}")

    # Delta mean one year past the cutoff -- the cell most exposed to leakage,
    # since the target's own change there is exactly what is being predicted.
    season = cutoff + 1
    steps = hist.sort_values(["PLAYER_ID", "Season_No"])
    steps = steps.assign(
        prev_value=steps.groupby("PLAYER_ID")["ws"].shift(1),
        prev_season=steps.groupby("PLAYER_ID")["Season_No"].shift(1),
    )
    steps = steps[steps["prev_season"] == steps["Season_No"] - 1]
    steps["delta"] = steps["ws"] - steps["prev_value"]
    at_season = steps[steps["Season_No"] == season]
    brute_d = at_season[at_season["PLAYER_ID"] != pid]["delta"].mean()
    row_d = delta_totals.loc[season]
    fast_d = _loo_mean(row_d["delta_sum"], int(row_d["delta_count"]),
                       own_deltas.loc[pid].get(season))
    check("delta LOO mean matches brute force", abs(brute_d - fast_d) < 1e-10,
          f"{brute_d:.6f} vs {fast_d:.6f}")

    print("\n5. Marcel anchor arithmetic")
    history = df[df["PLAYER_ID"] == pid].set_index("Season_No")["ws"]
    rows = anchor_rows(history, cutoff, levels, "ws")
    a1 = [r for r in rows if r["anchor"] == "A1"][0]
    check("A1 is the observed cutoff season", abs(a1["base"] - own) < 1e-12)

    m0 = [r for r in rows if r["anchor"] == "A2" and r["m"] == 0][0]
    manual = sum(
        w * history[cutoff - lag] for lag, w in enumerate(MARCEL_WEIGHTS)
    ) / sum(MARCEL_WEIGHTS)
    check("A2 at m=0 is the pure 5/4/3 average", abs(m0["base"] - manual) < 1e-12,
          f"{m0['base']:.6f}")

    bases = [r["base"] for r in rows if r["anchor"] == "A2"]
    monotone = all(
        abs(b - fast) <= abs(bases[0] - fast) + 1e-12 for b in bases
    )
    check("larger m shrinks toward the league mean", monotone,
          f"m={list(M_GRID)} -> {[round(b, 3) for b in bases]}, mean {fast:.3f}")

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED: {failures}")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
