"""Build the eligible-pair frame and freeze the TUNE/TEST split.

Step 1 of the protocol in ``docs/backtest-preregistration.md``. Produces three
artifacts under ``data/backtest/`` and nothing else -- no predictions, no
scoring, no reading of the held-out split.

A ``(player, cutoff)`` pair is eligible when the player has an *observed*
season at the cutoff and at every scored horizon after it. Career year counts
from the true professional debut, so a missed season leaves a genuine gap in
the index rather than being closed up; a pair spanning such a gap is dropped
rather than interpolated, because the projection only differences across
consecutive years and would silently decline to produce the missing step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_age_curve.data import load_player_seasons

#: Fixed in the pre-registration. Changing it invalidates the split.
MASTER_SEED = 20261119

#: Below three seasons a career centroid is too thin to be a style profile.
MIN_CUTOFF = 3

#: Horizons the primary endpoint averages over. All must be observed.
PRIMARY_HORIZONS = (1, 2, 3)

#: Reported as secondary. Availability is recorded, not required.
ALL_HORIZONS = (1, 2, 3, 4, 5)

N_TUNE = 600
N_TEST = 300

#: Multiple cutoffs per player buy precision cheaply, but they share an anchor
#: and a comparison set, so they are never counted as independent -- every test
#: downstream resamples players, not rows.
CUTOFFS_PER_PLAYER = 3

OUT_DIR = Path("data/backtest")


def eligible_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Every ``(player, cutoff)`` that can be scored at the primary endpoint."""
    observed = df.groupby("PLAYER_ID")["Season_No"].apply(set)
    censored = df.groupby("PLAYER_ID")["left_censored"].max()

    rows = []
    for player_id, seasons in observed.items():
        for cutoff in sorted(s for s in seasons if s >= MIN_CUTOFF):
            if not all(cutoff + h in seasons for h in PRIMARY_HORIZONS):
                continue
            rows.append(
                {
                    "PLAYER_ID": player_id,
                    "cutoff": cutoff,
                    "left_censored": bool(censored[player_id]),
                    "n_observed": len(seasons),
                    "last_season_no": max(seasons),
                    **{
                        f"h{h}_available": (cutoff + h) in seasons
                        for h in ALL_HORIZONS
                    },
                }
            )
    return pd.DataFrame(rows)


def assign_splits(players: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Partition players into TUNE, TEST and an untouched reserve."""
    if len(players) < N_TUNE + N_TEST:
        raise ValueError(
            f"Only {len(players)} eligible players, need at least "
            f"{N_TUNE + N_TEST} for the pre-registered split."
        )
    shuffled = rng.permutation(np.sort(players))
    split = np.full(len(shuffled), "RESERVE", dtype=object)
    split[:N_TUNE] = "TUNE"
    split[N_TUNE : N_TUNE + N_TEST] = "TEST"
    return pd.DataFrame({"PLAYER_ID": shuffled, "split": split})


def draw_cutoffs(
    pairs: pd.DataFrame, splits: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Up to ``CUTOFFS_PER_PLAYER`` cutoffs per sampled player, without replacement."""
    assigned = pairs.merge(splits, on="PLAYER_ID", how="inner")
    assigned = assigned[assigned["split"].isin(["TUNE", "TEST"])]

    drawn = []
    for player_id, group in assigned.groupby("PLAYER_ID", sort=True):
        take = min(CUTOFFS_PER_PLAYER, len(group))
        picked = rng.choice(len(group), size=take, replace=False)
        drawn.append(group.iloc[np.sort(picked)])
    return pd.concat(drawn, ignore_index=True).sort_values(["PLAYER_ID", "cutoff"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_player_seasons()
    pairs = eligible_pairs(df)
    players = pairs["PLAYER_ID"].unique()

    # One generator, drawn from in a fixed order, so the whole thing replays
    # from the seed alone.
    rng = np.random.default_rng(MASTER_SEED)
    splits = assign_splits(players, rng)
    sample = draw_cutoffs(pairs, splits, rng)

    pairs.to_parquet(args.out / "eligible_pairs.parquet", index=False)
    splits.to_parquet(args.out / "splits.parquet", index=False)
    sample.to_parquet(args.out / "sample.parquet", index=False)

    manifest = {
        "master_seed": MASTER_SEED,
        "min_cutoff": MIN_CUTOFF,
        "primary_horizons": list(PRIMARY_HORIZONS),
        "cutoffs_per_player": CUTOFFS_PER_PLAYER,
        "eligible_pairs": int(len(pairs)),
        "eligible_players": int(len(players)),
        "split_sizes": splits["split"].value_counts().to_dict(),
        "sampled_rows": {
            k: int(v) for k, v in sample["split"].value_counts().items()
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(manifest, indent=2))

    gaps = pairs.groupby("PLAYER_ID")["cutoff"].size()
    print(f"\ncutoffs per eligible player: median {gaps.median():.0f}, "
          f"max {gaps.max()}, mean {gaps.mean():.1f}")
    print("left-censored share of pairs:", round(pairs["left_censored"].mean(), 4))
    for h in ALL_HORIZONS:
        print(f"  h={h} available on {pairs[f'h{h}_available'].mean():.1%} of pairs")


if __name__ == "__main__":
    main()
