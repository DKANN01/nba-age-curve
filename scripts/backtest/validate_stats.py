"""Correctness checks for the forecast-comparison tests.

``stats.py`` decides every claim the backtest makes, and the TEST split is read
exactly once, so there is no second chance to notice that a test statistic had
its sign flipped or its tail the wrong way round. Each function is therefore
checked against cases whose answer is known in advance: null data where it must
*not* reject, planted-effect data where it must, and degenerate data where the
honest answer is "no evidence" rather than a crash.

Run after any change to ``stats.py``. No project data is touched; everything
here is simulated.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts/backtest")
from stats import (  # noqa: E402
    clark_west,
    diebold_mariano,
    holm,
    model_confidence_set,
)

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


def players(n: int, prefix: str = "p") -> pd.Index:
    return pd.Index([f"{prefix}{i}" for i in range(n)], name="PLAYER_ID")


def check_diebold_mariano() -> None:
    print("\n1. Diebold-Mariano")
    rng = np.random.default_rng(1)
    n = 300
    idx = players(n)

    # Identical forecasts: zero variance, so no evidence of a difference.
    same = pd.Series(rng.normal(2.0, 0.5, n), index=idx)
    res = diebold_mariano(same, same.copy())
    check("identical losses give p=1", res.p_value == 1.0 and res.mean_diff == 0.0)

    # Planted advantage for A of 0.3 loss units, against noise of 1.0.
    base = rng.normal(2.0, 1.0, n)
    a = pd.Series(base - 0.3, index=idx)
    b = pd.Series(base, index=idx)
    res = diebold_mariano(a, b, alternative="less")
    check(
        "recovers a planted 0.30 advantage",
        res.p_value < 1e-6 and abs(res.mean_diff + 0.3) < 1e-9,
        f"diff={res.mean_diff:+.3f} p={res.p_value:.2g}",
    )

    # The reversed call must be the mirror image, not another rejection.
    rev = diebold_mariano(b, a, alternative="less")
    check(
        "reversing arguments reverses the verdict",
        rev.p_value > 0.999 and abs(rev.statistic + res.statistic) < 1e-9,
        f"p={rev.p_value:.4f}",
    )
    check(
        "'greater' is the complement of 'less'",
        abs(diebold_mariano(a, b, alternative="greater").p_value
            + res.p_value - 1.0) < 1e-12,
    )
    check(
        "two-sided is twice the smaller tail",
        abs(diebold_mariano(a, b, alternative="two-sided").p_value
            - 2 * res.p_value) < 1e-12,
    )

    # Pure noise: a one-sided test at 5% should reject about 5% of the time.
    rejects = 0
    trials = 400
    for s in range(trials):
        r = np.random.default_rng(1000 + s)
        null_a = pd.Series(r.normal(0, 1, 60), index=players(60))
        null_b = pd.Series(r.normal(0, 1, 60), index=players(60))
        rejects += diebold_mariano(null_a, null_b).p_value < 0.05
    rate = rejects / trials
    check(
        "size under the null is near nominal 5%",
        0.02 <= rate <= 0.09,
        f"{rate:.1%} of {trials}",
    )

    # Unequal index: only players present in both may contribute.
    partial = pd.Series(rng.normal(2.0, 1.0, 10), index=players(10))
    res = diebold_mariano(partial, b)
    check("misaligned series are inner-joined", res.n == 10, f"n={res.n}")

    try:
        diebold_mariano(partial.head(1), partial.head(1))
    except ValueError:
        check("one player raises rather than reporting", True)
    else:
        check("one player raises rather than reporting", False)


def check_clark_west() -> None:
    print("\n2. Clark-West")
    rng = np.random.default_rng(2)
    n = 400
    idx = players(n)

    # Nested null: the unrestricted forecast is the restricted one plus pure
    # estimation noise, so it carries no information. Its MSE is strictly
    # worse, which is exactly the bias Clark-West exists to remove.
    y = pd.Series(rng.normal(0, 1, n), index=idx)
    restricted = pd.Series(np.zeros(n), index=idx)
    noise = rng.normal(0, 0.4, n)
    unrestricted = pd.Series(noise, index=idx)

    one_cell_each = pd.Series(idx, index=idx)
    naive = diebold_mariano(
        (y - unrestricted) ** 2, (y - restricted) ** 2, alternative="less"
    )
    cw = clark_west(y, restricted, unrestricted, one_cell_each)
    check(
        "naive MSE comparison is biased against the nested model",
        naive.mean_diff > 0,
        f"unrestricted MSE is {naive.mean_diff:+.3f} worse",
    )
    check(
        "CW statistic exceeds the naive one on the same data",
        cw.statistic > -naive.statistic,
        f"cw t={cw.statistic:+.2f} vs naive t={-naive.statistic:+.2f}",
    )
    check(
        "CW does not reject when the extra terms are pure noise",
        cw.p_value > 0.05,
        f"p={cw.p_value:.3f}",
    )

    # Planted signal: the unrestricted forecast now sees half of y.
    signal = pd.Series(0.5 * y.to_numpy() + noise, index=idx)
    cw_signal = clark_west(y, restricted, signal, one_cell_each)
    check(
        "CW rejects when the unrestricted model has real information",
        cw_signal.p_value < 1e-6 and cw_signal.mean_diff > 0,
        f"diff={cw_signal.mean_diff:+.3f} p={cw_signal.p_value:.2g}",
    )

    # Hand-computed adjusted differential on three cells.
    y3 = pd.Series([1.0, 2.0, 3.0], index=players(3))
    r3 = pd.Series([0.0, 0.0, 0.0], index=players(3))
    u3 = pd.Series([0.5, 1.0, 1.5], index=players(3))
    expected = np.mean(
        [
            (yy - rr) ** 2 - (yy - uu) ** 2 + (rr - uu) ** 2
            for yy, rr, uu in zip(y3, r3, u3)
        ]
    )
    check(
        "adjusted differential matches hand arithmetic",
        abs(clark_west(y3, r3, u3, pd.Series(players(3), index=players(3)))
            .mean_diff - expected) < 1e-12,
        f"{expected:.4f}",
    )

    # Identical forecasts: every term cancels, so the differential is zero.
    res = clark_west(y, restricted, restricted.copy(), one_cell_each)
    check(
        "identical forecasts give a zero differential",
        abs(res.mean_diff) < 1e-12 and res.p_value == 1.0,
    )

    # Three cells per player, as the real cutoff x horizon grid produces. The
    # cells within a player are made perfectly correlated, so they carry no
    # more information than one cell does: n must be the number of players and
    # the standard error must match the collapsed series. Treating cells as
    # independent would shrink the SE by about sqrt(3) and silently inflate
    # every CW statistic in the report.
    cells = pd.MultiIndex.from_product(
        [players(n), (1, 2, 3)], names=["PLAYER_ID", "h"]
    )
    rep_y = pd.Series(np.repeat(y.to_numpy(), 3), index=cells)
    rep_r = pd.Series(np.repeat(restricted.to_numpy(), 3), index=cells)
    rep_u = pd.Series(np.repeat(signal.to_numpy(), 3), index=cells)
    grouped = clark_west(
        rep_y, rep_r, rep_u, pd.Series(cells.get_level_values("PLAYER_ID"), index=cells)
    )
    check(
        "duplicated cells are collapsed to one observation per player",
        grouped.n == n,
        f"n={grouped.n} from {len(cells)} cells",
    )
    check(
        "collapsing reproduces the player-level standard error",
        abs(grouped.std_error - cw_signal.std_error) < 1e-12,
        f"se={grouped.std_error:.4f}",
    )


def check_holm() -> None:
    print("\n3. Holm")
    out = holm({"a": 0.001, "b": 0.02, "c": 0.04}, alpha=0.05)
    expected = {"a": 0.003, "b": 0.04, "c": 0.04}
    ok = all(
        abs(row.p_holm - expected[row.arm]) < 1e-12 for row in out.itertuples()
    )
    check("three-test adjustment matches hand arithmetic", ok,
          ", ".join(f"{r.arm}={r.p_holm:.3f}" for r in out.itertuples()))
    check("all three reject at alpha=0.05", out["reject"].all())

    out = holm({"a": 0.001, "b": 0.30, "c": 0.04}, alpha=0.05)
    rejected = set(out.loc[out["reject"], "arm"])
    check(
        "step-down stops at the first failure",
        rejected == {"a"},
        f"rejected={sorted(rejected) or 'none'}",
    )

    out = holm({f"a{i}": 0.2 for i in range(5)}, alpha=0.05)
    check("adjusted p-values are capped at 1", out["p_holm"].max() <= 1.0)
    check("nothing rejects when nothing is significant", not out["reject"].any())

    out = holm({"a": 0.01}, alpha=0.05)
    check(
        "a single test is unadjusted",
        abs(out["p_holm"].iloc[0] - 0.01) < 1e-12 and out["reject"].iloc[0],
    )

    out = holm({"a": 0.001, "b": 0.02, "c": 0.04}, alpha=0.05)
    check(
        "adjusted p-values are monotone in the raw ones",
        out["p_holm"].is_monotonic_increasing,
    )
    check(
        "adjusted is never below raw",
        (out["p_holm"] >= out["p_raw"] - 1e-12).all(),
    )


def check_mcs() -> None:
    print("\n4. Model confidence set")
    rng = np.random.default_rng(4)
    n = 250
    idx = players(n)
    shared = rng.normal(2.0, 1.0, n)

    # Three arms that differ only by noise: none can be eliminated.
    tied = pd.DataFrame(
        {
            name: shared + rng.normal(0, 0.05, n)
            for name in ("x", "y", "z")
        },
        index=idx,
    )
    out = model_confidence_set(tied, alpha=0.10, n_bootstrap=2000)
    check(
        "tied arms all survive",
        out["in_mcs"].all(),
        ", ".join(f"{r.arm}:{r.mcs_p:.2f}" for r in out.itertuples()),
    )

    # One clear winner, two clear losers.
    separated = pd.DataFrame(
        {
            "good": shared - 0.60 + rng.normal(0, 0.10, n),
            "mid": shared + rng.normal(0, 0.10, n),
            "bad": shared + 0.60 + rng.normal(0, 0.10, n),
        },
        index=idx,
    )
    out = model_confidence_set(separated, alpha=0.10, n_bootstrap=2000)
    survivors = set(out.loc[out["in_mcs"], "arm"])
    check(
        "a dominant arm narrows the set to itself",
        survivors == {"good"},
        f"survivors={sorted(survivors) or 'none'}",
    )
    check(
        "output is ordered by mean loss",
        out["mean_loss"].is_monotonic_increasing,
        " < ".join(out["arm"]),
    )
    check(
        "reported mean losses match the input",
        np.allclose(
            out.set_index("arm")["mean_loss"].reindex(separated.columns),
            separated.mean().to_numpy(),
        ),
    )

    # A winner plus a near-tie: the set should keep both and drop the loser.
    close = pd.DataFrame(
        {
            "good": shared - 0.60 + rng.normal(0, 0.10, n),
            "also_good": shared - 0.59 + rng.normal(0, 0.10, n),
            "bad": shared + 0.60 + rng.normal(0, 0.10, n),
        },
        index=idx,
    )
    out = model_confidence_set(close, alpha=0.10, n_bootstrap=2000)
    survivors = set(out.loc[out["in_mcs"], "arm"])
    check(
        "a near-tie is not falsely separated",
        survivors == {"good", "also_good"},
        f"survivors={sorted(survivors) or 'none'}",
    )

    # Reproducibility: the seed is fixed, so two runs must agree exactly.
    first = model_confidence_set(separated, alpha=0.10, n_bootstrap=2000)
    second = model_confidence_set(separated, alpha=0.10, n_bootstrap=2000)
    check(
        "the same seed gives the same set",
        first.equals(second),
    )

    # Two identical arms: nothing to choose between them.
    pair = pd.DataFrame({"a": shared, "b": shared.copy()}, index=idx)
    out = model_confidence_set(pair, alpha=0.10, n_bootstrap=500)
    check("identical pair both survive", out["in_mcs"].all())


def main() -> None:
    print("validating scripts/backtest/stats.py on simulated data")
    check_diebold_mariano()
    check_clark_west()
    check_holm()
    check_mcs()

    print()
    if failures:
        print(f"{len(failures)} FAILED: {', '.join(failures)}")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
