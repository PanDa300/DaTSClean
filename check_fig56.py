"""Independent post-run audit. Nothing in the experiment imports this module."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG6_DECIMALS = {"MAE": 3, "MAPE_pct": 3, "MSE_x100": 4, "RMSE": 3}
COLUMNS = list(FIG6_DECIMALS)
METHODS = ["DaTSClean", "Akane", "Kalman", "MTSClean", "SHoTClean", "Smooth", "Speed"]
PREDICTION_KEYS = ["seed", "rate_pct", "row_index"]


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def check_numbers(table, expected, columns):
    if not table.index.is_unique or not table.index.sort_values().equals(expected.index.sort_values()):
        raise ValueError("Unexpected, missing or duplicated entries in results")
    np.testing.assert_allclose(table.loc[expected.index, columns], expected[columns],
                               rtol=1e-10, atol=1e-15, equal_nan=False)


def check_baselines(baseline_root, source, pred):
    # The directory for exchange.data is named Exchange, including on Linux.
    stem = Path(source).stem.casefold()
    matches = [p for p in baseline_root.iterdir() if p.is_dir() and p.name.casefold() == stem]
    if len(matches) != 1:
        raise ValueError(f"Expected one original result directory for {source} under {baseline_root}")
    original = read_csv(matches[0] / "predictions.csv.gz").set_index(PREDICTION_KEYS)
    if not pred.index.equals(original.index):
        raise ValueError(f"{source}: original and current forecast row keys differ")
    for column in ["actual", *METHODS[1:]]:
        changed = pred[column].to_numpy() != original[column].to_numpy()
        if changed.any():
            key = pred.index[changed.argmax()]
            raise ValueError(f"{source}: {column} differs from original at (seed, rate_pct, row_index)={key}")


def audit(folder, data_dir, baseline_root=None):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    source = data_dir / config["source"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError(f"Source hash mismatch for {source}")
    if config["layout"] == "paired":
        target = pd.read_csv(source, header=None)[int(config["target"][1:])]
    else:
        target = pd.read_csv(source)[config["target"]]
    truth = target.iloc[4 * len(target) // 5:]
    seeds = config["seeds"]
    idx = pd.MultiIndex.from_product([seeds, range(0, 71, 10), truth.index])
    pred = read_csv(folder / "predictions.csv.gz").set_index(PREDICTION_KEYS)
    if not pred.index.equals(idx) or not np.isfinite(pred.to_numpy()).all():
        raise ValueError("Missing, out-of-order or invalid forecast rows")
    np.testing.assert_array_equal(pred.actual, np.tile(truth, len(seeds) * 8))
    if baseline_root is not None:
        check_baselines(baseline_root, config["source"], pred)
    runs = read_csv(folder / "runs.csv").set_index(["seed", "rate_pct", "method"])
    checks = []
    for (seed, rate), group in pred.groupby(level=[0, 1]):
        y = group.actual.to_numpy()
        for method in METHODS:
            errors = group[method].to_numpy() - y
            mse = np.dot(errors, errors) / len(y)
            ape = abs(errors) / np.maximum(abs(y), config["mape_floor"])
            checks.append(dict(seed=seed, rate_pct=rate, method=method, MAE=abs(errors).mean(),
                               MAPE_pct=100 * ape.mean(), MSE=mse, MSE_x100=mse * 100,
                               RMSE=np.sqrt(mse)))
    calc = pd.DataFrame(checks).set_index(runs.index.names)
    losses = [*COLUMNS, "MSE"]
    check_numbers(runs, calc, losses)
    rates = read_csv(folder / "by_rate.csv").set_index(["rate_pct", "method"])
    check_numbers(rates, calc.groupby(level=[1, 2]).mean(), losses)
    means = read_csv(folder / "averages.csv").set_index("method")
    check_numbers(means, calc.groupby(level="method").mean(), losses)
    nonzero = pred.actual != 0
    diagnostic = 100 * abs((pred.DaTSClean[nonzero] - pred.actual[nonzero])
                           / pred.actual[nonzero]).mean()
    seed_ranks = calc.groupby(level=["seed", "method"]).mean().groupby(level="seed").rank(method="min")
    seed_ranks = seed_ranks.xs("DaTSClean", level="method")
    return config["source"], means, int((truth == 0).sum()), diagnostic, seed_ranks


def gap(series):
    fixed = series.drop("DaTSClean")
    best = fixed.min()
    gain = 100 * (1 - series["DaTSClean"] / best) if best else np.nan
    return fixed.idxmin(), best, gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--baseline-root", type=Path,
                        help="Compare all six fixed methods point by point with original results under this directory")
    parser.add_argument("--output", type=Path, default=ROOT / "results/fig6_comparison.csv")
    args = parser.parse_args()
    reference = read_csv(ROOT / "fig6_reference.csv").set_index("method")
    rows = []
    for folder in args.folders:
        source, means, zeros, diagnostic, seed_ranks = audit(folder, args.data_dir, args.baseline_root)
        dataset_rows = []
        for key in COLUMNS:
            value = means.at["DaTSClean", key]
            ref = reference.at["DaTSClean", key]
            name, best, gain = gap(means[key])
            digits = FIG6_DECIMALS[key]
            dataset_rows.append(dict(
                source=source, metric=key, fig6_value=ref, actual=value,
                rank=int(means[key].rank(method="min")["DaTSClean"]),
                first_place_seeds=int((seed_ranks[key] == 1).sum()),
                seed_count=len(seed_ranks),
                best_fixed=name, best_fixed_value=best,
                gain_vs_best_fixed_pct=gain, fig6_gain_pct=gap(reference[key])[2],
                zero_targets=zeros,
                diagnostic_MAPE_nonzero_pct=diagnostic if key == "MAPE_pct" else None,
                strict_first=bool(value < best),
                matches_fig6_display=f"{value:.{digits}f}" == f"{ref:.{digits}f}",
            ))
        rows.extend(dataset_rows)
        wins = sum(row["strict_first"] for row in dataset_rows)
        matches = sum(row["matches_fig6_display"] for row in dataset_rows)
        baseline_info = ", 6/6 baselines unchanged" if args.baseline_root is not None else ""
        print(f"{source}: verified predictions, per-rate results and averages{baseline_info}. "
              f"DaTSClean strict first {wins}/{len(COLUMNS)}, Fig. 6 display matches {matches}/{len(COLUMNS)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

