"""Run a new robustness experiment. Never reads or writes the manuscript figures."""

import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from CleanMode import AkaneRepair, KalmanRepair, MTSClean, SHoTClean, SmoothRepair, SpeedRepair
import DaTSClean as core
from DaTSClean import EPSILON, GRID, LAGS, metrics, select_strategies, split_at, test_forecast

ROOT = Path(__file__).resolve().parent
CLEANERS = {
    "Akane": AkaneRepair.clean_data,
    "Kalman": KalmanRepair.clean_data,
    "MTSClean": MTSClean.clean_data,
    "SHoTClean": SHoTClean.clean_data,
    "Smooth": SmoothRepair.clean_data,
    "Speed": SpeedRepair.clean_data,
}
RATES = tuple(range(0, 71, 10))
LOSSES = ["MAE", "MAPE_pct", "MSE_x100", "RMSE"]
FIELDS = LOSSES + ["MSE", "repair_seconds", "search_seconds", "changed_rows"]


def read_series(path, layout, target):
    period = 0
    if layout == "paired":
        raw = pd.read_csv(path, header=None, dtype=float).to_numpy()
        width = (raw.shape[1] - 1) // 2
        block = raw[:, 1:1 + width]
        if not width or not np.array_equal(block, raw[:, 1 + width:]):
            raise ValueError("Expected ID followed by two identical blocks of values")
        if not (np.diff(raw[:, 0]) == 1).all():
            raise ValueError("Nonsequential row IDs")
        frame = pd.DataFrame(block, columns=[f"x{i+1}" for i in range(width)])
        target = target or frame.columns[-1]
    else:
        frame = pd.read_csv(path)
        if "date" in frame:
            dates = pd.to_datetime(frame.pop("date"), errors="raise")
            if not dates.is_monotonic_increasing or not dates.is_unique:
                raise ValueError("Expected a unique, increasing date column")
            if len(dates) > 1 and dates.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
                period = 24
        if not target:
            raise ValueError("Specify --target for a headered numeric CSV")
        frame = frame.astype(float)
    if target not in frame or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Target is missing or data contains non-finite values")
    frame.attrs["period"] = period
    return frame, target


def corruptions(train, target, seed):
    # Larger corruption levels preserve every previous affected row and perturbation.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train))
    noise = rng.normal(0, 2 * train[target].std(ddof=1), size=len(train))
    for rate in RATES:
        chosen = order[:len(train) * rate // 100]
        dirty = train.copy()
        dirty.iloc[chosen, train.columns.get_loc(target)] += noise[chosen]
        yield rate, dirty, len(chosen)


def summarize(raw, seeds):
    expected = pd.MultiIndex.from_product([seeds, RATES, [*CLEANERS, "DaTSClean"]])
    keys = pd.MultiIndex.from_frame(raw[["seed", "rate_pct", "method"]])
    if not keys.is_unique or len(keys) != len(expected) or not expected.isin(keys).all():
        raise ValueError("Missing, extra or repeated (seed, rate, method)")
    if not np.isfinite(raw[FIELDS]).all().all():
        raise ValueError("Cannot summarize incomplete measurements")
    if not (np.allclose(raw.MSE * 100, raw.MSE_x100, rtol=1e-10, atol=1e-15)
            and np.allclose(raw.RMSE ** 2, raw.MSE, rtol=1e-10, atol=1e-15)):
        raise ValueError("Inconsistent MSE, MSE_x100 and RMSE in a single run")
    per_rate = raw.groupby(["rate_pct", "method"], as_index=False)[FIELDS].mean()
    means = per_rate.groupby("method", as_index=False)[FIELDS].mean()
    return per_rate, means


def experiment(frame, target, seeds, out, *, strategy="adaptive", period=0):
    a, b = split_at(len(frame))
    train, validation, test = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    rows = []
    for seed in seeds:
        for rate, dirty, count in corruptions(train, target, seed):
            choices, seconds = select_strategies(dirty, validation, target, CLEANERS,
                                                  strategy=strategy, period=period)
            predictions = {}
            for method, choice in choices.items():
                truth, pred = test_forecast(choice, validation, test, target)
                loss = metrics(truth, pred)
                predictions[method] = pred
                rows.append(dict(seed=seed, rate_pct=rate, injected_rows=count,
                                 method=method, cleaner=choice.cleaner, model=choice.model,
                                 ratio=choice.ratio, changed_rows=choice.changed_rows,
                                 validation_mse=choice.validation_mse,
                                 validation_mae=choice.validation_mae,
                                 validation_mape_pct=choice.validation_mape * 100,
                                 period=choice.period, momentum=choice.momentum,
                                 seasonal_weight=choice.seasonal_weight,
                                 shrink_width=choice.shrink_width,
                                 MAE=loss["MAE"], MAPE_pct=100 * loss["MAPE"],
                                 MSE=loss["MSE"], MSE_x100=100 * loss["MSE"],
                                 RMSE=loss["RMSE"], repair_seconds=choice.repair_seconds,
                                 search_seconds=seconds[method]))
            batch = pd.DataFrame(dict(seed=seed, rate_pct=rate, row_index=test.index,
                                      actual=truth, **predictions))
            batch.to_csv(out / "predictions.csv.gz", mode="a", index=False,
                         header=seed == seeds[0] and rate == 0)
            print(f"{out.name}  seed={seed}  noise={rate:2d}%  "
                  f"search={seconds['DaTSClean']:.2f}s", flush=True)
    raw_path = out / "runs.csv"
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    # Derive both tables from the same saved runs, preserving full precision.
    rates, means = summarize(pd.read_csv(raw_path, float_precision="round_trip"), seeds)
    rates.to_csv(out / "by_rate.csv", index=False)
    means.to_csv(out / "averages.csv", index=False)
    print(means[["method", *LOSSES]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Defaults to public ETTh1, targeting OT")
    parser.add_argument("--layout", choices=["paired", "csv"], default="paired")
    parser.add_argument("--target", help="x1, x2, ... in paired files, required column in CSV")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--strategy", choices=["adaptive", "mse"], default="adaptive",
                        help="Adaptive downstream calibration or the previous MSE-only search")
    parser.add_argument("--period", type=int, help="Rows per cycle, 0 disables. Default 24 for hourly data")
    parser.add_argument("--out", type=Path, help="A new directory for this experiment")
    args = parser.parse_args()
    if args.input is None:
        args.input = ROOT / "datasets/ETTh1.csv"
        args.layout = "csv"
        args.target = args.target or "OT"
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds")
    frame, target = read_series(args.input, args.layout, args.target)
    a, b = split_at(len(frame))
    period = frame.attrs["period"] if args.period is None else args.period
    if args.strategy == "mse":
        period = 0
    if period < 0 or period * core.SEASON_COUNT + 1 > min(a, b-a):
        parser.error("Invalid --period for this series. Set it to 0 to disable seasonal features.")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or ROOT / "results" / f"{args.input.stem}-{stamp}"
    if out.exists():
        parser.error(f"Output already exists, choose a new directory: {out}")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out.resolve()}", flush=True)
    info = dict(source=args.input.name, sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                layout=args.layout, columns=list(frame), target=target, samples=len(frame),
                split_rows=[a, b-a, len(frame)-b], seeds=args.seeds, rates_pct=RATES,
                noise="target only, training prefix, Gaussian SD = 2 * sample SD",
                lags=LAGS, horizon=1, mape_floor=EPSILON, grid=GRID,
                strategy=args.strategy, period=period, season_count=core.SEASON_COUNT,
                calibration=(dict(momentum=core.MOMENTUM, seasonal_weights=core.SEASON_WEIGHTS,
                                  width_multipliers=core.SHRINK_WIDTHS, loss_slack=core.LOSS_SLACK)
                             if args.strategy == "adaptive" else None),
                code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [Path(__file__), Path(core.__file__),
                                       *sorted((ROOT / "CleanMode").glob("*.py"))]},
                validation="MSE" if args.strategy == "mse" else "MAPE constrained by MSE and MAE",
                local_tolerance=0.05, python=platform.python_version(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__)
    (out / "config.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    with threadpool_limits(limits=1):
        experiment(frame, target, args.seeds, out, strategy=args.strategy, period=period)


if __name__ == "__main__":
    main()

