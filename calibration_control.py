"""Give fixed cleaners the same forecast calibration as adaptive DaTSClean.

Rebuild their original, validation-selected fits. Their uncalibrated predictions
must match the saved predictions exactly. All model selection precedes scoring.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import DaTSClean as core
from check_fig56 import COLUMNS, ROOT, audit, read_csv

spec = importlib.util.spec_from_file_location("experiment53", ROOT / "5.3 Performance Under Different Error Rates.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)


def replay(original, out, data_dir, period):
    info = json.loads((original / "config.json").read_text(encoding="utf-8"))
    frame, target = exp.read_series(data_dir / info["source"], info["layout"], info["target"])
    lookback = max(core.LAGS, core.SEASON_COUNT * period + 1)
    a, b = core.split_at(len(frame))
    train, valid, test = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
    reference = read_csv(original / "runs.csv").set_index(["seed", "rate_pct", "method"])
    original_predictions = read_csv(original / "predictions.csv.gz").set_index(["seed", "rate_pct"])
    rows, batches = [], []
    for seed in info["seeds"]:
        for rate, dirty, _ in exp.corruptions(train, target, seed):
            forecasts = {}
            for method, clean in exp.CLEANERS.items():
                ref = reference.loc[(seed, rate, method)]
                item = core.fit_candidate(method, clean, ref.ratio, dirty, valid.to_numpy(),
                                          frame.columns.get_loc(target), lookback)
                if item.model != ref.model or not np.isclose(item.validation_mse, ref.validation_mse,
                                                              rtol=1e-10, atol=1e-15):
                    raise ValueError(f"Cannot replay {method} on seed {seed} rate {rate}")
                calibrated = core.select_adaptive([item], valid.to_numpy(),
                                                  frame.columns.get_loc(target), period)
                truth, pred = core.test_forecast(calibrated, valid, test, target)
                np.testing.assert_array_equal(core.test_forecast(item, valid, test, target)[1],
                                              original_predictions.loc[(seed, rate), method].to_numpy())
                forecasts[method] = pred
                loss = core.metrics(truth, pred)
                rows.append(dict(seed=seed, rate_pct=rate, method=method,
                                 ratio=ref.ratio, model=item.model, momentum=calibrated.momentum,
                                 seasonal_weight=calibrated.seasonal_weight, period=calibrated.period,
                                 shrink_width=calibrated.shrink_width, MAE=loss["MAE"],
                                 MAPE_pct=100*loss["MAPE"], MSE_x100=100*loss["MSE"], RMSE=loss["RMSE"]))
            batches.append(pd.DataFrame(dict(seed=seed, rate_pct=rate, row_index=test.index,
                                             actual=truth, **forecasts)))
        print(f"{original.name}: replayed six fixed cleaners on seed {seed}", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "runs.csv", index=False)
    pd.concat(batches, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    return control_means(table)


def control_means(table):
    # Match the main experiment's aggregation order even for bit-identical forecasts.
    rates = table.groupby(["rate_pct", "method"], as_index=False)[COLUMNS].mean()
    return rates.groupby("method")[COLUMNS].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, nargs="?",
                        help="Original run, if available, for a separate pointwise baseline check")
    parser.add_argument("adaptive", type=Path, help="New seven-method run with six fixed baselines")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output directory")
    config = json.loads((args.adaptive / "config.json").read_text(encoding="utf-8"))
    if config.get("strategy") != "adaptive":
        parser.error("Expected an adaptive experiment")
    if args.original:
        audit(args.original, args.data_dir)
        old = json.loads((args.original / "config.json").read_text(encoding="utf-8"))
        for key in ("source", "sha256", "target", "layout", "seeds", "mape_floor", "split_rows"):
            if old[key] != config[key]:
                parser.error(f"Incompatible {key} in original run")
    baseline_root = args.original.parent if args.original else None
    _, main_means, *_ = audit(args.adaptive, args.data_dir, baseline_root)
    with threadpool_limits(limits=1):
        methods = replay(args.original or args.adaptive, args.out, args.data_dir, config["period"])
    methods.loc["DaTSClean"] = main_means.loc["DaTSClean", COLUMNS]
    methods.to_csv(args.out / "comparison.csv")
    print(methods.to_string())


if __name__ == "__main__":
    main()

