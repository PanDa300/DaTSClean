"""Downstream-aware cleaner and ratio search with a chronological holdout."""

from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

LAGS = 5
EPSILON = 1e-8
GRID = tuple(i / 10 for i in range(11))
SEASON_COUNT = 7
LOSS_SLACK = 0.02
MOMENTUM = (-0.25, 0., 0.25, 0.5, 0.75)
SEASON_WEIGHTS = (0., 0.25, 0.5, 0.75, 1.)
SHRINK_WIDTHS = (0., 0.5, 1., 1.5)


def metrics(actual, forecast):
    """Unscaled losses. MAPE is a fraction, converted to percent only in reports."""
    y, p = np.asarray(actual, float), np.asarray(forecast, float)
    if y.ndim != 1 or y.shape != p.shape or not y.size or not np.isfinite([y, p]).all():
        raise ValueError("Expected two finite 1-D arrays of the same nonzero length")
    err = np.abs(y - p)
    mse = np.mean(err ** 2)
    return dict(MAE=err.mean(), MSE=mse, RMSE=np.sqrt(mse),
                MAPE=np.mean(err / np.maximum(np.abs(y), EPSILON)))


def split_at(n):
    a, b = 3 * n // 5, 4 * n // 5
    if min(a, b - a, n - b) <= LAGS:
        raise ValueError("Each chronological block must be longer than the lag window")
    return a, b


def windows(data, target, lookback=LAGS):
    """The last input to prediction t is observation t-1, including at boundaries."""
    past = sliding_window_view(data[:-1], lookback, axis=0).transpose(0, 2, 1)
    return past, data[lookback:, target]


def features(past, target, difference):
    if difference:
        return np.diff(past, axis=1).reshape(len(past), -1), past[:, -1, target]
    return past.reshape(len(past), -1), 0.0


def trend_features(past, target, period):
    """Increments ending at t-1 and at t-period, ..., t-7*period."""
    recent = past[:, -1, target] - past[:, -2, target]
    if not period:
        return recent, 0.
    offsets = period * np.arange(1, SEASON_COUNT + 1)
    if past.shape[1] <= offsets[-1]:
        raise ValueError("Insufficient causal history for seasonal increments")
    seasonal = (past[:, -offsets, target] - past[:, -offsets-1, target]).mean(axis=1)
    return recent, seasonal


def shrink_near_zero(prediction, width):
    """Smooth shrinkage of low-amplitude forecasts. Width is fixed before testing."""
    if width == 0:
        return prediction
    return prediction * -np.expm1(-0.5 * np.square(prediction / width))


@dataclass
class Selection:
    cleaner: str
    ratio: float
    model: str
    estimator: object
    validation_mse: float
    changed_rows: int
    repair_seconds: float
    tail: np.ndarray = field(repr=False, compare=False)
    period: int = 0
    momentum: float = 0.
    seasonal_weight: float = 0.
    shrink_width: float = 0.
    validation_mae: float = np.nan
    validation_mape: float = np.nan

    def key(self):
        return self.validation_mse, self.ratio, self.cleaner, self.model

    def predict(self, past, target):
        x, offset = features(past[:, -LAGS:], target, self.model == "RidgeDiff")
        base = offset + self.estimator.predict(x)
        if self.momentum or self.seasonal_weight:
            recent, seasonal = trend_features(past, target, self.period)
            base = base + self.momentum * recent + self.seasonal_weight * seasonal
        return shrink_near_zero(base, self.shrink_width)


def fit_candidate(cleaner_name, cleaner, ratio, train, validation, target, lookback=LAGS):
    """Fit once per model on a repaired training prefix, then use observed lags."""
    start = perf_counter()
    repaired = cleaner(train.copy(), ratio)
    elapsed = perf_counter() - start
    if not (train.index.equals(repaired.index) and train.columns.equals(repaired.columns)):
        raise ValueError("A cleaner changed the index or columns")
    data = repaired.to_numpy(dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite value returned by cleaner")
    changed = np.count_nonzero((data != train.to_numpy()).any(axis=1))
    past, y = windows(data, target)
    valid_past, truth = windows(np.vstack((data[-LAGS:], validation)), target)
    models = {
        "Ridge": Ridge(alpha=1.0),
        "RidgeDiff": Ridge(alpha=1.0),
        "DecisionTree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=12, random_state=42),
    }
    candidates = []
    tail = data[-lookback:].copy()
    for name, estimator in models.items():
        x, offset = features(past, target, name == "RidgeDiff")
        estimator.fit(x, y - offset)
        item = Selection(cleaner_name, ratio, name, estimator, np.inf, int(changed), elapsed, tail)
        loss = metrics(truth, item.predict(valid_past, target))
        item.validation_mse = loss["MSE"]
        item.validation_mae = loss["MAE"]
        item.validation_mape = loss["MAPE"]
        candidates.append(item)
    return min(candidates, key=Selection.key)


def select_adaptive(shortlist, validation, target, period):
    """Select a downstream calibration on validation only, with two loss constraints."""
    candidates = []
    for item in shortlist:
        past, truth = windows(np.vstack((item.tail, validation)), target, len(item.tail))
        prediction = item.predict(past, target)
        recent, seasonal = trend_features(past, target, period)
        for momentum in MOMENTUM:
            for weight in SEASON_WEIGHTS if period else (0.,):
                adjusted = prediction + momentum * recent + weight * seasonal
                scale = np.sqrt(np.mean((adjusted - truth) ** 2))
                for multiplier in SHRINK_WIDTHS:
                    width = scale * multiplier
                    loss = metrics(truth, shrink_near_zero(adjusted, width))
                    candidates.append(replace(
                        item, period=period if weight else 0, momentum=momentum,
                        seasonal_weight=weight, shrink_width=width,
                        validation_mse=loss["MSE"], validation_mae=loss["MAE"],
                        validation_mape=loss["MAPE"]))
    mse_limit = (1 + LOSS_SLACK) * min(c.validation_mse for c in candidates)
    feasible = [c for c in candidates if c.validation_mse <= mse_limit]
    mae_limit = (1 + LOSS_SLACK) * min(c.validation_mae for c in feasible)
    return min((c for c in feasible if c.validation_mae <= mae_limit),
               key=lambda c: (c.validation_mape, c.validation_mae, c.key()))


def select_strategies(train, validation, target_col, algorithms, tolerance=0.05,
                      *, strategy="adaptive", period=0):
    """No test argument. Each fixed cleaner and the joint search share grid fits."""
    if not algorithms or "DaTSClean" in algorithms or not (1e-6 <= tolerance <= 1):
        raise ValueError("Provide named cleaners and a tolerance in [1e-6, 1]")
    if strategy not in ("adaptive", "mse") or not isinstance(period, int) or period < 0:
        raise ValueError("Unknown strategy or invalid season length")
    lookback = max(LAGS, period * SEASON_COUNT + 1) if strategy == "adaptive" else LAGS
    if min(len(train), len(validation)) < lookback:
        raise ValueError("Training and validation must each cover seven seasonal cycles plus one row")
    if not train.columns.equals(validation.columns) or not train.columns.is_unique:
        raise ValueError("The same unique columns are required for training and validation")
    target = train.columns.get_loc(target_col)
    valid = validation.to_numpy(dtype=float)
    train = train.astype(float).reset_index(drop=True)
    if (min(len(train), len(valid)) <= LAGS or not np.isfinite(train.to_numpy()).all()
            or not np.isfinite(valid).all()):
        raise ValueError("Invalid training or validation block")
    selected, seconds, cache = {}, {}, {}

    def evaluate(name, ratio):
        key = (name, round(ratio, 12))
        if key not in cache:
            choice = fit_candidate(name, algorithms[name], key[1], train, valid, target, lookback)
            cache[key] = choice
        return cache[key]

    start = perf_counter()
    for name in algorithms:
        begin = perf_counter()
        selected[name] = min((evaluate(name, r) for r in GRID), key=Selection.key)
        seconds[name] = perf_counter() - begin

    # Retain all grid incumbents even if the validation curve is not unimodal.
    for item in sorted(selected.values(), key=Selection.key)[:2]:
        left, right = max(0., item.ratio - 0.1), min(1., item.ratio + 0.1)
        while right - left > tolerance:
            lo, hi = (2 * left + right) / 3, (left + 2 * right) / 3
            if evaluate(item.cleaner, lo).key() <= evaluate(item.cleaner, hi).key():
                right = hi
            else:
                left = lo
        evaluate(item.cleaner, (left + right) / 2)
    winner = min(cache.values(), key=Selection.key)
    if strategy == "adaptive":
        # Select one candidate per cleaner, including any refinement that improved it.
        shortlist = [min((c for c in cache.values() if c.cleaner == name), key=Selection.key)
                     for name in algorithms]
        winner = select_adaptive(shortlist, valid, target, period)
    selected["DaTSClean"] = winner
    seconds["DaTSClean"] = perf_counter() - start
    return selected, seconds


def test_forecast(choice, validation, test, target_col):
    if not validation.columns.equals(test.columns):
        raise ValueError("Mismatched test columns")
    target = validation.columns.get_loc(target_col)
    lookback = max(LAGS, choice.period * SEASON_COUNT + 1)
    if len(validation) < lookback:
        raise ValueError("Insufficient validation history for the first forecast")
    observed = np.vstack((validation.to_numpy()[-lookback:], test.to_numpy()))
    past, truth = windows(observed, target, lookback)
    return truth, choice.predict(past, target)


def run_datsclean(df_dirty, df_original, target_col, algorithms_dict, search_tolerance=0.05,
                  *, strategy="adaptive", period=0):
    """Use dirty training rows only. Validation and test are clean rolling observations."""
    if not (df_dirty.index.equals(df_original.index) and df_dirty.columns.equals(df_original.columns)):
        raise ValueError("Dirty and original frames must have the same index and columns")
    a, b = split_at(len(df_dirty))
    valid = df_original.iloc[a:b]
    choices, seconds = select_strategies(df_dirty.iloc[:a], valid, target_col,
                                         algorithms_dict, search_tolerance, strategy=strategy,
                                         period=period)
    best = choices["DaTSClean"]
    truth, pred = test_forecast(best, valid, df_original.iloc[b:], target_col)
    result = metrics(truth, pred)
    result["RMSLE"] = (np.sqrt(np.mean((np.log1p(truth) - np.log1p(pred)) ** 2))
                       if min(truth.min(), pred.min()) >= 0 else np.nan)
    return {**result, "算法名称": f"DaTSClean ({best.cleaner})", "预测模型": best.model,
            "最优清洗比例(b)": best.ratio, "清洗耗时(秒)": best.repair_seconds,
            "搜索耗时(秒)": seconds["DaTSClean"], "验证集MSE": best.validation_mse,
            "strategy": strategy, "period": best.period, "momentum": best.momentum,
            "seasonal_weight": best.seasonal_weight, "shrink_width": best.shrink_width}


if __name__ == "__main__":
    # Use the same CLI for direct execution and for the numbered experiment.
    from pathlib import Path
    from runpy import run_path

    entry = Path(__file__).with_name("5.3 Performance Under Different Error Rates.py")
    run_path(str(entry), run_name="__main__")

