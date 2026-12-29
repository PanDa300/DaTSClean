"""Regression checks for the new section 5.3 pipeline. Run with unittest."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import DaTSClean as core
from check_fig56 import check_numbers

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("experiment53", ROOT / "5.3 Performance Under Different Error Rates.py")
exp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exp)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(87)
        self.frame = pd.DataFrame(rng.normal(size=(100, 2)), columns=["x", "y"])

    def test_per_observation_mape_and_zero(self):
        m = core.metrics([1, 10, 0], [2, 9, 0])
        self.assertAlmostEqual(m["MAPE"], 1.1 / 3)
        self.assertAlmostEqual(m["MAE"], 2 / 3)
        self.assertAlmostEqual(m["RMSE"] ** 2, m["MSE"])
        self.assertAlmostEqual(core.metrics([0], [1])["MAPE"], 1 / core.EPSILON)
        with self.assertRaises(ValueError):
            core.metrics([1], [np.nan])

    def test_no_future_inputs(self):
        data = self.frame.to_numpy()
        past, y = core.windows(data, 1)
        np.testing.assert_array_equal(past[:, -1], data[core.LAGS-1:-1])
        np.testing.assert_array_equal(y, data[core.LAGS:, 1])

    def test_no_test_or_training_truth_in_search(self):
        visited = []

        def cleaner(df, ratio):
            visited.append(ratio)
            self.assertEqual(len(df), 60)
            df.y = df.y * (1 - ratio)
            return df

        args = {"df_dirty": self.frame, "target_col": "y", "algorithms_dict": {"c": cleaner}}
        first = core.run_datsclean(df_original=self.frame, **args)
        self.assertEqual(len(set(visited)), len(visited))
        other = self.frame.copy()
        other.iloc[:60] += 10
        other.iloc[80:] += 100
        second = core.run_datsclean(df_original=other, **args)
        for key in ["验证集MSE", "预测模型", "最优清洗比例(b)", "算法名称"]:
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["MSE"], second["MSE"])

    def test_nested_training_noise(self):
        last = self.frame
        for rate, dirty, count in exp.corruptions(self.frame, "y", 42):
            changed = last.y != self.frame.y
            np.testing.assert_array_equal(last.y[changed], dirty.y[changed])
            np.testing.assert_array_equal(self.frame.x, dirty.x)
            self.assertEqual((dirty.y != self.frame.y).sum(), count)
            self.assertEqual(count, rate)
            last = dirty

    def test_inputs(self):
        x, target = exp.read_series(ROOT / "datasets/exchange.data", "paired", None)
        self.assertEqual((x.shape, target), ((7588, 8), "x8"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "series.csv"
            p.write_text("1,2,3\n2,3,4\n")
            with self.assertRaises(ValueError):
                exp.read_series(p, "paired", None)
            p.write_text("date,OT\n2020-01-02,2\n2020-01-01,3\n")
            with self.assertRaises(ValueError):
                exp.read_series(p, "csv", "OT")

    def test_real_cleaners_and_grid_incumbent(self):
        self.assertEqual(exp.CLEANERS["Akane"].__module__, "CleanMode.AkaneRepair")
        choices, seconds = core.select_strategies(self.frame.iloc[:60], self.frame.iloc[60:80],
                                                  "y", exp.CLEANERS, strategy="mse")
        self.assertEqual(len(choices), 7)
        for name in exp.CLEANERS:
            self.assertLessEqual(choices["DaTSClean"].validation_mse, choices[name].validation_mse)
            self.assertGreaterEqual(seconds["DaTSClean"], seconds[name])
        self.assertIn(choices["DaTSClean"].cleaner, exp.CLEANERS)

    def test_seasonal_lags_use_only_the_past(self):
        y = np.arange(250, dtype=float) ** 2
        past, truth = core.windows(y[:, None], 0, 169)
        recent, seasonal = core.trend_features(past, 0, 24)
        for row, t in enumerate(range(169, len(y))):
            self.assertEqual(truth[row], y[t])
            self.assertEqual(recent[row], y[t-1] - y[t-2])
            expected = np.mean([y[t-i] - y[t-i-1] for i in range(24, 169, 24)])
            self.assertEqual(seasonal[row], expected)
        with self.assertRaises(ValueError):
            core.trend_features(past[:, 1:], 0, 24)

    def test_adaptive_validation_and_baselines(self):
        n = 1400
        phase = np.arange(n) * 2 * np.pi / 24
        frame = pd.DataFrame({"y": np.sin(phase) + np.cos(phase * 2)})
        a, b = core.split_at(n)
        train, valid, test = frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:]
        algos = {"Smooth": exp.CLEANERS["Smooth"], "Speed": exp.CLEANERS["Speed"]}
        old, _ = core.select_strategies(train, valid, "y", algos, strategy="mse")
        new, _ = core.select_strategies(train, valid, "y", algos, period=24)
        for name in algos:
            np.testing.assert_array_equal(core.test_forecast(new[name], valid, test, "y")[1],
                                          core.test_forecast(old[name], valid, test, "y")[1])
        best = new["DaTSClean"]
        self.assertLessEqual(best.validation_mse,
                             (1 + core.LOSS_SLACK) * old["DaTSClean"].validation_mse)
        past, truth = core.windows(np.vstack((best.tail, valid.to_numpy())), 0, len(best.tail))
        loss = core.metrics(truth, best.predict(past, 0))
        for name in ("MSE", "MAE", "MAPE"):
            self.assertAlmostEqual(loss[name], getattr(best, "validation_" + name.lower()))
        before = core.test_forecast(best, valid, test, "y")[1]
        changed = test.copy()
        changed.iloc[20:] += 100
        after = core.test_forecast(best, valid, changed, "y")[1]
        np.testing.assert_array_equal(before[:21], after[:21])

    def test_hourly_period_and_shrinkage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hourly.csv"
            p.write_text("date,OT\n2020-01-01 00:00,1\n2020-01-01 01:00,2\n")
            self.assertEqual(exp.read_series(p, "csv", "OT")[0].attrs["period"], 24)
        x = np.array([-50., -1., 0., 1., 50.])
        np.testing.assert_array_equal(core.shrink_near_zero(x, 0.), x)
        y = core.shrink_near_zero(x, 1.)
        np.testing.assert_array_equal(y, -y[::-1])
        self.assertLess(y[3], x[3])
        self.assertEqual(y[4], x[4])

    def test_summary_and_audit_reject_adjustment(self):
        rows = []
        for rate in exp.RATES:
            for method in [*exp.CLEANERS, "DaTSClean"]:
                row = dict.fromkeys(exp.FIELDS, 0.)
                row.update(seed=42, rate_pct=rate, method=method, MAE=rate,
                           MSE=rate**2, MSE_x100=100 * rate**2, RMSE=rate)
                rows.append(row)
        raw = pd.DataFrame(rows)
        rates, means = exp.summarize(raw, [42])
        self.assertEqual(len(rates), 56)
        self.assertTrue((means.MAE == 35).all())
        self.assertTrue((means.RMSE == 35).all())
        for bad in [raw.iloc[:-1], pd.concat([raw, raw.iloc[:1]])]:
            with self.assertRaises(ValueError):
                exp.summarize(bad, [42])
        altered = means.copy()
        altered.loc[altered.method == "DaTSClean", "MAE"] -= 1
        with self.assertRaises(AssertionError):
            check_numbers(altered, means, exp.LOSSES)


if __name__ == "__main__":
    unittest.main()

