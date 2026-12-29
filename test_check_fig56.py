"""Regression tests for the independent Fig. 5/6 audit."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import check_fig56 as check


class AuditTests(unittest.TestCase):
    def test_strict_rank_and_display_precision(self):
        reference = check.read_csv(check.ROOT / "fig6_reference.csv").set_index("method")
        means = reference.copy()
        means.loc["DaTSClean", check.COLUMNS] += [0.00049, 0.00051, 0.000051, 0.00049]
        # Equal MAE is a tie. RMSE wins despite rounding to the same label.
        means.at["Speed", "MAE"] = means.at["DaTSClean", "MAE"]
        means.at["Speed", "RMSE"] = means.at["DaTSClean", "RMSE"] + 0.000001
        ranks = pd.DataFrame([[1] * 4], columns=check.COLUMNS)
        audited = ("ETTh1.csv", means, 0, 12.0, ranks)
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "comparison.csv"
            args = ["check_fig56.py", "example", "--output", str(output)]
            with patch("sys.argv", args), patch.object(check, "audit", return_value=audited), redirect_stdout(stdout):
                check.main()
            table = check.read_csv(output).set_index("metric")
        self.assertEqual(table.at["MAE", "rank"], 1)
        self.assertEqual(table.strict_first.to_dict(),
                         {"MAE": False, "MAPE_pct": True, "MSE_x100": True, "RMSE": True})
        self.assertEqual(table.matches_fig6_display.to_dict(),
                         {"MAE": True, "MAPE_pct": False, "MSE_x100": False, "RMSE": True})
        self.assertIn("strict first 3/4", stdout.getvalue())
        self.assertIn("display matches 2/4", stdout.getvalue())

    def test_original_forecasts_must_match_pointwise(self):
        index = pd.MultiIndex.from_tuples([(42, 0, 7), (42, 0, 8)], names=check.PREDICTION_KEYS)
        frame = pd.DataFrame(1.0, index=index, columns=["actual", *check.METHODS])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "Exchange").mkdir()
            frame.to_csv(root / "Exchange" / "predictions.csv.gz")
            frame["DaTSClean"] = 2.0
            check.check_baselines(root, "exchange.data", frame)
            for name in ["actual", *check.METHODS[1:]]:
                with self.subTest(column=name):
                    changed = frame.copy()
                    changed.at[(42, 0, 8), name] = np.nextafter(1.0, 2.0)
                    with self.assertRaisesRegex(ValueError, name):
                        check.check_baselines(root, "exchange.data", changed)
            with self.assertRaisesRegex(ValueError, "row keys"):
                check.check_baselines(root, "exchange.data", frame.iloc[::-1])
            with self.assertRaisesRegex(ValueError, "ETTh1"):
                check.check_baselines(root, "ETTh1.csv", frame)


if __name__ == "__main__":
    unittest.main()
