import importlib.util
import sys
import types
import unittest

import numpy as np

# หากเครื่อง local (เช่น .venv) ไม่ได้ติดตั้ง scikit-learn (ใช้เฉพาะบน Kaggle)
# ให้สร้าง stub ของ sklearn.metrics เพื่อทดสอบ logic จริงของ rice/src/metrics.py ด้วย numpy
if importlib.util.find_spec("sklearn") is None:
    sklearn_mod = types.ModuleType("sklearn")
    sklearn_metrics_mod = types.ModuleType("sklearn.metrics")

    def _mae(y_true, y_pred):
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    def _mse(y_true, y_pred):
        return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))

    def _r2(y_true, y_pred):
        y_t = np.asarray(y_true, dtype=float)
        y_p = np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    sklearn_metrics_mod.mean_absolute_error = _mae
    sklearn_metrics_mod.mean_squared_error = _mse
    sklearn_metrics_mod.r2_score = _r2
    sklearn_mod.metrics = sklearn_metrics_mod
    sys.modules["sklearn"] = sklearn_mod
    sys.modules["sklearn.metrics"] = sklearn_metrics_mod

from rice.src.metrics import calculate_metrics, compute_intake_arrays

HAS_FULL_STACK = all(
    importlib.util.find_spec(pkg) is not None for pkg in ("pandas", "tensorflow")
)


class TestMetrics(unittest.TestCase):
    def test_zero_remaining_and_negative_prediction_clipping(self):
        # เคส 1: actual=0 (กินหมดจาน), pred=-10 (ทายติดลบ) -> clip pred เป็น 0 -> Intake_Error=0%
        # เคส 2: actual=50, initial=100, pred=120 (ทายเกิน initial) -> clip pred เป็น 100 -> Intake_Error=50%, bias=-50%
        # เคส 3: actual=160, initial=150 (remaining > initial) -> Actual_Intake=0%, pred=150 -> Intake_Error=0%
        actual = [0.0, 50.0, 160.0]
        pred = [-10.0, 120.0, 150.0]
        initial = [150.0, 100.0, 150.0]

        metrics = calculate_metrics(actual, pred, initial_labels=initial)

        self.assertFalse(np.isnan(metrics["mape"]))
        self.assertFalse(np.isnan(metrics["wape"]))
        self.assertAlmostEqual(metrics["wape"], (10.0 + 70.0 + 10.0) / 210.0 * 100.0, places=4)

        self.assertAlmostEqual(metrics["intake_mae_pct"], 50.0 / 3.0, places=4)
        self.assertAlmostEqual(metrics["intake_bias_pct"], -50.0 / 3.0, places=4)
        self.assertAlmostEqual(metrics["intake_acc_within_10pct"], 2 / 3 * 100.0, places=4)
        self.assertAlmostEqual(metrics["intake_acc_within_15pct"], 2 / 3 * 100.0, places=4)

    def test_all_zero_actual_does_not_divide_by_zero(self):
        actual = [0.0, 0.0]
        pred = [0.0, 5.0]
        initial = [150.0, 150.0]

        metrics = calculate_metrics(actual, pred, initial_labels=initial)
        self.assertEqual(metrics["mape"], 0.0)
        self.assertEqual(metrics["wape"], 0.0)
        self.assertEqual(metrics["acc_within_10pct"], 0.0)
        self.assertEqual(metrics["acc_within_15pct"], 0.0)
        self.assertGreater(metrics["intake_mae_pct"], 0.0)

    def test_compute_intake_arrays_bounds(self):
        intake = compute_intake_arrays([0.0, 180.0], [-15.0, 200.0], [150.0, 150.0])
        self.assertTrue(np.all(intake["actual_intake_pct"] >= 0.0))
        self.assertTrue(np.all(intake["actual_intake_pct"] <= 100.0))
        self.assertTrue(np.all(intake["pred_intake_pct"] >= 0.0))
        self.assertTrue(np.all(intake["pred_intake_pct"] <= 100.0))
        self.assertEqual(intake["pred_intake_pct"][0], 100.0)
        self.assertEqual(intake["pred_intake_pct"][1], 0.0)


@unittest.skipUnless(HAS_FULL_STACK, "pandas/tensorflow not installed in local venv (runs on Kaggle)")
class TestEvaluationAndDatasets(unittest.TestCase):
    def test_save_prediction_table_and_stratified_errors(self):
        import os
        import tempfile
        import pandas as pd
        from rice.src import evaluate

        actual = [0.0, 45.0, 90.0, 130.0]
        pred = [-5.0, 50.0, 80.0, 140.0]
        initial = [150.0, 150.0, 150.0, 150.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            pred_csv = os.path.join(tmpdir, "preds.csv")
            strat_csv = os.path.join(tmpdir, "strat.csv")

            evaluate.save_prediction_table(actual, pred, initial_labels=initial, save_path=pred_csv)
            df_pred = pd.read_csv(pred_csv)
            self.assertEqual(df_pred.loc[0, "Pred_Intake_Pct"], 100.0)
            self.assertEqual(df_pred.loc[0, "Intake_Error_Pct"], 0.0)

            df_strat = evaluate.calculate_stratified_errors(
                actual, pred, initial_labels=initial, save_path=strat_csv
            )
            for col in ["wape", "intake_mae_pct", "intake_acc_within_10pct", "intake_acc_within_15pct"]:
                self.assertIn(col, df_strat.columns)


if __name__ == "__main__":
    unittest.main()
