from __future__ import annotations

import unittest
from pathlib import Path

from my_traffic_system.api_server import _build_model_metrics_summary
from my_traffic_system.persistence import DB_PATH, SCHEMA_SQL
from my_traffic_system.persistent_inference import _normalize_large_event_density, _safe_float, _safe_int


class TrafficSystemUtilsTest(unittest.TestCase):
    def test_normalize_large_event_density_handles_percentage(self) -> None:
        self.assertAlmostEqual(_normalize_large_event_density(35), 0.35)
        self.assertAlmostEqual(_normalize_large_event_density(0.35), 0.35)
        self.assertAlmostEqual(_normalize_large_event_density(1.8), 0.018)

    def test_safe_number_parsers(self) -> None:
        self.assertEqual(_safe_int("12", 0), 12)
        self.assertEqual(_safe_int("bad", 7), 7)
        self.assertAlmostEqual(_safe_float("1.25", 0.0), 1.25)
        self.assertAlmostEqual(_safe_float("nan", 2.5), 2.5)

    def test_build_model_metrics_summary_aggregates_rows(self) -> None:
        rows = [
            {"masked_MAE": "20.0", "masked_RMSE": "30.0", "masked_MAPE": "0.10", "R2": "0.95", "EVAR": "0.94"},
            {"masked_MAE": "22.0", "masked_RMSE": "34.0", "masked_MAPE": "0.12", "R2": "0.93", "EVAR": "0.92"},
        ]
        summary = _build_model_metrics_summary(rows, Path("dummy.csv"))
        self.assertIsNotNone(summary)
        self.assertEqual(summary["num_horizons"], 2)
        self.assertAlmostEqual(summary["averages"]["masked_mae"], 21.0)
        self.assertAlmostEqual(summary["averages"]["masked_rmse"], 32.0)
        self.assertAlmostEqual(summary["last_horizon"]["r2"], 0.93)

    def test_schema_contains_required_tables(self) -> None:
        self.assertIn("prediction_record", SCHEMA_SQL)
        self.assertIn("decision_record", SCHEMA_SQL)
        self.assertIn("service_log", SCHEMA_SQL)
        self.assertTrue(str(DB_PATH).endswith("traffic_system.db"))


if __name__ == "__main__":
    unittest.main()
