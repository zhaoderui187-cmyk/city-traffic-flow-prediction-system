from __future__ import annotations

import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from my_traffic_system.api_server import (
    _build_model_metrics_summary,
    _get_setting,
    _normalize_llm_decision_payload,
    _reset_local_settings_cache,
)
from my_traffic_system.persistence import DB_PATH, SCHEMA_SQL, normalize_history_limit, query_history_records, record_decision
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
        self.assertIn("MAPE", summary["note"])

    def test_schema_contains_required_tables(self) -> None:
        self.assertIn("prediction_record", SCHEMA_SQL)
        self.assertIn("decision_record", SCHEMA_SQL)
        self.assertIn("service_log", SCHEMA_SQL)
        self.assertTrue(str(DB_PATH).endswith("traffic_system.db"))

    def test_normalize_history_limit_clamps_request_size(self) -> None:
        self.assertEqual(normalize_history_limit(0), 1)
        self.assertEqual(normalize_history_limit(12), 12)
        self.assertEqual(normalize_history_limit(999), 50)
        self.assertEqual(normalize_history_limit("bad"), 12)

    def test_history_records_include_decision_fallback_reason(self) -> None:
        with TemporaryDirectory() as tmpdir:
            db_root = Path(tmpdir)
            db_path = db_root / "traffic_system.db"
            with patch("my_traffic_system.persistence.DB_ROOT", db_root), patch(
                "my_traffic_system.persistence.DB_PATH",
                db_path,
            ):
                import my_traffic_system.persistence as persistence

                persistence._DATABASE_READY = False
                record_id = record_decision(
                    {"congestion_metrics": {}},
                    {
                        "success": True,
                        "llm_provider": "llm-mock-fallback",
                        "llm_model": "deepseek-chat",
                        "is_fallback": True,
                        "fallback_reason": "外部大模型不可用，已切换为本地容灾决策。",
                        "strategy_text": "测试策略",
                        "optimized_adjustments": [0.98],
                        "structured_strategy": {"command_level": "yellow"},
                    },
                )
                history = query_history_records(1)
                self.assertEqual(history["decision_records"][0]["record_id"], record_id)
                self.assertTrue(history["decision_records"][0]["is_fallback"])
                self.assertIn("本地容灾", history["decision_records"][0]["fallback_reason"])
                persistence._DATABASE_READY = False

    def test_normalize_llm_decision_payload_recovers_command_level(self) -> None:
        decision = _normalize_llm_decision_payload(
            {
                "command_level": "critical",
                "score": 82.0,
                "optimized_adjustments": [0.9, 0.86],
            },
            horizon_steps=2,
        )
        self.assertEqual(decision["command_level"], "red")
        self.assertEqual(decision["optimized_adjustments"], [0.9, 0.86])
        self.assertTrue(decision["strategy_summary"])

    def test_get_setting_reloads_local_settings_after_file_change(self) -> None:
        with TemporaryDirectory() as tmpdir:
            settings_path = Path(tmpdir) / "local_settings.json"
            settings_path.write_text(json.dumps({"CUSTOM_TEST_SETTING": "alpha"}), encoding="utf-8")

            with patch("my_traffic_system.api_server.LOCAL_SETTINGS_PATH", settings_path):
                _reset_local_settings_cache()
                self.assertEqual(_get_setting("CUSTOM_TEST_SETTING", "fallback"), "alpha")

                time.sleep(1.1)
                settings_path.write_text(json.dumps({"CUSTOM_TEST_SETTING": "beta"}), encoding="utf-8")
                self.assertEqual(_get_setting("CUSTOM_TEST_SETTING", "fallback"), "beta")
                _reset_local_settings_cache()


if __name__ == "__main__":
    unittest.main()
