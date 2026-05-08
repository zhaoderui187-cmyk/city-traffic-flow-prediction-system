from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["LLM_FORCE_MOCK"] = "1"

from fastapi.testclient import TestClient

import my_traffic_system.persistence as persistence
from my_traffic_system.api_server import app


class TrafficSystemApiIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.predict_payload = {
            "model_name": "AGCRN",
            "weights_path": "my_traffic_system/weights/agcrn_pemsd4_latest.m",
            "config_json_path": "my_traffic_system/weights/agcrn_pemsd4_latest.json",
            "generator_params": {
                "rainfall_mm": 8,
                "large_event_density": 0.25,
                "holiday_factor": 0.05,
            },
            "traffic_context": {
                "congestion_index": 6.2,
                "avg_speed_kmh": 25.0,
                "queue_length": 160,
                "intersection_saturation": 1.08,
                "incident_count": 1,
                "peak_period": "evening",
            },
            "dataset_name": "PEMSD4",
            "sample_offset": 2,
            "horizon_steps": 12,
            "single_step": False,
        }

    def test_predict_endpoint_returns_complete_payload(self) -> None:
        response = self.client.post("/api/predict", json=self.predict_payload)
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["model_name"], "AGCRN")
        self.assertIn("predictions", payload)
        self.assertIn("kpi_snapshot", payload)
        self.assertIn("model_metrics", payload)
        self.assertIn("prediction_record_id", payload)

    def test_predict_endpoint_cache_hit(self) -> None:
        first = self.client.post("/api/predict", json=self.predict_payload)
        self.assertEqual(first.status_code, 200, first.text)
        second = self.client.post("/api/predict", json=self.predict_payload)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertTrue(second.json()["cache_hit"])

    def test_llm_decision_returns_mock_strategy(self) -> None:
        request_payload = {
            "congestion_metrics": {
                "veh_per_hour": 2500,
                "avg_speed_kmh": 22.4,
                "pressure_score": 0.66,
            },
            "predicted_series": [220, 228, 235, 240, 245, 248],
            "horizon_steps": 6,
            "include_prompt_preview": False,
        }
        response = self.client.post("/api/llm_decision", json=request_payload)
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload["success"])
        self.assertIn("strategy_text", payload)
        self.assertIn("optimized_adjustments", payload)
        self.assertIn("decision_record_id", payload)

    def test_history_endpoint_returns_empty_lists_for_empty_database(self) -> None:
        with TemporaryDirectory() as tmpdir:
            db_root = Path(tmpdir)
            db_path = db_root / "traffic_system.db"
            with patch.object(persistence, "DB_ROOT", db_root), patch.object(persistence, "DB_PATH", db_path):
                persistence._DATABASE_READY = False
                response = self.client.get("/api/history")
                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertTrue(payload["success"])
                self.assertEqual(payload["prediction_records"], [])
                self.assertEqual(payload["decision_records"], [])
                self.assertEqual(payload["service_logs"], [])
                persistence._DATABASE_READY = False

    def test_history_endpoint_returns_persisted_summaries(self) -> None:
        with TemporaryDirectory() as tmpdir:
            db_root = Path(tmpdir)
            db_path = db_root / "traffic_system.db"
            with patch.object(persistence, "DB_ROOT", db_root), patch.object(persistence, "DB_PATH", db_path):
                persistence._DATABASE_READY = False
                predict_response = self.client.post("/api/predict", json=self.predict_payload)
                self.assertEqual(predict_response.status_code, 200, predict_response.text)
                prediction_record_id = predict_response.json()["prediction_record_id"]

                decision_response = self.client.post(
                    "/api/llm_decision",
                    json={
                        "congestion_metrics": {
                            "veh_per_hour": 2500,
                            "avg_speed_kmh": 22.4,
                            "pressure_score": 0.66,
                        },
                        "predicted_series": [220, 228, 235, 240, 245, 248],
                        "horizon_steps": 6,
                    },
                )
                self.assertEqual(decision_response.status_code, 200, decision_response.text)
                decision_record_id = decision_response.json()["decision_record_id"]

                history_response = self.client.get("/api/history?limit=12")
                self.assertEqual(history_response.status_code, 200, history_response.text)
                history_payload = history_response.json()

                prediction_ids = {item["record_id"] for item in history_payload["prediction_records"]}
                decision_ids = {item["record_id"] for item in history_payload["decision_records"]}
                self.assertIn(prediction_record_id, prediction_ids)
                self.assertIn(decision_record_id, decision_ids)
                self.assertNotIn("request_payload", history_payload["prediction_records"][0])
                self.assertNotIn("request_payload", history_payload["decision_records"][0])
                persistence._DATABASE_READY = False

    def test_history_endpoint_clamps_large_limit(self) -> None:
        response = self.client.get("/api/history?limit=999")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertLessEqual(len(payload["prediction_records"]), 50)
        self.assertLessEqual(len(payload["decision_records"]), 50)
        self.assertLessEqual(len(payload["service_logs"]), 50)


if __name__ == "__main__":
    unittest.main()
