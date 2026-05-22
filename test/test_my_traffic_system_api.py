"""
交通系统 API 接口集成测试。

本模块对 my_traffic_system.api_server 提供的 FastAPI 接口进行端到端测试，
覆盖以下场景：
- /api/predict  预测接口：正常响应与缓存命中
- /api/llm_decision  大模型决策接口：返回 mock 策略
- /api/history  历史记录接口：空数据库、有数据、限制返回条数

测试运行前设置 LLM_FORCE_MOCK=1 环境变量，强制使用本地 mock 策略
而非真实的大模型 API 调用。
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["LLM_FORCE_MOCK"] = "1"  # 强制使用 mock LLM 后端，避免测试时调用真实 API

from fastapi.testclient import TestClient

import my_traffic_system.persistence as persistence
from my_traffic_system.api_server import app


class TrafficSystemApiIntegrationTest(unittest.TestCase):
    """交通系统 API 集成测试类。

    使用 FastAPI 的 TestClient 进行 HTTP 级别的接口测试，
    在 setUpClass 中初始化客户端和通用的预测请求载荷。
    """

    @classmethod
    def setUpClass(cls) -> None:
        """类级别初始化：创建测试客户端并定义标准预测请求载荷。"""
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
        """测试 /api/predict 接口返回完整的响应载荷。

        验证响应状态码为 200，且返回数据中包含 success、model_name、
        predictions、kpi_snapshot、model_metrics、prediction_record_id 等字段。
        """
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
        """测试 /api/predict 接口的缓存命中机制。

        连续发送两次相同的预测请求，验证第二次请求返回 cache_hit=True。
        """
        first = self.client.post("/api/predict", json=self.predict_payload)
        self.assertEqual(first.status_code, 200, first.text)
        second = self.client.post("/api/predict", json=self.predict_payload)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertTrue(second.json()["cache_hit"])

    def test_llm_decision_returns_mock_strategy(self) -> None:
        """测试 /api/llm_decision 接口在 mock 模式下返回决策策略。

        验证响应中包含 strategy_text（策略文本）、optimized_adjustments（优化调整量）
        和 decision_record_id（决策记录 ID）等字段。
        """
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
        """测试 /api/history 接口在空数据库下返回空列表。

        使用临时目录创建独立的数据库文件，验证三个历史记录列表均为空。
        """
        with TemporaryDirectory() as tmpdir:
            db_root = Path(tmpdir)
            db_path = db_root / "traffic_system.db"
            with patch.object(persistence, "DB_ROOT", db_root), patch.object(persistence, "DB_PATH", db_path):
                persistence._DATABASE_READY = False  # 重置数据库状态，确保下次访问时重新初始化
                response = self.client.get("/api/history")
                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertTrue(payload["success"])
                self.assertEqual(payload["prediction_records"], [])
                self.assertEqual(payload["decision_records"], [])
                self.assertEqual(payload["service_logs"], [])
                persistence._DATABASE_READY = False

    def test_history_endpoint_returns_persisted_summaries(self) -> None:
        """测试 /api/history 接口能返回已持久化的预测和决策记录摘要。

        流程：先发送预测请求 → 发送决策请求 → 查询历史记录，
        验证返回的记录中包含对应的 record_id，且不包含敏感的 request_payload 字段。
        """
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
        """测试 /api/history 接口对过大的 limit 参数进行截断。

        请求 limit=999，验证返回的各类记录数均不超过 50 条。
        """
        response = self.client.get("/api/history?limit=999")
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertLessEqual(len(payload["prediction_records"]), 50)
        self.assertLessEqual(len(payload["decision_records"]), 50)
        self.assertLessEqual(len(payload["service_logs"]), 50)


if __name__ == "__main__":
    unittest.main()
