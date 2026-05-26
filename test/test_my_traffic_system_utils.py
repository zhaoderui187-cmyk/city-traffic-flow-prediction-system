"""
交通系统工具函数单元测试。

本模块对 my_traffic_system 中的各类工具函数进行独立的单元测试，覆盖：
- 大型活动密度归一化函数
- 安全数字解析函数（int/float）
- 模型评估指标摘要构建函数
- 数据库 Schema 验证
- 历史记录查询限制归一化
- 决策记录持久化（含容灾回退场景）
- LLM 决策载荷归一化
- 本地设置文件热重载
"""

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
from my_traffic_system.engine import safe_float, safe_int
from my_traffic_system.persistent_inference import _normalize_large_event_density


class TrafficSystemUtilsTest(unittest.TestCase):
    """交通系统工具函数测试类。

    测试各类辅助函数的输入输出行为和边界条件。
    """

    def test_normalize_large_event_density_handles_percentage(self) -> None:
        """测试大型活动密度归一化函数对百分比值和小数值的处理。

        验证：百分比值（如 35）被除以 100；正常小数保持不变；
        超过 1.0 的值（如 1.8）被除以 100 视为百分比。
        """
        self.assertAlmostEqual(_normalize_large_event_density(35), 0.35)
        self.assertAlmostEqual(_normalize_large_event_density(0.35), 0.35)
        self.assertAlmostEqual(_normalize_large_event_density(1.8), 0.018)

    def test_safe_number_parsers(self) -> None:
        """测试安全数字解析函数的正确解析和异常回退行为。

        验证 _safe_int 和 _safe_float 在正常输入时返回正确值，
        在非法输入（如 "bad"、"nan"）时返回默认值。
        """
        self.assertEqual(safe_int("12", 0), 12)
        self.assertEqual(safe_int("bad", 7), 7)
        self.assertAlmostEqual(safe_float("1.25", 0.0), 1.25)
        self.assertAlmostEqual(safe_float("nan", 2.5), 2.5)

    def test_build_model_metrics_summary_aggregates_rows(self) -> None:
        """测试模型评估指标摘要构建函数的多行聚合能力。

        传入两行评估指标数据，验证摘要中包含正确的行数（num_horizons）、
        平均值（averages）以及最后一个时间步的指标值（last_horizon）。
        同时验证 MAPE 指标的说明性注释存在。
        """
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
        """测试数据库 Schema SQL 包含所有必需的表定义。

        验证 prediction_record、decision_record、service_log 三张表的存在性，
        以及数据库文件路径以 traffic_system.db 结尾。
        """
        self.assertIn("prediction_record", SCHEMA_SQL)
        self.assertIn("decision_record", SCHEMA_SQL)
        self.assertIn("service_log", SCHEMA_SQL)
        self.assertTrue(str(DB_PATH).endswith("traffic_system.db"))

    def test_normalize_history_limit_clamps_request_size(self) -> None:
        """测试历史记录查询限制归一化函数的截断逻辑。

        验证：0 被提升为 1；正常值 12 保持不变；999 被截断为 50；
        非法输入 "bad" 回退到默认值 12。
        """
        self.assertEqual(normalize_history_limit(0), 1)
        self.assertEqual(normalize_history_limit(12), 12)
        self.assertEqual(normalize_history_limit(999), 50)
        self.assertEqual(normalize_history_limit("bad"), 12)

    def test_history_records_include_decision_fallback_reason(self) -> None:
        """测试决策记录持久化后能正确保留容灾回退信息。

        使用临时数据库记录一条带有 is_fallback=True 的决策，然后查询历史记录，
        验证回退标识和回退原因字段被正确存储和检索。
        """
        with TemporaryDirectory() as tmpdir:
            db_root = Path(tmpdir)
            db_path = db_root / "traffic_system.db"
            with patch("my_traffic_system.persistence.DB_ROOT", db_root), patch(
                "my_traffic_system.persistence.DB_PATH",
                db_path,
            ):
                import my_traffic_system.persistence as persistence

                persistence._DATABASE_READY = False  # 重置数据库初始化状态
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
                persistence._DATABASE_READY = False  # 测试结束前重置，避免污染后续测试

    def test_normalize_llm_decision_payload_recovers_command_level(self) -> None:
        """测试 LLM 决策载荷归一化函数的命令等级恢复逻辑。

        输入 score=82.0 和 command_level="critical"，验证归一化后
        command_level 被映射为 "red"，optimized_adjustments 保持不变，
        且自动生成了 strategy_summary 文本。
        """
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
        """测试本地设置文件的热重载机制。

        先写入一个设置文件并读取值为 "alpha"，等待超过 1 秒后修改文件内容为 "beta"，
        验证 _get_setting 能检测到文件变更并返回新的值。
        """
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
