"""
LLM 本地容灾决策模块。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

import numpy as np

from my_traffic_system.llm.prompt_builder import (
    COMMAND_LEVEL_LABELS,
    VALID_COMMAND_LEVELS,
    COMMAND_LEVEL_ALIASES,
)

LOGGER = logging.getLogger("my_traffic_system.llm.mock_decision")


def estimate_congestion_score(congestion_metrics: Dict[str, Any]) -> float:
    """估算拥堵评分（0-1，越高越拥堵）。"""
    congestion_index = float(congestion_metrics.get("congestion_index", 0.5))
    avg_speed = float(congestion_metrics.get("avg_speed_kmh", 40))
    queue_length = float(congestion_metrics.get("queue_length", 0))

    # 归一化各指标
    speed_score = max(0, min(1, (60 - avg_speed) / 40))  # 20km/h -> 1.0, 60km/h -> 0.0
    queue_score = max(0, min(1, queue_length / 100))

    # 加权平均
    score = 0.4 * congestion_index + 0.3 * speed_score + 0.3 * queue_score
    return float(np.clip(score, 0.0, 1.0))


def command_level_from_score(score: float) -> str:
    """根据拥堵评分确定响应等级。"""
    if score >= 0.8:
        return "red"
    elif score >= 0.6:
        return "orange"
    elif score >= 0.4:
        return "yellow"
    else:
        return "green"


def normalize_command_level(raw: str) -> str:
    """规范化命令等级（支持中英文别名）。"""
    raw = raw.strip().lower()
    if raw in VALID_COMMAND_LEVELS:
        return raw
    return COMMAND_LEVEL_ALIASES.get(raw, "green")


def build_adjustments(horizon_steps: int, congestion_score: float) -> List[float]:
    """根据拥堵程度生成调整系数序列。"""
    # 拥堵程度越高，削减系数越低
    base = max(0.70, min(0.98, 1.0 - congestion_score * 0.3))
    adjustments = []
    for i in range(horizon_steps):
        # 随时间略微增加（假设拥堵会缓解）
        factor = min(1.0, base + i * 0.01)
        adjustments.append(round(factor, 2))
    return adjustments


def mock_traffic_commander_decision(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
    model_name: str,
    api_key_configured: bool,
    fallback_reason: str = "",
) -> Dict[str, Any]:
    """本地容灾决策：基于规则引擎生成交通管控策略。"""
    score = estimate_congestion_score(congestion_metrics)
    level = command_level_from_score(score)
    label = COMMAND_LEVEL_LABELS.get(level, level)

    # 策略文本
    strategy_summary = f"当前拥堵评分为 {score:.2f}，响应等级为{label}。"
    if level == "green":
        strategy_summary += "交通状况良好，建议保持常规信号配时。"
    elif level == "yellow":
        strategy_summary += "交通流量上升，建议关注重点路口并适当调整信号周期。"
    elif level == "orange":
        strategy_summary += "交通拥堵明显，建议启用潮汐车道和路径分流。"
    else:
        strategy_summary += "交通严重拥堵，建议启动应急响应，加强现场指挥。"

    action_plan = [
        "优化重点路口信号配时，延长绿灯时间",
        "启用可变车道，增加通行能力",
        "发布绕行建议，引导车流分散",
    ]
    public_guidance = [
        "建议驾驶员提前规划路线，避开拥堵路段",
        "鼓励使用公共交通出行",
    ]
    risk_controls = [
        "加强事故快速处理，减少二次拥堵",
        "部署移动应急力量，随时响应突发情况",
    ]

    adjustments = build_adjustments(horizon_steps, score)

    return {
        "provider": "local_mock",
        "model": f"rule_engine_{model_name}",
        "api_key_configured": api_key_configured,
        "is_fallback": True,
        "fallback_reason": fallback_reason,
        "decision": {
            "command_level": level,
            "strategy_summary": strategy_summary,
            "action_plan": action_plan,
            "public_guidance": public_guidance,
            "risk_controls": risk_controls,
            "optimized_adjustments": adjustments,
            "score": round(score, 3),
        },
    }
