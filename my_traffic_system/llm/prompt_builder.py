"""
LLM 提示词构建模块。
"""
from __future__ import annotations

import json
from typing import Any, Dict


# 交通指挥响应等级
VALID_COMMAND_LEVELS = {"green", "yellow", "orange", "red"}
COMMAND_LEVEL_LABELS = {"green": "绿色", "yellow": "黄色", "orange": "橙色", "red": "红色"}
COMMAND_LEVEL_ALIASES = {
    "绿色": "green", "绿": "green", "正常": "green",
    "黄色": "yellow", "黄": "yellow", "关注": "yellow",
    "橙色": "orange", "橙": "orange", "严重": "orange",
    "红色": "red", "红": "red", "最高": "red",
}
PEAK_PERIOD_LABELS = {
    "morning_peak": "早高峰", "evening_peak": "晚高峰",
    "night_window": "夜间时段", "flat_period": "平峰时段",
}


def peak_period_label(value: Any) -> str:
    """高峰时段标识转中文标签。"""
    raw_value = str(value or "当前时段").strip()
    return PEAK_PERIOD_LABELS.get(raw_value, raw_value or "当前时段")


def localize_congestion_metrics(congestion_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """将拥堵指标中的英文字段本地化为中文。"""
    localized_metrics = dict(congestion_metrics)
    if "peak_period" in localized_metrics:
        localized_metrics["peak_period"] = peak_period_label(localized_metrics.get("peak_period"))
    return localized_metrics


def infer_horizon_steps(request) -> int:
    """推断预测步数：优先从 predicted_series 形状推断，其次用 horizon_steps 参数。"""
    import numpy as np
    if request.predicted_series is not None:
        array = np.asarray(request.predicted_series, dtype=float)
        if array.ndim >= 1 and array.shape[0] > 0:
            return int(array.shape[0])
    if request.horizon_steps is not None and int(request.horizon_steps) > 0:
        return int(request.horizon_steps)
    return 2


def build_traffic_commander_prompt(
    congestion_metrics: Dict[str, Any],
    horizon_steps: int,
) -> Dict[str, str]:
    """构建发送给 LLM 的交通指挥提示词（system_prompt + user_prompt）。"""
    system_prompt = (
        "你是城市交通指挥调度专家。"
        "请根据短时拥堵指标，生成谨慎、可执行的交通疏导方案。"
        "优先考虑信号配时、潮汐车道、路径分流、重点路口值守、施工绕行和公交优先。"
        "只返回严格 JSON，不要使用 Markdown，也不要添加解释性前缀。"
        "JSON 必须包含 command_level、strategy_summary、action_plan、public_guidance、risk_controls 和 optimized_adjustments。"
        "除 JSON 字段名和 command_level 枚举值外，所有面向用户的文本值都必须使用简体中文，不要输出英文句子或英文栏目标签。"
        "速度单位写作"公里/小时"，流量单位写作"辆/小时"。"
        f"optimized_adjustments 必须是长度为 {horizon_steps} 的数组，"
        "每个值在 0.70 到 1.00 之间，表示对预测交通曲线的削减系数。"
    )
    user_prompt = (
        "当前拥堵指标 JSON：\n"
        f"{json.dumps(congestion_metrics, ensure_ascii=False, indent=2)}\n\n"
        "请生成交通管控策略，并为预测时段提供 optimized_adjustments。\n"
        "要求：\n"
        "1. command_level 只能是 green、yellow、orange、red 之一。\n"
        "2. strategy_summary 使用 3 到 5 句简体中文。\n"
        "3. action_plan、public_guidance、risk_controls 各 2 到 4 条。\n"
        f"4. optimized_adjustments 长度必须为 {horizon_steps}，每个值在 0.70 到 1.00 之间。\n"
    )
    return {"system": system_prompt, "user": user_prompt}
