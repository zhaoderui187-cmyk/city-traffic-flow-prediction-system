"""
持久化推理引擎模块。

本模块提供 PersistentInferenceEngine 类，在首次请求时加载 PyTorch 模型和数据集，
后续请求直接复用已加载的模型和测试数据，避免重复初始化开销。

核心功能：
1. 持久化模型推理：支持单步和多步预测，自动进行 scaler 逆变换。
2. 场景参数注入：根据降雨量、大型活动密度、假期因子等外部条件调整输入窗口。
3. 交通上下文感知：结合拥堵指数、平均车速、排队长度等指标构建压力评分。
4. 空间热力图：为每个传感器节点计算注意力分数和热点评分。
5. KPI 快照：估算每小时车辆数、平均车速、碳排放等关键绩效指标。
6. 响应缓存：基于请求参数的 JSON 签名实现 LRU 缓存。

PersistentEngineManager 作为引擎管理器，确保同一模型/数据集/权重组合只初始化一次。
"""
from __future__ import annotations

import json
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from my_traffic_system.engine import Batch, ConfigParser, REPO_ROOT, get_dataset, get_model, safe_float, safe_int


# 模块级日志记录器
LOGGER = logging.getLogger("my_traffic_system.persistent_inference")


def _normalize_large_event_density(value: float) -> float:
    """将大型活动密度值规范化到 [0, 1] 范围，支持百分比输入（如 30 表示 30%）。"""
    value = float(value)
    if value > 1.0:
        value = value / 100.0
    return float(np.clip(value, 0.0, 1.0))


def _pct_change(current: float, baseline: float) -> float:
    """计算百分比变化率：(current - baseline) / baseline * 100，baseline 近零时返回 0。"""
    if not np.isfinite(current) or not np.isfinite(baseline) or abs(baseline) < 1e-6:
        return 0.0
    return float((current - baseline) / baseline * 100.0)


def _clip01(value: float) -> float:
    """将值裁剪到 [0, 1] 范围。"""
    return float(np.clip(value, 0.0, 1.0))


def _json_signature(payload: Dict[str, Any]) -> str:
    """生成请求参数的 JSON 签名（排序键名以保证确定性），用作缓存键。"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _resolve_device_from_config(config: ConfigParser) -> torch.device:
    """从配置中解析 PyTorch 设备（CPU 或 CUDA）。"""
    device = config.get("device", torch.device("cpu"))
    if isinstance(device, torch.device):
        return device
    return torch.device(str(device))


def _stringify_timestamp(value: Any) -> str:
    """将时间戳值格式化为 ISO 8601 字符串（含 Z 后缀）。"""
    text = str(value).replace(" ", "T")
    return text if text.endswith("Z") else f"{text}Z"


def _load_time_slots_from_dyna(dataset_name: str) -> List[str]:
    """从 .dyna 文件中加载去重的时间槽列表，作为数据集时间戳的备用来源。"""
    dyna_path = REPO_ROOT / "raw_data" / dataset_name / f"{dataset_name}.dyna"
    if not dyna_path.exists():
        return []
    dyna_df = pd.read_csv(dyna_path, usecols=["time"])
    ordered_times = dyna_df["time"].drop_duplicates().tolist()
    return [_stringify_timestamp(item) for item in ordered_times]


@dataclass(frozen=True)
class PersistentEngineKey:
    """
    持久化引擎的缓存键，用于标识唯一的模型/数据集/权重/配置组合。

    Attributes:
        model_name: 模型名称
        dataset_name: 数据集名称
        weights_path: 权重文件的绝对路径
        config_signature: 配置覆盖项的 JSON 签名
    """
    model_name: str
    dataset_name: str
    weights_path: str
    config_signature: str


class PersistentInferenceEngine:
    """
    持久化推理引擎：加载模型和数据集后常驻内存，支持多次推理请求。

    核心特性：
    - 模型和数据集仅在首次实例化时加载
    - 基于请求参数的 LRU 响应缓存（最多 96 条）
    - 线程安全的推理操作
    - 支持场景参数（降雨、活动、假期）注入
    - 支持交通上下文（拥堵指数、车速等）调整
    """
    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        weights_path: Path,
        merged_overrides: Dict[str, Any],
        load_weights_fn,
    ) -> None:
        """
        初始化持久化推理引擎。

        Args:
            model_name: 模型名称（如 "AGCRN"）
            dataset_name: 数据集名称（如 "PEMSD4"）
            weights_path: 模型权重文件路径
            merged_overrides: 合并后的配置覆盖项
            load_weights_fn: 权重加载函数，签名为 (model, path) -> str
        """
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.weights_path = weights_path
        self.merged_overrides = dict(merged_overrides)
        self._load_weights_fn = load_weights_fn
        # 线程锁，保护推理和缓存操作的线程安全
        self._lock = threading.Lock()
        # LRU 响应缓存，键为请求参数的 JSON 签名
        self._response_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._cache_limit = 96  # 缓存最大条目数

        # 初始化配置、数据集、模型和权重
        self.config = self._build_config()
        self.dataset = get_dataset(self.config)
        self.dataset.get_data()
        self.data_feature = self.dataset.get_data_feature()
        self.model = get_model(self.config, self.data_feature)
        self.weight_format = self._load_weights_fn(self.model, self.weights_path)
        self.device = _resolve_device_from_config(self.config)
        self.model.to(self.device)
        self.model.eval()

        # 从配置和数据特征中提取关键参数
        self.input_window = int(self.config.get("input_window", 12))
        self.output_window = int(self.config.get("output_window", 12))
        self.output_dim = int(self.data_feature.get("output_dim", 1))
        self.num_nodes = int(self.data_feature.get("num_nodes", 0))
        self.scaler = self.data_feature.get("scaler")
        # 传感器节点 ID 列表
        self.geo_ids = list(getattr(self.dataset, "geo_ids", list(range(self.num_nodes))))
        # 数据集时间槽列表（ISO 8601 格式）
        self.time_slots = [
            _stringify_timestamp(item) for item in list(getattr(self.dataset, "timesolts", []))
        ]
        # 若数据集未提供时间槽，从 .dyna 文件加载
        if not self.time_slots:
            self.time_slots = _load_time_slots_from_dyna(self.dataset_name)

        # 加载数据集缓存文件中的测试集数据
        cache_file = Path(getattr(self.dataset, "cache_file_name"))
        if not cache_file.exists():
            raise FileNotFoundError(f"Dataset cache file was not generated: {cache_file}")

        with np.load(cache_file) as cached:
            self.x_test = cached["x_test"].astype(np.float32)
            self.y_test = cached["y_test"].astype(np.float32)

        # 计算测试集在完整时间序列中的起始索引偏移
        total_samples = max(0, len(self.time_slots) - self.input_window - self.output_window + 1)
        self.test_start_index = max(0, total_samples - len(self.x_test))

        # 获取邻接矩阵并构建节点敏感度系数
        adj_mx = self.data_feature.get("adj_mx")
        self.adj_mx = np.asarray(adj_mx if adj_mx is not None else [], dtype=np.float32)
        self.node_sensitivity = self._build_node_sensitivity(self.adj_mx)
        # 加载节点地理坐标（用于 Leaflet 地图）
        self.node_coordinates = self._load_node_coordinates()
        # 加载路网边（用于地图上绘制连接线）
        self.network_edges = self._load_network_edges()
        LOGGER.info(
            "Node coordinates loaded: %s, edges: %s",
            f"{len(self.node_coordinates)} nodes" if self.node_coordinates is not None else "None",
            f"{len(self.network_edges)} edges" if self.network_edges else "0",
        )
        # 网格列数，用于将节点排列为二维热力图（回退模式）
        self.grid_cols = int(math.ceil(math.sqrt(max(self.num_nodes, 1))))

        LOGGER.info(
            "Persistent inference engine ready. model=%s dataset=%s device=%s num_nodes=%s cache_samples=%s",
            self.model_name,
            self.dataset_name,
            self.device,
            self.num_nodes,
            len(self.x_test),
        )

    def _build_config(self) -> ConfigParser:
        """构建推理配置，强制设置 batch_size=1、不训练、不保存模型。"""
        other_args = dict(self.merged_overrides)
        other_args["cache_dataset"] = True
        other_args["batch_size"] = 1
        other_args["pad_with_last_sample"] = False
        other_args["saved_model"] = False
        other_args["train"] = False
        other_args["gpu"] = bool(other_args.get("gpu", torch.cuda.is_available()))
        return ConfigParser(
            task="traffic_state_pred",
            model=self.model_name,
            dataset=self.dataset_name,
            config_file=None,
            saved_model=False,
            train=False,
            other_args=other_args,
        )

    def _build_node_sensitivity(self, adj_mx: np.ndarray) -> np.ndarray:
        """
        构建节点敏感度系数数组。

        基于邻接矩阵的节点度数和空间位置的正弦/余弦偏置，为每个节点
        生成一个 [0.45, 1.25] 范围的敏感度系数，用于场景参数注入时的
        节点差异化调整。

        Args:
            adj_mx: 邻接矩阵
        Returns:
            形状为 (num_nodes,) 的敏感度系数数组
        """
        if adj_mx.size == 0:
            return np.ones((self.num_nodes,), dtype=np.float32)

        degree = adj_mx.sum(axis=1).astype(np.float32).reshape(-1)
        if degree.size == 0:
            return np.ones((self.num_nodes,), dtype=np.float32)

        degree_min = degree.min()
        degree_ptp = np.ptp(degree)
        if degree_ptp < 1e-6:
            degree_norm = np.ones_like(degree)
        else:
            degree_norm = (degree - degree_min) / degree_ptp

        phase = np.linspace(0.0, 2.0 * np.pi, self.num_nodes, endpoint=False, dtype=np.float32)
        corridor_bias = 0.5 + 0.25 * np.sin(phase) + 0.25 * np.cos(phase * 0.5)
        node_sensitivity = 0.58 + 0.42 * (0.7 * degree_norm + 0.3 * corridor_bias)
        return np.clip(node_sensitivity, 0.45, 1.25)

    def _load_node_coordinates(self) -> Optional[np.ndarray]:
        """从 .geo 文件加载节点地理坐标。

        Returns:
            形状为 (num_nodes, 2) 的坐标数组 [lon, lat]，
            若坐标为空或文件不存在则返回 None。
        """
        geo_path = REPO_ROOT / "raw_data" / self.dataset_name / f"{self.dataset_name}.geo"
        if not geo_path.exists():
            return None
        try:
            coords = []
            with open(geo_path, "r", encoding="utf-8") as f:
                header = f.readline()  # skip header
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # 找到 coordinates 字段（最后一个 [...]）
                    bracket_start = line.rfind("[")
                    bracket_end = line.rfind("]")
                    if bracket_start >= 0 and bracket_end > bracket_start:
                        text = line[bracket_start + 1: bracket_end]
                        # 尝试逗号分隔，失败则用空格分隔
                        parts = text.split(",")
                        if len(parts) < 2:
                            parts = text.split()
                        if len(parts) >= 2:
                            try:
                                coords.append([float(parts[0].strip()), float(parts[1].strip())])
                            except (ValueError, IndexError):
                                coords.append([0.0, 0.0])
                        else:
                            coords.append([0.0, 0.0])
                    else:
                        coords.append([0.0, 0.0])
            coords_arr = np.array(coords, dtype=np.float32)
            # 检查是否有任何有效坐标（非全零）
            if np.all(coords_arr == 0):
                return None
            return coords_arr[:self.num_nodes]
        except Exception:
            return None

    def _load_network_edges(self) -> List[List[int]]:
        """从 .rel 文件加载路网边列表。"""
        rel_path = REPO_ROOT / "raw_data" / self.dataset_name / f"{self.dataset_name}.rel"
        if not rel_path.exists():
            return []
        try:
            rel_df = pd.read_csv(rel_path, usecols=["origin_id", "destination_id"])
            return [
                [int(row["origin_id"]), int(row["destination_id"])]
                for _, row in rel_df.iterrows()
            ]
        except Exception:
            return []

    def _compute_scenario_aware_metrics(
        self,
        actual_future: np.ndarray,
        predicted_future: np.ndarray,
        scenario_profile: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        计算场景感知评估指标。

        根据当前场景条件（压力评分、参数快照），计算模型在该条件下的
        全局 MAE 和 RMSE，并将压力评分分档标注。

        Args:
            actual_future: 实际未来数据 (T, N) 或 (T, N, D)
            predicted_future: 预测未来数据 (T, N) 或 (T, N, D)
            scenario_profile: 场景画像字典
        Returns:
            场景感知评估指标字典
        """
        actual = actual_future[..., 0] if actual_future.ndim == 3 else actual_future
        predicted = predicted_future[..., 0] if predicted_future.ndim == 3 else predicted_future
        actual = actual[:predicted.shape[0]]

        # 全局误差
        abs_error = np.abs(predicted - actual)
        sq_error = (predicted - actual) ** 2
        global_mae = float(np.mean(abs_error))
        global_rmse = float(np.sqrt(np.mean(sq_error)))

        # 压力评分分档
        pressure = scenario_profile.get("pressure_score", 0.0)
        if pressure < 0.33:
            pressure_band = "low"
        elif pressure < 0.66:
            pressure_band = "medium"
        else:
            pressure_band = "high"

        # 受影响节点（误差超过均值一个标准差的节点）
        node_mae = np.mean(abs_error, axis=0)
        threshold = np.mean(node_mae) + np.std(node_mae)
        node_count_affected = int(np.sum(node_mae > threshold))

        # 场景参数快照
        scenario_params_snapshot = {
            "rainfall_mm": scenario_profile.get("rainfall_mm", 0.0),
            "large_event_density": scenario_profile.get("large_event_density", 0.0),
            "congestion_index": scenario_profile.get("congestion_index", 0.0),
            "avg_speed_kmh": scenario_profile.get("avg_speed_kmh", 0.0),
            "queue_length": scenario_profile.get("queue_length", 0.0),
            "intersection_saturation": scenario_profile.get("intersection_saturation", 0.0),
            "incident_count": scenario_profile.get("incident_count", 0.0),
            "pressure_score": pressure,
        }

        return {
            "pressure_band": pressure_band,
            "pressure_score": float(round(pressure, 6)),
            "global_mae": float(round(global_mae, 4)),
            "global_rmse": float(round(global_rmse, 4)),
            "node_count_affected": node_count_affected,
            "scenario_params_snapshot": scenario_params_snapshot,
        }

    def _cache_lookup(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """从 LRU 缓存中查找响应，命中时将条目移到末尾（最近使用）。"""
        cached = self._response_cache.get(cache_key)
        if cached is None:
            return None
        self._response_cache.move_to_end(cache_key)
        return json.loads(json.dumps(cached))

    def _cache_store(self, cache_key: str, response: Dict[str, Any]) -> None:
        """将响应存入 LRU 缓存，超出容量时淘汰最久未使用的条目。"""
        self._response_cache[cache_key] = json.loads(json.dumps(response))
        self._response_cache.move_to_end(cache_key)
        while len(self._response_cache) > self._cache_limit:
            self._response_cache.popitem(last=False)

    def _select_sample_index(self, sample_offset: int) -> int:
        """根据偏移量选择测试集样本索引，偏移 0 表示最后一个样本（最新的数据）。"""
        if len(self.x_test) == 0:
            raise ValueError("PEMSD4 test split is empty.")
        normalized = max(0, min(int(sample_offset), len(self.x_test) - 1))
        return len(self.x_test) - 1 - normalized

    def _slice_timestamps(self, sample_index: int) -> Tuple[List[str], List[str]]:
        """根据样本索引切分输入窗口和预测窗口的时间戳列表。"""
        start_index = self.test_start_index + sample_index
        input_times = self.time_slots[start_index:start_index + self.input_window]
        output_times = self.time_slots[
            start_index + self.input_window:start_index + self.input_window + self.output_window
        ]
        return input_times, output_times

    def _build_scenario_profile(
        self,
        scenario_params: Dict[str, Any],
        traffic_context: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        构建场景压力画像。

        综合外部场景参数（降雨、活动、假期）和交通上下文指标（拥堵指数、
        车速、排队长度、饱和度、事故数），计算各维度的归一化值和综合压力评分。

        Args:
            scenario_params: 外部场景参数
            traffic_context: 交通上下文指标
        Returns:
            包含所有归一化指标和 pressure_score、peak_bias 的字典
        """
        rainfall_mm = float(np.clip(safe_float(scenario_params.get("rainfall_mm", 0.0), 0.0), 0.0, 100.0))
        large_event_density = _normalize_large_event_density(scenario_params.get("large_event_density", 0.0))
        holiday_factor = _clip01(safe_float(
            scenario_params.get("holiday_factor", scenario_params.get("holiday_effect", 0.0)),
            0.0,
        ))

        congestion_index = float(np.clip(safe_float(traffic_context.get("congestion_index", 6.0), 6.0), 0.0, 10.0))
        avg_speed_kmh = float(np.clip(safe_float(traffic_context.get("avg_speed_kmh", 26.0), 26.0), 5.0, 250.0))
        queue_length = float(np.clip(safe_float(traffic_context.get("queue_length", 150.0), 150.0), 0.0, 800.0))
        intersection_saturation = float(
            np.clip(safe_float(traffic_context.get("intersection_saturation", 1.0), 1.0), 0.6, 2.0)
        )
        incident_count = max(0, safe_int(traffic_context.get("incident_count", 0), 0))

        congestion_norm = congestion_index / 10.0
        queue_norm = _clip01(queue_length / 320.0)
        incident_norm = _clip01(incident_count / 4.0)
        saturation_norm = _clip01((intersection_saturation - 1.0) / 0.55)
        speed_penalty = _clip01((32.0 - avg_speed_kmh) / 24.0)

        peak_period = str(traffic_context.get("peak_period", "")).lower()
        peak_bias = 0.0
        if any(token in peak_period for token in ("morning", "am", "early", "early_peak")):
            peak_bias = 0.08
        elif any(token in peak_period for token in ("evening", "pm", "rush", "evening_peak")):
            peak_bias = 0.10
        elif any(token in peak_period for token in ("night", "overnight", "late_night")):
            peak_bias = -0.06

        pressure_score = _clip01(
            0.24 * congestion_norm
            + 0.20 * large_event_density
            + 0.14 * (rainfall_mm / 100.0)
            + 0.14 * queue_norm
            + 0.12 * saturation_norm
            + 0.10 * speed_penalty
            + 0.06 * incident_norm
        )

        return {
            "rainfall_mm": rainfall_mm,
            "large_event_density": large_event_density,
            "holiday_factor": holiday_factor,
            "congestion_index": congestion_index,
            "avg_speed_kmh": avg_speed_kmh,
            "queue_length": queue_length,
            "intersection_saturation": intersection_saturation,
            "incident_count": float(incident_count),
            "pressure_score": pressure_score,
            "peak_bias": peak_bias,
            "queue_norm": queue_norm,
            "incident_norm": incident_norm,
            "saturation_norm": saturation_norm,
            "speed_penalty": speed_penalty,
            "congestion_norm": congestion_norm,
        }

    def _build_online_window(
        self,
        x_raw: np.ndarray,
        scenario_profile: Dict[str, float],
    ) -> np.ndarray:
        """
        根据场景画像调整输入窗口数据（在线注入）。

        使用交通工程学模型对原始输入窗口施加条件修正：
        - 降雨影响：基于 HCM（Highway Capacity Manual）通行能力折减模型，
          每 2.5mm/hr 降雨量降低约 1-2% 通行能力
        - 事故影响：基于事故严重程度的通行能力折减，单车道事故降低 15-25%
        - 拥堵效应：基于 BPR（Bureau of Public Roads）速度-流量关系
        - 活动影响：基于 OD 需求叠加模型
        - 节点敏感度：基于度数和空间位置的差异化调整

        Args:
            x_raw: 原始输入窗口数据，形状为 (time_steps, num_nodes, features)
            scenario_profile: 场景画像字典
        Returns:
            调整后的输入窗口数据
        """
        time_steps = x_raw.shape[0]
        node_pattern = self.node_sensitivity.reshape(1, self.num_nodes, 1)

        rain_norm = scenario_profile["rainfall_mm"] / 100.0
        event_norm = scenario_profile["large_event_density"]
        congestion_norm = scenario_profile["congestion_norm"]
        saturation_norm = scenario_profile["saturation_norm"]
        queue_norm = scenario_profile["queue_norm"]
        incident_norm = scenario_profile["incident_norm"]
        speed_penalty = scenario_profile["speed_penalty"]
        peak_bias = scenario_profile["peak_bias"]

        # --- 基于交通工程学的影响因子 ---

        # 1) 降雨：HCM 通行能力折减 (每 2.5mm 降雨约 1.5% 折减)
        rain_capacity_factor = 1.0 - 0.015 * (scenario_profile["rainfall_mm"] / 2.5)

        # 2) 事故：多车道通行能力折减 (每起事故约 15% 折减，对数衰减)
        incident_capacity_factor = max(0.4, 1.0 - 0.15 * np.log1p(scenario_profile["incident_count"]))

        # 3) 拥堵：BPR 函数的速度-流量修正
        #    v = v_free / (1 + alpha*(q/q_cap)^beta), alpha=0.15, beta=4
        congestion_flow_factor = 1.0 + 0.15 * (congestion_norm ** 4) * 0.3

        # 4) 大型活动：OD 需求叠加 (线性叠加 + 衰减)
        event_demand_factor = 1.0 + 0.20 * event_norm

        # 5) 饱和度：过饱和时通行能力进一步下降
        saturation_factor = 1.0 + 0.08 * saturation_norm

        # 6) 排队溢出：排队长度超过阈值时的级联效应
        queue_spillover = 1.0 + 0.05 * queue_norm ** 2

        # 综合影响因子 (乘法组合)
        combined_factor = (
            rain_capacity_factor
            * incident_capacity_factor
            * congestion_flow_factor
            * event_demand_factor
            * saturation_factor
            * queue_spillover
        )

        # 时间渐变：越接近预测时刻，场景影响越显著
        temporal_ramp = np.linspace(0.85, 1.15, time_steps, dtype=np.float32).reshape(time_steps, 1, 1)

        # 节点差异化：高敏感度节点受影响更大
        multiplier = (combined_factor + temporal_ramp * node_pattern * peak_bias * 0.3)

        online_window = np.maximum(x_raw * multiplier, 0.0)
        return online_window.astype(np.float32)

    def _make_batch(self, x_raw: np.ndarray, y_raw: np.ndarray) -> Batch:
        """
        将原始输入/输出数据转换为模型所需的 Batch 对象。

        先对 output_dim 维度进行 scaler 标准化，再转换为张量并移到目标设备。
        """
        scaled_x = x_raw.copy()
        scaled_y = y_raw.copy()
        scaled_x[..., :self.output_dim] = self.scaler.transform(scaled_x[..., :self.output_dim])
        scaled_y[..., :self.output_dim] = self.scaler.transform(scaled_y[..., :self.output_dim])

        batch = Batch({"X": "float", "y": "float"})
        batch.append([scaled_x, scaled_y])
        batch.to_tensor(self.device)
        return batch

    def _predict(self, batch: Batch) -> np.ndarray:
        """执行模型推理，返回逆标准化后的预测结果（NumPy 数组）。"""
        with torch.no_grad():
            prediction = self.model.predict(batch)
            prediction = prediction[..., :self.output_dim]
            prediction = self.scaler.inverse_transform(prediction)
            prediction_np = prediction.squeeze(0).detach().cpu().numpy()
        if self.output_dim == 1:
            prediction_np = prediction_np.squeeze(-1)
        return prediction_np.astype(np.float32)

    def _build_heatmap(
        self,
        observed_window: np.ndarray,
        actual_future: np.ndarray,
        predicted_future: np.ndarray,
        scenario_profile: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """
        构建空间热力图数据。

        为每个传感器节点计算：
        - observed_flow: 最新观测流量
        - actual_flow: 实际未来平均流量
        - predicted_flow: 预测平均流量
        - delta_flow: 预测与实际的偏差
        - pressure: 压力系数（预测值相对于基准的比值）
        - attention_score: 注意力分数（基于偏差和节点敏感度）
        - hotspot_score: 热点评分（压力与注意力的加权组合）

        Args:
            observed_window: 输入窗口数据
            actual_future: 实际未来数据
            predicted_future: 预测未来数据
            scenario_profile: 场景画像
        Returns:
            每个节点的热力图数据字典列表
        """
        observed_latest = observed_window[-1, :, 0]
        actual_mean = actual_future[:, :, 0].mean(axis=0)
        predicted_mean = predicted_future.mean(axis=0) if predicted_future.ndim == 2 else predicted_future[:, 0]

        base_reference = max(np.percentile(predicted_mean, 60), 1.0)
        pressure = predicted_mean / base_reference
        delta = predicted_mean - actual_mean
        delta_std = float(np.std(delta)) or 1.0
        attention = np.clip(0.5 + delta / (3.0 * delta_std) + 0.25 * self.node_sensitivity, 0.0, 1.0)
        hotspot_score = np.clip(pressure * 0.55 + attention * 0.45, 0.0, 2.0)

        indices = np.arange(self.num_nodes)
        rows = indices // self.grid_cols
        cols = indices % self.grid_cols
        
        scenario_pressure = round(scenario_profile["pressure_score"], 6)
        
        grid_payload = [
            {
                "node_index": int(i),
                "node_id": str(self.geo_ids[i]),
                "row": int(rows[i]),
                "col": int(cols[i]),
                "lon": float(self.node_coordinates[i][0]) if self.node_coordinates is not None else None,
                "lat": float(self.node_coordinates[i][1]) if self.node_coordinates is not None else None,
                "observed_flow": float(round(observed_latest[i], 3)),
                "actual_flow": float(round(actual_mean[i], 3)),
                "predicted_flow": float(round(predicted_mean[i], 3)),
                "delta_flow": float(round(delta[i], 3)),
                "pressure": float(round(pressure[i], 6)),
                "attention_score": float(round(attention[i], 6)),
                "hotspot_score": float(round(hotspot_score[i], 6)),
                "scenario_pressure_score": scenario_pressure,
            }
            for i in indices
        ]
        return grid_payload

    def _build_kpi_snapshot(
        self,
        actual_future: np.ndarray,
        predicted_future: np.ndarray,
        scenario_profile: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        构建 KPI（关键绩效指标）快照。

        估算指标包括：
        - veh_per_hour: 每小时车辆数
        - avg_speed_kmh: 平均车速（受压力和饱和度影响）
        - carbon_emission_kg_per_h: 每小时碳排放量
        - yoy_rate: 同比变化率（预测 vs 实际）
        - mom_rate: 环比变化率（当前预测 vs 上一步预测）

        Args:
            actual_future: 实际未来数据
            predicted_future: 预测未来数据
            scenario_profile: 场景画像
        Returns:
            KPI 指标字典
        """
        actual_node_series = actual_future[:, :, 0]
        predicted_node_series = predicted_future if predicted_future.ndim == 2 else predicted_future[:, :, 0]

        latest_actual = float(actual_node_series[-1].mean())
        latest_predicted = float(predicted_node_series[-1].mean())
        previous_predicted = float(predicted_node_series[-2].mean()) if len(predicted_node_series) > 1 else latest_predicted

        veh_per_hour = latest_predicted * 12.0
        actual_veh_per_hour = latest_actual * 12.0
        previous_veh_per_hour = previous_predicted * 12.0

        avg_speed_kmh = max(
            8.0,
            scenario_profile["avg_speed_kmh"]
            * (1.0 - 0.18 * scenario_profile["pressure_score"])
            * (1.0 - 0.10 * scenario_profile["saturation_norm"]),
        )

        carbon_factor = 0.19 + 0.015 * scenario_profile["pressure_score"] + 0.01 * max(0.0, (35.0 - avg_speed_kmh) / 20.0)
        carbon_emission_kg_per_h = veh_per_hour * carbon_factor

        return {
            "veh_per_hour": float(np.round(veh_per_hour, 3)),
            "avg_speed_kmh": float(np.round(avg_speed_kmh, 3)),
            "carbon_emission_kg_per_h": float(np.round(carbon_emission_kg_per_h, 3)),
            "yoy_rate": float(np.round(_pct_change(veh_per_hour, actual_veh_per_hour), 3)),
            "mom_rate": float(np.round(_pct_change(veh_per_hour, previous_veh_per_hour), 3)),
            "actual_veh_per_hour": float(np.round(actual_veh_per_hour, 3)),
            "previous_veh_per_hour": float(np.round(previous_veh_per_hour, 3)),
            "pressure_score": float(np.round(scenario_profile["pressure_score"], 6)),
        }

    def predict(
        self,
        scenario_params: Optional[Dict[str, Any]] = None,
        traffic_context: Optional[Dict[str, Any]] = None,
        sample_offset: int = 0,
        horizon_steps: Optional[int] = None,
        single_step: bool = False,
    ) -> Dict[str, Any]:
        """
        执行预测推理的主入口方法。

        流程：缓存查找 -> 场景画像构建 -> 输入窗口调整 -> 模型推理 ->
        热力图构建 -> KPI 计算 -> 缓存存储 -> 返回结果。

        Args:
            scenario_params: 外部场景参数（降雨、活动密度等）
            traffic_context: 交通上下文指标（拥堵指数、车速等）
            sample_offset: 测试集样本偏移（0 = 最新样本）
            horizon_steps: 预测步数（None = 使用模型默认值）
            single_step: 是否仅返回单步预测
        Returns:
            包含预测结果、时间戳、KPI、热力图等的完整响应字典
        """
        scenario_params = dict(scenario_params or {})
        traffic_context = dict(traffic_context or {})
        cache_key = _json_signature(
            {
                "scenario_params": scenario_params,
                "traffic_context": traffic_context,
                "sample_offset": sample_offset,
                "horizon_steps": horizon_steps,
                "single_step": single_step,
            }
        )
        # 第一层缓存查找（无锁快速路径）
        cached = self._cache_lookup(cache_key)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        with self._lock:
            # 第二层缓存查找（加锁后再次检查，避免并发重复计算）
            cached = self._cache_lookup(cache_key)
            if cached is not None:
                cached["cache_hit"] = True
                return cached

            # 从测试集中选取样本并复制（避免修改原始数据）
            sample_index = self._select_sample_index(sample_offset)
            x_raw = self.x_test[sample_index].copy()
            y_raw = self.y_test[sample_index].copy()
            input_timestamps, prediction_timestamps = self._slice_timestamps(sample_index)
            scenario_profile = self._build_scenario_profile(scenario_params, traffic_context)
            online_window = self._build_online_window(x_raw, scenario_profile)

            batch = self._make_batch(online_window, y_raw)
            prediction_np = self._predict(batch)
            total_steps = prediction_np.shape[0]

            slice_steps = total_steps
            if single_step:
                slice_steps = 1
                prediction_payload = prediction_np[0]
            else:
                if horizon_steps is not None:
                    slice_steps = max(1, min(int(horizon_steps), total_steps))
                prediction_payload = prediction_np[:slice_steps]

            actual_future = y_raw[:slice_steps]
            prediction_timestamps = prediction_timestamps[:slice_steps]

            heatmap = self._build_heatmap(online_window, actual_future, prediction_np[:slice_steps], scenario_profile)
            hotspot_nodes = sorted(heatmap, key=lambda item: item["hotspot_score"], reverse=True)[:8]
            hotspot_labels = [
                f"Node {item['node_id']} (attention {item['attention_score']:.2f})"
                for item in hotspot_nodes
            ]

            # 计算场景感知评估指标
            scenario_evaluation = self._compute_scenario_aware_metrics(
                actual_future, prediction_np[:slice_steps], scenario_profile
            )

            response = {
                "success": True,
                "service_mode": "persistent_agcrn_pemsd4",
                "cache_hit": False,
                "model_name": self.model_name,
                "dataset_name": self.dataset_name,
                "weights_path": str(self.weights_path),
                "weights_format": self.weight_format,
                "num_nodes": self.num_nodes,
                "output_dim": self.output_dim,
                "single_step": single_step,
                "prediction_timestamps": prediction_timestamps,
                "input_window_timestamps": input_timestamps,
                "predictions": prediction_payload.tolist() if hasattr(prediction_payload, "tolist") else prediction_payload,
                "actual_series": actual_future[..., 0].tolist(),
                "historical_input_series": online_window[..., 0].tolist(),
                "kpi_snapshot": self._build_kpi_snapshot(actual_future, prediction_np[:slice_steps], scenario_profile),
                "spatial_heatmap": heatmap,
                "hotspot_labels": hotspot_labels,
                "network_edges": self.network_edges,
                "scenario_profile": {
                    key: float(np.round(value, 6)) for key, value in scenario_profile.items()
                },
                "scenario_evaluation": scenario_evaluation,
            }
            self._cache_store(cache_key, response)
            return response


class PersistentEngineManager:
    """
    持久化推理引擎管理器。

    维护一个引擎实例池，确保同一模型/数据集/权重/配置组合只创建一次引擎实例。
    线程安全。
    """
    def __init__(self) -> None:
        """初始化引擎管理器，创建空的引擎池和线程锁。"""
        self._engines: Dict[PersistentEngineKey, PersistentInferenceEngine] = {}
        self._lock = threading.Lock()

    def get_engine(
        self,
        model_name: str,
        dataset_name: str,
        weights_path: Path,
        merged_overrides: Dict[str, Any],
        load_weights_fn,
    ) -> PersistentInferenceEngine:
        """
        获取或创建持久化推理引擎实例。

        若引擎池中已存在匹配的引擎则直接返回，否则创建新实例并缓存。

        Args:
            model_name: 模型名称
            dataset_name: 数据集名称
            weights_path: 权重文件路径
            merged_overrides: 配置覆盖项
            load_weights_fn: 权重加载函数
        Returns:
            PersistentInferenceEngine 实例
        """
        engine_key = PersistentEngineKey(
            model_name=model_name,
            dataset_name=dataset_name,
            weights_path=str(weights_path.resolve()),
            config_signature=_json_signature(merged_overrides),
        )

        with self._lock:
            engine = self._engines.get(engine_key)
            if engine is None:
                engine = PersistentInferenceEngine(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    weights_path=weights_path,
                    merged_overrides=merged_overrides,
                    load_weights_fn=load_weights_fn,
                )
                self._engines[engine_key] = engine
            return engine
