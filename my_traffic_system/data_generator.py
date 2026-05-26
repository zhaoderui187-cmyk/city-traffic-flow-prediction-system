"""
合成交通流量数据生成器模块。

本模块提供 TrafficGenerator 类，用于生成符合 LibCity 框架要求的
点基（point-based）合成交通流量数据集，支持直接用于模型训练和推理。

生成的数据集包含以下标准文件：
- config.json：数据集配置（时间间隔、特征列、归一化方式等）
- .geo 文件：传感器节点的地理位置和属性信息
- .rel 文件：节点间的空间关系（基于 K 近邻的图结构）
- .dyna 文件：各节点在各时间步的交通流量（动态特征）
- .ext 文件：外部特征（降雨量、活动密度、温度、交通管制指数等）

流量模拟模型综合考虑了：
- 通勤早晚高峰的时变模式
- 工作日/周末差异
- 降雨和大型活动的影响
- 每个节点的个性化参数（容量、通勤偏向、事件敏感度等）
- 空间相关性（基于 Haversine 距离的 K 近邻图）
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ISO 8601 时间戳格式
ISO_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# 点基数据集各文件的要求说明
POINT_DATASET_REQUIREMENTS = {
    "config_json": (
        "The runtime configuration loader always reads ./raw_data/<dataset>/config.json, "
        "so the dataset directory must contain this file."
    ),
    "geo": (
        "Point-based traffic datasets need a .geo file with at least "
        "geo_id, type, coordinates. Additional columns are optional."
    ),
    "dyna": (
        "Point-based traffic datasets need a .dyna file with at least "
        "dyna_id, type, time, entity_id and one or more feature columns."
    ),
    "dyna_order": (
        "TrafficStateDataset._load_dyna_3d reshapes by contiguous blocks, so "
        ".dyna rows must be grouped by entity_id in the same order as .geo, "
        "and sorted by time inside each entity block."
    ),
    "rel": (
        ".rel is optional for the base loader but strongly recommended for "
        "graph-based models. A standard point graph file uses "
        "rel_id, type, origin_id, destination_id, distance."
    ),
    "ext": (
        ".ext is optional. If present, it should contain ext_id, time and "
        "external feature columns whose timestamps align with .dyna."
    ),
}


@dataclass(frozen=True)
class NodeProfile:
    """
    传感器节点的属性画像（不可变数据类）。

    Attributes:
        geo_id: 节点唯一标识符（如 "sensor_000"）
        lon: 经度
        lat: 纬度
        capacity: 节点基础通行能力（辆/时间间隔）
        lane_count: 车道数
        commute_bias: 通勤偏向系数（影响早晚高峰强度）
        event_sensitivity: 大型活动敏感度
        rain_sensitivity: 降雨敏感度
        phase_shift: 日内模式的相位偏移（模拟不同节点高峰时间差异）
        district_weight: 区域权重（影响日间基线流量）
    """
    geo_id: str
    lon: float
    lat: float
    capacity: float
    lane_count: int
    commute_bias: float
    event_sensitivity: float
    rain_sensitivity: float
    phase_shift: float
    district_weight: float


class TrafficGenerator:
    """
    Generate a synthetic point-based traffic flow dataset for this project.

    Key compatibility notes from source inspection:
    1. raw_data/<dataset>/config.json is required.
    2. .geo must provide geo_id/type/coordinates.
    3. .dyna must provide dyna_id/type/time/entity_id/<features>.
    4. .dyna row order is critical: node-major, time-minor.
    """

    def __init__(
        self,
        num_sensors: int = 16,
        start_time: str = "2024-01-01 00:00:00",
        num_days: int = 14,
        time_interval_minutes: int = 5,
        base_flow: float = 180.0,
        morning_peak_amplitude: float = 1.10,
        evening_peak_amplitude: float = 1.25,
        rainfall_mm: float = 20.0,
        large_event_density: float = 0.30,
        base_temperature_c: float = 24.0,
        noise_scale: float = 12.0,
        weekend_multiplier: float = 0.88,
        city_center: Tuple[float, float] = (116.397, 39.908),
        spatial_radius_km: float = 8.0,
        k_nearest: int = 3,
        random_seed: int = 42,
    ) -> None:
        """
        初始化交通数据生成器。

        Args:
            num_sensors: 传感器节点数量
            start_time: 数据起始时间
            num_days: 生成天数
            time_interval_minutes: 时间间隔（分钟）
            base_flow: 基础流量（辆/时间间隔）
            morning_peak_amplitude: 早高峰振幅系数
            evening_peak_amplitude: 晚高峰振幅系数
            rainfall_mm: 基准降雨量（毫米）
            large_event_density: 大型活动密度（0-1 或 0-100%）
            base_temperature_c: 基准温度（摄氏度）
            noise_scale: 噪声标准差
            weekend_multiplier: 周末流量乘数（相对于工作日）
            city_center: 城市中心坐标 (经度, 纬度)，默认为北京
            spatial_radius_km: 传感器空间分布半径（公里）
            k_nearest: K 近邻图的 K 值
            random_seed: 随机种子（保证可复现性）
        """
        self.num_sensors = int(num_sensors)
        self.start_time = pd.Timestamp(start_time)
        self.num_days = int(num_days)
        self.time_interval_minutes = int(time_interval_minutes)
        self.base_flow = float(base_flow)
        self.morning_peak_amplitude = float(morning_peak_amplitude)
        self.evening_peak_amplitude = float(evening_peak_amplitude)
        self.rainfall_mm = float(rainfall_mm)
        self.large_event_density = self._normalize_event_density(large_event_density)
        self.base_temperature_c = float(base_temperature_c)
        self.noise_scale = float(noise_scale)
        self.weekend_multiplier = float(weekend_multiplier)
        self.city_center = (float(city_center[0]), float(city_center[1]))
        self.spatial_radius_km = float(spatial_radius_km)
        self.k_nearest = int(k_nearest)
        self.random_seed = int(random_seed)
        self.rng = np.random.default_rng(self.random_seed)  # 可复现的随机数生成器
        self._generated_cache: Optional[Dict[str, Any]] = None  # 生成结果缓存

        self._validate_parameters()

    @staticmethod
    def describe_dataset_requirements() -> Dict[str, str]:
        """Return the distilled atomic-file requirements used here."""
        return dict(POINT_DATASET_REQUIREMENTS)

    def generate(self, force: bool = False) -> Dict[str, Any]:
        """
        Generate synthetic node metadata, adjacency, traffic states and ext data.

        Returns:
            dict: contains timestamps, node profiles, geo/rel/dyna/ext tables,
            and a flow_matrix shaped as (time, node).
        """
        if self._generated_cache is not None and not force:
            return self._generated_cache

        timestamps = self._build_time_index()
        nodes = self._build_node_profiles()
        ext_df = self._build_ext_table(timestamps)
        flow_matrix = self._build_flow_matrix(timestamps, nodes, ext_df)
        geo_df = self._build_geo_table(nodes)
        rel_df = self._build_rel_table(nodes)
        dyna_df = self._build_dyna_table(timestamps, nodes, flow_matrix)

        self._generated_cache = {
            "timestamps": timestamps,
            "nodes": nodes,
            "geo": geo_df,
            "rel": rel_df,
            "dyna": dyna_df,
            "ext": ext_df,
            "flow_matrix": flow_matrix,
        }
        return self._generated_cache

    def export_dataset_format(
        self,
        dataset_name: str,
        output_root: Optional[str] = None,
        overwrite: bool = False,
        load_external: bool = True,
        input_window: int = 12,
        output_window: int = 12,
        scaler: str = "standard",
        ext_scaler: str = "standard",
    ) -> Dict[str, str]:
        """
        Export synthetic data as a standard point-based traffic dataset.

        Directory structure:
            raw_data/<dataset_name>/
                config.json
                <dataset_name>.geo
                <dataset_name>.rel
                <dataset_name>.dyna
                <dataset_name>.ext
        """
        dataset_name = dataset_name.strip()
        if not dataset_name:
            raise ValueError("dataset_name must not be empty.")
        if "/" in dataset_name or "\\" in dataset_name:
            raise ValueError("dataset_name must be a plain folder name, not a path.")

        generated = self.generate()
        root_path = self._resolve_output_root(output_root)
        dataset_dir = root_path / dataset_name

        if dataset_dir.exists() and not overwrite:
            raise FileExistsError(
                f"{dataset_dir} already exists. Pass overwrite=True to overwrite the exported files."
            )
        dataset_dir.mkdir(parents=True, exist_ok=True)

        geo_path = dataset_dir / f"{dataset_name}.geo"
        rel_path = dataset_dir / f"{dataset_name}.rel"
        dyna_path = dataset_dir / f"{dataset_name}.dyna"
        ext_path = dataset_dir / f"{dataset_name}.ext"
        config_path = dataset_dir / "config.json"

        generated["geo"].to_csv(geo_path, index=False)
        generated["rel"].to_csv(rel_path, index=False)
        generated["dyna"].to_csv(dyna_path, index=False)
        generated["ext"].to_csv(ext_path, index=False)

        config = self._build_dataset_config(
            dataset_name=dataset_name,
            load_external=load_external,
            input_window=input_window,
            output_window=output_window,
            scaler=scaler,
            ext_scaler=ext_scaler,
        )
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "dataset_dir": str(dataset_dir.resolve()),
            "config": str(config_path.resolve()),
            "geo": str(geo_path.resolve()),
            "rel": str(rel_path.resolve()),
            "dyna": str(dyna_path.resolve()),
            "ext": str(ext_path.resolve()),
        }

    def _validate_parameters(self) -> None:
        """验证所有参数的合法性，不合法则抛出 ValueError。"""
        if self.num_sensors < 2:
            raise ValueError("num_sensors must be at least 2.")
        if self.num_days <= 0:
            raise ValueError("num_days must be positive.")
        if self.time_interval_minutes <= 0:
            raise ValueError("time_interval_minutes must be positive.")
        if self.base_flow <= 0:
            raise ValueError("base_flow must be positive.")
        if self.spatial_radius_km <= 0:
            raise ValueError("spatial_radius_km must be positive.")
        if not 0.0 <= self.rainfall_mm <= 100.0:
            raise ValueError("rainfall_mm must be within [0, 100].")
        if not 0.0 <= self.large_event_density <= 1.0:
            raise ValueError("large_event_density must be within [0, 1] or [0, 100]% before normalization.")
        if self.k_nearest <= 0 or self.k_nearest >= self.num_sensors:
            raise ValueError("k_nearest must be in [1, num_sensors - 1].")
        if self.noise_scale < 0:
            raise ValueError("noise_scale must be non-negative.")
        if self.weekend_multiplier <= 0:
            raise ValueError("weekend_multiplier must be positive.")

    def _normalize_event_density(self, value: float) -> float:
        """将活动密度规范化到 [0, 1] 范围，支持百分比输入（如 30 表示 30%）。"""
        value = float(value)
        if 0.0 <= value <= 1.0:
            return value
        if 1.0 < value <= 100.0:
            return value / 100.0
        raise ValueError("large_event_density must be within [0, 1] or [0, 100].")

    def _resolve_output_root(self, output_root: Optional[str]) -> Path:
        """解析输出根目录路径，默认为仓库根目录下的 raw_data 目录。"""
        if output_root is not None:
            return Path(output_root)
        return Path(__file__).resolve().parents[1] / "raw_data"

    def _build_time_index(self) -> pd.DatetimeIndex:
        """构建时间索引，按指定间隔生成从 start_time 开始的连续时间戳序列。"""
        periods = (self.num_days * 24 * 60) // self.time_interval_minutes
        if periods <= 0:
            raise ValueError("The current num_days/time_interval_minutes combination produces no samples.")
        return pd.date_range(
            start=self.start_time,
            periods=periods,
            freq=f"{self.time_interval_minutes}min",
        )

    def _build_node_profiles(self) -> List[NodeProfile]:
        """
        构建所有传感器节点的属性画像。

        节点在城市中心周围按极坐标均匀分布（带随机抖动），
        每个节点的容量、车道数、敏感度等属性随机生成。
        """
        center_lon, center_lat = self.city_center
        lat_km_per_degree = 110.574
        lon_km_per_degree = 111.320 * np.cos(np.deg2rad(center_lat))

        # 将公里坐标转换为经纬度偏移
        angles = np.linspace(0.0, 2.0 * np.pi, self.num_sensors, endpoint=False)
        radius_scale = self.spatial_radius_km * (0.35 + 0.65 * self.rng.random(self.num_sensors))
        # 随机抖动模拟真实传感器分布的不规则性
        jitter_x = self.rng.normal(0.0, 0.30, size=self.num_sensors)
        jitter_y = self.rng.normal(0.0, 0.30, size=self.num_sensors)

        x_km = radius_scale * np.cos(angles) + jitter_x
        y_km = radius_scale * np.sin(angles) + jitter_y

        lons = center_lon + x_km / lon_km_per_degree
        lats = center_lat + y_km / lat_km_per_degree

        capacities = self.base_flow * self.rng.uniform(0.85, 1.35, size=self.num_sensors)
        lane_counts = self.rng.integers(2, 6, size=self.num_sensors)
        commute_bias = self.rng.uniform(0.85, 1.25, size=self.num_sensors)
        event_sensitivity = self.rng.uniform(0.70, 1.50, size=self.num_sensors)
        rain_sensitivity = self.rng.uniform(0.75, 1.25, size=self.num_sensors)
        phase_shift = self.rng.uniform(-0.35, 0.35, size=self.num_sensors)
        district_weight = self.rng.uniform(0.85, 1.20, size=self.num_sensors)

        nodes: List[NodeProfile] = []
        for index in range(self.num_sensors):
            nodes.append(
                NodeProfile(
                    geo_id=f"sensor_{index:03d}",
                    lon=float(lons[index]),
                    lat=float(lats[index]),
                    capacity=float(capacities[index]),
                    lane_count=int(lane_counts[index]),
                    commute_bias=float(commute_bias[index]),
                    event_sensitivity=float(event_sensitivity[index]),
                    rain_sensitivity=float(rain_sensitivity[index]),
                    phase_shift=float(phase_shift[index]),
                    district_weight=float(district_weight[index]),
                )
            )
        return nodes

    def _build_ext_table(self, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
        """
        构建外部特征表。

        包含降雨量、大型活动密度、温度和交通管制指数等外部因素，
        这些因素随时间和星期几变化，并添加随机噪声。
        """
        time_fraction = self._time_fraction_of_day(timestamps)
        day_index = np.arange(len(timestamps), dtype=float)
        weekday = timestamps.dayofweek.to_numpy(dtype=float)
        is_weekend = (weekday >= 5).astype(float)

        morning_peak = self._peak_wave(time_fraction, peak_hour=8.0)
        evening_peak = self._peak_wave(time_fraction, peak_hour=18.0)

        rainfall_profile = (
            0.30
            + 0.35 * (np.sin(2.0 * np.pi * day_index / max(len(timestamps) / 5.0, 1.0) - 0.7) + 1.0) / 2.0
            + 0.20 * morning_peak
            + 0.15 * is_weekend
        )
        rainfall_noise = self.rng.normal(0.0, 1.8, size=len(timestamps))
        rainfall = np.clip(self.rainfall_mm * rainfall_profile + rainfall_noise, 0.0, 100.0)

        event_profile = (
            0.20
            + 0.55 * evening_peak
            + 0.15 * (np.cos(2.0 * np.pi * time_fraction - np.pi / 3.0) + 1.0) / 2.0
            + 0.10 * is_weekend
        )
        event_noise = self.rng.normal(0.0, 0.03, size=len(timestamps))
        event_density = np.clip(self.large_event_density * event_profile + event_noise, 0.0, 1.0)

        temperature = (
            self.base_temperature_c
            + 5.5 * np.sin(2.0 * np.pi * (time_fraction - 0.22))
            + 1.0 * np.cos(2.0 * np.pi * weekday / 7.0)
            + self.rng.normal(0.0, 0.6, size=len(timestamps))
        )

        road_control_index = np.clip(
            0.10 + 0.50 * event_density + 0.25 * (rainfall / 100.0) + 0.15 * is_weekend,
            0.0,
            1.0,
        )

        return pd.DataFrame(
            {
                "ext_id": np.arange(len(timestamps), dtype=int),
                "time": [self._format_timestamp(ts) for ts in timestamps],
                "rainfall_mm": np.round(rainfall, 3),
                "large_event_density": np.round(event_density, 6),
                "temperature_c": np.round(temperature, 3),
                "road_control_index": np.round(road_control_index, 6),
                "is_weekend": is_weekend.astype(int),
            }
        )

    def _build_flow_matrix(
        self,
        timestamps: pd.DatetimeIndex,
        nodes: Sequence[NodeProfile],
        ext_df: pd.DataFrame,
    ) -> np.ndarray:
        """
        构建流量矩阵（核心模拟逻辑）。

        流量 = 基础容量 x 日内模式 x 周内波 x 周末效应 x 降雨效应 x 活动效应 x 管制效应 + 噪声

        Args:
            timestamps: 时间索引
            nodes: 节点画像列表
            ext_df: 外部特征表
        Returns:
            形状为 (num_timesteps, num_nodes) 的流量矩阵
        """
        time_fraction = self._time_fraction_of_day(timestamps)
        weekday = timestamps.dayofweek.to_numpy(dtype=float)
        is_weekend = (weekday >= 5).astype(float)

        morning_peak = self._peak_wave(time_fraction, peak_hour=8.0)
        evening_peak = self._peak_wave(time_fraction, peak_hour=18.0)
        harmonic_sin = np.sin(2.0 * np.pi * time_fraction)
        harmonic_cos = np.cos(4.0 * np.pi * time_fraction)
        weekly_wave = 1.0 + 0.05 * np.cos(2.0 * np.pi * weekday / 7.0 - np.pi / 7.0)
        weekend_effect = 1.0 - (1.0 - self.weekend_multiplier) * is_weekend

        capacity = np.asarray([node.capacity for node in nodes], dtype=float)
        commute_bias = np.asarray([node.commute_bias for node in nodes], dtype=float)
        event_sensitivity = np.asarray([node.event_sensitivity for node in nodes], dtype=float)
        rain_sensitivity = np.asarray([node.rain_sensitivity for node in nodes], dtype=float)
        phase_shift = np.asarray([node.phase_shift for node in nodes], dtype=float)
        district_weight = np.asarray([node.district_weight for node in nodes], dtype=float)

        # 计算日内流量模式：基线 + 早晚高峰 + 谐波 + 相位偏移
        daily_profile = (
            0.45
            + self.morning_peak_amplitude * morning_peak[:, None] * commute_bias[None, :]
            + self.evening_peak_amplitude * evening_peak[:, None] * (1.18 - 0.25 * commute_bias[None, :])
            + 0.12 * (harmonic_sin[:, None] + 1.0) * district_weight[None, :]
            + 0.08 * np.sin(2.0 * np.pi * time_fraction[:, None] + phase_shift[None, :])
            + 0.06 * np.cos(4.0 * np.pi * time_fraction[:, None] - phase_shift[None, :])
        )
        # 确保日内模式不低于 0.20（避免零流量）
        daily_profile = np.maximum(daily_profile, 0.20)

        # 从外部特征表提取各因素
        rainfall = ext_df["rainfall_mm"].to_numpy(dtype=float)
        event_density = ext_df["large_event_density"].to_numpy(dtype=float)
        road_control_index = ext_df["road_control_index"].to_numpy(dtype=float)

        rain_effect = np.clip(
            1.0 - 0.0035 * rainfall[:, None] * rain_sensitivity[None, :],
            0.62,
            1.03,
        )
        event_effect = 1.0 + (
            0.42
            * event_density[:, None]
            * event_sensitivity[None, :]
            * (0.30 + 0.70 * evening_peak[:, None])
        )
        control_effect = np.clip(
            1.0 - 0.10 * road_control_index[:, None] * rain_sensitivity[None, :],
            0.80,
            1.00,
        )

        # 计算最终流量：各因素相乘 + 随机噪声（高峰时段噪声更小）
        flow = (
            capacity[None, :]
            * daily_profile
            * weekly_wave[:, None]
            * weekend_effect[:, None]
            * rain_effect
            * event_effect
            * control_effect
        )

        # 高峰时段叠加额外小噪声（模拟高峰期间的流量波动）
        noise = self.rng.normal(0.0, self.noise_scale, size=flow.shape)
        peak_noise = self.rng.normal(0.0, self.noise_scale * 0.25, size=flow.shape)
        flow = flow + noise + peak_noise * (morning_peak[:, None] + evening_peak[:, None])

        # 流量不能为负，四舍五入到三位小数
        return np.round(np.maximum(flow, 0.0), 3)

    def _build_geo_table(self, nodes: Sequence[NodeProfile]) -> pd.DataFrame:
        """构建 .geo 文件对应的地理信息表。"""
        rows = []
        for node in nodes:
            rows.append(
                {
                    "geo_id": node.geo_id,
                    "type": "Point",
                    "coordinates": f"[{node.lon:.6f}, {node.lat:.6f}]",
                    "capacity": round(node.capacity, 3),
                    "lane_count": node.lane_count,
                    "commute_bias": round(node.commute_bias, 6),
                    "event_sensitivity": round(node.event_sensitivity, 6),
                    "rain_sensitivity": round(node.rain_sensitivity, 6),
                }
            )
        return pd.DataFrame(rows)

    def _build_rel_table(self, nodes: Sequence[NodeProfile]) -> pd.DataFrame:
        """
        构建 .rel 文件对应的关系表。

        基于 Haversine 距离为每个节点选择 K 个最近邻，
        生成双向边（无向图），记录起点、终点和距离。
        """
        edge_pairs = set()
        for source_index, source_node in enumerate(nodes):
            distances = []
            for target_index, target_node in enumerate(nodes):
                if source_index == target_index:
                    continue
                distance = self._haversine_km(
                    source_node.lon,
                    source_node.lat,
                    target_node.lon,
                    target_node.lat,
                )
                distances.append((target_index, distance))
            distances.sort(key=lambda item: item[1])
            for target_index, _ in distances[: self.k_nearest]:
                edge_pairs.add((source_index, target_index))
                edge_pairs.add((target_index, source_index))

        rel_rows = []
        for rel_id, (source_index, target_index) in enumerate(sorted(edge_pairs)):
            source_node = nodes[source_index]
            target_node = nodes[target_index]
            rel_rows.append(
                {
                    "rel_id": rel_id,
                    "type": "geo",
                    "origin_id": source_node.geo_id,
                    "destination_id": target_node.geo_id,
                    "distance": round(
                        self._haversine_km(
                            source_node.lon,
                            source_node.lat,
                            target_node.lon,
                            target_node.lat,
                        ),
                        6,
                    ),
                }
            )
        return pd.DataFrame(rel_rows)

    def _build_dyna_table(
        self,
        timestamps: pd.DatetimeIndex,
        nodes: Sequence[NodeProfile],
        flow_matrix: np.ndarray,
    ) -> pd.DataFrame:
        """
        构建 .dyna 文件对应的动态特征表。

        按节点优先（node-major）的顺序排列数据行，即先排完一个节点的所有
        时间步，再排下一个节点。这种排列方式与 LibCity 的 TrafficStateDataset
        加载器兼容。

        Args:
            timestamps: 时间索引
            nodes: 节点画像列表
            flow_matrix: 流量矩阵 (time, node)
        Returns:
            包含 dyna_id、type、time、entity_id、traffic_flow 列的 DataFrame
        """
        time_strings = [self._format_timestamp(ts) for ts in timestamps]
        num_times = len(time_strings)
        num_nodes = len(nodes)
        total_rows = num_times * num_nodes

        dyna_ids = np.arange(total_rows, dtype=int)
        types = np.full(total_rows, "state")
        times = np.tile(time_strings, num_nodes)
        entity_ids = np.repeat([node.geo_id for node in nodes], num_times)
        traffic_flows = flow_matrix.T.flatten()

        return pd.DataFrame({
            "dyna_id": dyna_ids,
            "type": types,
            "time": times,
            "entity_id": entity_ids,
            "traffic_flow": np.round(traffic_flows, 3),
        })

    def _build_dataset_config(
        self,
        dataset_name: str,
        load_external: bool,
        input_window: int,
        output_window: int,
        scaler: str,
        ext_scaler: str,
    ) -> Dict[str, Any]:
        """构建 config.json 的内容，包含 LibCity 框架所需的数据集配置参数。"""
        ext_columns = [
            "rainfall_mm",
            "large_event_density",
            "temperature_c",
            "road_control_index",
            "is_weekend",
        ]

        return {
            "info": {
                "geo_file": dataset_name,
                "rel_file": dataset_name,
                "dyna_file": dataset_name,
                "data_files": dataset_name,
                "ext_file": dataset_name,
                "output_dim": 1,
                "time_intervals": self.time_interval_minutes * 60,
                "weight_col": "distance",
                "data_col": ["traffic_flow"],
                "ext_col": ext_columns,
                "init_weight_inf_or_zero": "inf",
                "set_weight_link_or_dist": "dist",
                "calculate_weight_adj": False,
                "distance_inverse": False,
                "bidir_adj_mx": False,
            },
            "batch_size": 64,
            "cache_dataset": True,
            "num_workers": 0,
            "pad_with_last_sample": True,
            "train_rate": 0.7,
            "eval_rate": 0.1,
            "scaler": scaler,
            "load_external": bool(load_external),
            "normal_external": bool(load_external),
            "ext_scaler": ext_scaler,
            "input_window": int(input_window),
            "output_window": int(output_window),
            "add_time_in_day": False,
            "add_day_in_week": False,
            "robustness_test": False,
        }

    def _time_fraction_of_day(self, timestamps: pd.DatetimeIndex) -> np.ndarray:
        """计算时间戳在一天中的分数位置（0.0 = 午夜，0.5 = 正午）。"""
        minutes = timestamps.hour.to_numpy(dtype=float) * 60.0 + timestamps.minute.to_numpy(dtype=float)
        return minutes / (24.0 * 60.0)

    def _peak_wave(self, time_fraction: np.ndarray, peak_hour: float) -> np.ndarray:
        """生成以 peak_hour 为中心的高峰波形（余弦函数的 6 次方，模拟尖峰）。"""
        center = peak_hour / 24.0
        return np.clip(np.cos(2.0 * np.pi * (time_fraction - center)), 0.0, None) ** 6

    def _format_timestamp(self, timestamp: pd.Timestamp) -> str:
        """将 Pandas Timestamp 格式化为 ISO 8601 字符串。"""
        return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _haversine_km(self, lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        """计算两点间的 Haversine 大圆距离（单位：公里）。"""
        lon1_rad, lat1_rad = np.radians([lon1, lat1])
        lon2_rad, lat2_rad = np.radians([lon2, lat2])
        dlon = lon2_rad - lon1_rad
        dlat = lat2_rad - lat1_rad
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
        c = 2.0 * np.arcsin(np.sqrt(a))
        return float(6371.0 * c)


# 直接运行时生成示例数据集
if __name__ == "__main__":
    generator = TrafficGenerator(
        num_sensors=20,
        num_days=10,
        rainfall_mm=28.0,
        large_event_density=0.45,
        random_seed=2026,
    )
    exported = generator.export_dataset_format("MY_TRAFFIC_FLOW", overwrite=True)
    print(json.dumps(exported, indent=2, ensure_ascii=False))
