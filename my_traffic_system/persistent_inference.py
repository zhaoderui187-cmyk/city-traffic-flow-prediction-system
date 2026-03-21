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

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.data.batch import Batch
from libcity.utils import get_model


LOGGER = logging.getLogger("my_traffic_system.persistent_inference")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _normalize_large_event_density(value: float) -> float:
    value = float(value)
    if value > 1.0:
        value = value / 100.0
    return float(np.clip(value, 0.0, 1.0))


def _safe_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(parsed):
        return default
    return parsed


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _pct_change(current: float, baseline: float) -> float:
    if not np.isfinite(current) or not np.isfinite(baseline) or abs(baseline) < 1e-6:
        return 0.0
    return float((current - baseline) / baseline * 100.0)


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _json_signature(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _resolve_device_from_config(config: ConfigParser) -> torch.device:
    device = config.get("device", torch.device("cpu"))
    if isinstance(device, torch.device):
        return device
    return torch.device(str(device))


def _stringify_timestamp(value: Any) -> str:
    text = str(value).replace(" ", "T")
    return text if text.endswith("Z") else f"{text}Z"


def _load_time_slots_from_dyna(dataset_name: str) -> List[str]:
    dyna_path = REPO_ROOT / "raw_data" / dataset_name / f"{dataset_name}.dyna"
    if not dyna_path.exists():
        return []
    dyna_df = pd.read_csv(dyna_path, usecols=["time"])
    ordered_times = dyna_df["time"].drop_duplicates().tolist()
    return [_stringify_timestamp(item) for item in ordered_times]


@dataclass(frozen=True)
class PersistentEngineKey:
    model_name: str
    dataset_name: str
    weights_path: str
    config_signature: str


class PersistentLibCityEngine:
    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        weights_path: Path,
        merged_overrides: Dict[str, Any],
        load_weights_fn,
    ) -> None:
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.weights_path = weights_path
        self.merged_overrides = dict(merged_overrides)
        self._load_weights_fn = load_weights_fn
        self._lock = threading.Lock()
        self._response_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._cache_limit = 96

        self.config = self._build_config()
        self.dataset = get_dataset(self.config)
        self.dataset.get_data()
        self.data_feature = self.dataset.get_data_feature()
        self.model = get_model(self.config, self.data_feature)
        self.weight_format = self._load_weights_fn(self.model, self.weights_path)
        self.device = _resolve_device_from_config(self.config)
        self.model.to(self.device)
        self.model.eval()

        self.input_window = int(self.config.get("input_window", 12))
        self.output_window = int(self.config.get("output_window", 12))
        self.output_dim = int(self.data_feature.get("output_dim", 1))
        self.num_nodes = int(self.data_feature.get("num_nodes", 0))
        self.scaler = self.data_feature.get("scaler")
        self.geo_ids = list(getattr(self.dataset, "geo_ids", list(range(self.num_nodes))))
        self.time_slots = [
            _stringify_timestamp(item) for item in list(getattr(self.dataset, "timesolts", []))
        ]
        if not self.time_slots:
            self.time_slots = _load_time_slots_from_dyna(self.dataset_name)

        cache_file = Path(getattr(self.dataset, "cache_file_name"))
        if not cache_file.exists():
            raise FileNotFoundError(f"Dataset cache file was not generated: {cache_file}")

        cached = np.load(cache_file)
        self.x_train = cached["x_train"].astype(np.float32)
        self.y_train = cached["y_train"].astype(np.float32)
        self.x_test = cached["x_test"].astype(np.float32)
        self.y_test = cached["y_test"].astype(np.float32)

        total_samples = max(0, len(self.time_slots) - self.input_window - self.output_window + 1)
        self.test_start_index = max(0, total_samples - len(self.x_test))

        self.adj_mx = np.asarray(self.data_feature.get("adj_mx"), dtype=np.float32)
        self.node_sensitivity = self._build_node_sensitivity(self.adj_mx)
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
        if adj_mx.size == 0:
            return np.ones((self.num_nodes,), dtype=np.float32)

        degree = adj_mx.sum(axis=1)
        degree = np.asarray(degree, dtype=np.float32).reshape(-1)
        if degree.size == 0:
            degree = np.ones((self.num_nodes,), dtype=np.float32)

        degree_min = float(degree.min())
        degree_ptp = float(np.ptp(degree))
        if degree_ptp < 1e-6:
            degree_norm = np.ones_like(degree)
        else:
            degree_norm = (degree - degree_min) / degree_ptp

        phase = np.linspace(0.0, 2.0 * np.pi, max(self.num_nodes, 1), endpoint=False, dtype=np.float32)
        corridor_bias = 0.5 + 0.25 * np.sin(phase) + 0.25 * np.cos(phase * 0.5)
        node_sensitivity = 0.58 + 0.42 * (0.7 * degree_norm + 0.3 * corridor_bias)
        return np.clip(node_sensitivity.astype(np.float32), 0.45, 1.25)

    def _cache_lookup(self, cache_key: str) -> Optional[Dict[str, Any]]:
        cached = self._response_cache.get(cache_key)
        if cached is None:
            return None
        self._response_cache.move_to_end(cache_key)
        return json.loads(json.dumps(cached))

    def _cache_store(self, cache_key: str, response: Dict[str, Any]) -> None:
        self._response_cache[cache_key] = json.loads(json.dumps(response))
        self._response_cache.move_to_end(cache_key)
        while len(self._response_cache) > self._cache_limit:
            self._response_cache.popitem(last=False)

    def _select_sample_index(self, sample_offset: int) -> int:
        if len(self.x_test) == 0:
            raise ValueError("PEMSD4 test split is empty.")
        normalized = max(0, min(int(sample_offset), len(self.x_test) - 1))
        return len(self.x_test) - 1 - normalized

    def _slice_timestamps(self, sample_index: int) -> Tuple[List[str], List[str]]:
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
        rainfall_mm = float(np.clip(_safe_float(scenario_params.get("rainfall_mm", 0.0), 0.0), 0.0, 100.0))
        large_event_density = _normalize_large_event_density(scenario_params.get("large_event_density", 0.0))
        holiday_factor = _clip01(_safe_float(
            scenario_params.get("holiday_factor", scenario_params.get("holiday_effect", 0.0)),
            0.0,
        ))

        congestion_index = float(np.clip(_safe_float(traffic_context.get("congestion_index", 6.0), 6.0), 0.0, 10.0))
        avg_speed_kmh = float(np.clip(_safe_float(traffic_context.get("avg_speed_kmh", 26.0), 26.0), 5.0, 80.0))
        queue_length = float(np.clip(_safe_float(traffic_context.get("queue_length", 150.0), 150.0), 0.0, 800.0))
        intersection_saturation = float(
            np.clip(_safe_float(traffic_context.get("intersection_saturation", 1.0), 1.0), 0.6, 2.0)
        )
        incident_count = max(0, _safe_int(traffic_context.get("incident_count", 0), 0))

        congestion_norm = congestion_index / 10.0
        queue_norm = _clip01(queue_length / 320.0)
        incident_norm = _clip01(incident_count / 4.0)
        saturation_norm = _clip01((intersection_saturation - 1.0) / 0.55)
        speed_penalty = _clip01((32.0 - avg_speed_kmh) / 24.0)

        peak_period = str(traffic_context.get("peak_period", "")).lower()
        peak_bias = 0.0
        if "morning" in peak_period or "早" in peak_period:
            peak_bias = 0.08
        elif "evening" in peak_period or "晚" in peak_period:
            peak_bias = 0.10
        elif "night" in peak_period or "夜" in peak_period:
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
        time_steps = x_raw.shape[0]
        temporal_ramp = np.linspace(0.92, 1.10, time_steps, dtype=np.float32).reshape(time_steps, 1, 1)
        node_pattern = self.node_sensitivity.reshape(1, self.num_nodes, 1)

        rain_norm = scenario_profile["rainfall_mm"] / 100.0
        event_norm = scenario_profile["large_event_density"]
        holiday_norm = scenario_profile["holiday_factor"]
        peak_bias = scenario_profile["peak_bias"]

        multiplier = (
            1.0
            + temporal_ramp * node_pattern * (
                0.16 * event_norm
                + 0.12 * scenario_profile["congestion_norm"]
                + 0.10 * scenario_profile["saturation_norm"]
                + 0.09 * scenario_profile["queue_norm"]
                + 0.08 * scenario_profile["incident_norm"]
                + 0.06 * holiday_norm
                + peak_bias
                - 0.07 * rain_norm
            )
        )

        redistribution = 1.0 + (0.03 + 0.05 * event_norm - 0.04 * rain_norm) * node_pattern
        online_window = np.maximum(x_raw * multiplier * redistribution, 0.0)
        return online_window.astype(np.float32)

    def _make_batch(self, x_raw: np.ndarray, y_raw: np.ndarray) -> Batch:
        scaled_x = x_raw.copy()
        scaled_y = y_raw.copy()
        scaled_x[..., :self.output_dim] = self.scaler.transform(scaled_x[..., :self.output_dim])
        scaled_y[..., :self.output_dim] = self.scaler.transform(scaled_y[..., :self.output_dim])

        batch = Batch({"X": "float", "y": "float"})
        batch.append([scaled_x, scaled_y])
        batch.to_tensor(self.device)
        return batch

    def _predict(self, batch: Batch) -> np.ndarray:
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
        observed_latest = observed_window[-1, :, 0]
        actual_mean = actual_future[:, :, 0].mean(axis=0)
        predicted_mean = predicted_future.mean(axis=0) if predicted_future.ndim == 2 else predicted_future[:, 0]

        base_reference = np.maximum(np.percentile(predicted_mean, 60), 1.0)
        pressure = predicted_mean / base_reference
        delta = predicted_mean - actual_mean
        delta_std = float(np.std(delta)) or 1.0
        attention = np.clip(0.5 + delta / (3.0 * delta_std) + 0.25 * self.node_sensitivity, 0.0, 1.0)
        hotspot_score = np.clip(pressure * 0.55 + attention * 0.45, 0.0, 2.0)

        grid_payload: List[Dict[str, Any]] = []
        for index in range(self.num_nodes):
            row = index // self.grid_cols
            col = index % self.grid_cols
            grid_payload.append(
                {
                    "node_index": int(index),
                    "node_id": str(self.geo_ids[index]),
                    "row": int(row),
                    "col": int(col),
                    "observed_flow": float(np.round(observed_latest[index], 3)),
                    "actual_flow": float(np.round(actual_mean[index], 3)),
                    "predicted_flow": float(np.round(predicted_mean[index], 3)),
                    "delta_flow": float(np.round(delta[index], 3)),
                    "pressure": float(np.round(pressure[index], 6)),
                    "attention_score": float(np.round(attention[index], 6)),
                    "hotspot_score": float(np.round(hotspot_score[index], 6)),
                    "scenario_pressure_score": float(np.round(scenario_profile["pressure_score"], 6)),
                }
            )
        return grid_payload

    def _build_kpi_snapshot(
        self,
        actual_future: np.ndarray,
        predicted_future: np.ndarray,
        scenario_profile: Dict[str, float],
    ) -> Dict[str, Any]:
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
        cached = self._cache_lookup(cache_key)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        with self._lock:
            cached = self._cache_lookup(cache_key)
            if cached is not None:
                cached["cache_hit"] = True
                return cached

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
                "scenario_profile": {
                    key: float(np.round(value, 6)) for key, value in scenario_profile.items()
                },
            }
            self._cache_store(cache_key, response)
            return response


class PersistentEngineManager:
    def __init__(self) -> None:
        self._engines: Dict[PersistentEngineKey, PersistentLibCityEngine] = {}
        self._lock = threading.Lock()

    def get_engine(
        self,
        model_name: str,
        dataset_name: str,
        weights_path: Path,
        merged_overrides: Dict[str, Any],
        load_weights_fn,
    ) -> PersistentLibCityEngine:
        engine_key = PersistentEngineKey(
            model_name=model_name,
            dataset_name=dataset_name,
            weights_path=str(weights_path),
            config_signature=_json_signature(merged_overrides),
        )

        with self._lock:
            engine = self._engines.get(engine_key)
            if engine is None:
                engine = PersistentLibCityEngine(
                    model_name=model_name,
                    dataset_name=dataset_name,
                    weights_path=weights_path,
                    merged_overrides=merged_overrides,
                    load_weights_fn=load_weights_fn,
                )
                self._engines[engine_key] = engine
            return engine
