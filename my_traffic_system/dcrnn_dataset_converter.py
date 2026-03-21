from __future__ import annotations

import argparse
import json
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


ISO_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = REPO_ROOT / "raw_data"


@dataclass(frozen=True)
class SourceSpec:
    dataset_key: str
    traffic_filename: str
    adjacency_filename: str
    location_filename: str


SOURCE_SPECS: Dict[str, SourceSpec] = {
    "metr-la": SourceSpec(
        dataset_key="metr-la",
        traffic_filename="metr-la.h5",
        adjacency_filename="sensor_graph/adj_mx.pkl",
        location_filename="sensor_graph/graph_sensor_locations.csv",
    ),
    "pems-bay": SourceSpec(
        dataset_key="pems-bay",
        traffic_filename="pems-bay.h5",
        adjacency_filename="sensor_graph/adj_mx_bay.pkl",
        location_filename="sensor_graph/graph_sensor_locations_bay.csv",
    ),
}


class DCRNNToLibCityConverter:
    def __init__(
        self,
        source_root: str,
        dataset_key: str = "metr-la",
        dataset_name: str = "METR_LA_SUB64",
        subset_nodes: int = 64,
        subset_days: int = 28,
        input_window: int = 12,
        output_window: int = 12,
        data_column_name: str = "traffic_speed",
    ) -> None:
        if dataset_key not in SOURCE_SPECS:
            raise ValueError(f"Unsupported dataset_key '{dataset_key}'. Supported keys: {sorted(SOURCE_SPECS)}")
        if subset_nodes <= 1:
            raise ValueError("subset_nodes must be greater than 1.")
        if subset_days <= 0:
            raise ValueError("subset_days must be positive.")
        if input_window <= 0 or output_window <= 0:
            raise ValueError("input_window and output_window must be positive.")
        if not dataset_name.strip():
            raise ValueError("dataset_name must not be empty.")

        self.source_root = Path(source_root).resolve()
        self.spec = SOURCE_SPECS[dataset_key]
        self.dataset_name = dataset_name.strip()
        self.subset_nodes = int(subset_nodes)
        self.subset_days = int(subset_days)
        self.input_window = int(input_window)
        self.output_window = int(output_window)
        self.data_column_name = data_column_name.strip() or "traffic_speed"

    def export(self, overwrite: bool = False) -> Dict[str, Any]:
        traffic_df_full = self._load_traffic_dataframe()
        sensor_ids, sensor_id_to_index, adjacency = self._load_adjacency_matrix()

        selected_sensor_ids = self._select_sensor_ids(sensor_ids, adjacency)
        selected_indices = [sensor_id_to_index[sensor_id] for sensor_id in selected_sensor_ids]

        subset_df = self._slice_traffic_dataframe(traffic_df_full, selected_sensor_ids)
        locations_df = self._load_locations()

        dataset_dir = RAW_DATA_ROOT / self.dataset_name
        if dataset_dir.exists():
            if not overwrite:
                raise FileExistsError(
                    f"{dataset_dir} already exists. Pass overwrite=True to replace the exported dataset."
                )
            shutil.rmtree(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        geo_df = self._build_geo_table(selected_sensor_ids, selected_indices, adjacency, locations_df)
        rel_df = self._build_rel_table(selected_sensor_ids, selected_indices, adjacency)
        dyna_df = self._build_dyna_table(subset_df)
        config = self._build_config()

        geo_path = dataset_dir / f"{self.dataset_name}.geo"
        rel_path = dataset_dir / f"{self.dataset_name}.rel"
        dyna_path = dataset_dir / f"{self.dataset_name}.dyna"
        config_path = dataset_dir / "config.json"

        geo_df.to_csv(geo_path, index=False)
        rel_df.to_csv(rel_path, index=False)
        dyna_df.to_csv(dyna_path, index=False)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "dataset_name": self.dataset_name,
            "dataset_dir": str(dataset_dir.resolve()),
            "geo_path": str(geo_path.resolve()),
            "rel_path": str(rel_path.resolve()),
            "dyna_path": str(dyna_path.resolve()),
            "config_path": str(config_path.resolve()),
            "num_nodes": len(selected_sensor_ids),
            "num_timesteps": int(subset_df.shape[0]),
            "start_time": subset_df.index[0].strftime(ISO_TIMESTAMP_FORMAT),
            "end_time": subset_df.index[-1].strftime(ISO_TIMESTAMP_FORMAT),
            "sensor_ids": selected_sensor_ids,
        }

    def _load_traffic_dataframe(self) -> pd.DataFrame:
        traffic_path = self.source_root / self.spec.traffic_filename
        if not traffic_path.exists():
            raise FileNotFoundError(f"Traffic source file not found: {traffic_path}")
        df = pd.read_hdf(traffic_path)
        df = df.copy()
        df.columns = df.columns.map(str)
        return df

    def _load_adjacency_matrix(self) -> Tuple[List[str], Dict[str, int], np.ndarray]:
        adjacency_path = self.source_root / self.spec.adjacency_filename
        if not adjacency_path.exists():
            raise FileNotFoundError(f"Adjacency source file not found: {adjacency_path}")
        with adjacency_path.open("rb") as file_obj:
            sensor_ids, sensor_id_to_index, adjacency = pickle.load(file_obj, encoding="latin1")

        sensor_ids = [str(sensor_id) for sensor_id in sensor_ids]
        sensor_id_to_index = {str(key): int(value) for key, value in sensor_id_to_index.items()}
        adjacency = np.asarray(adjacency, dtype=np.float32)
        return sensor_ids, sensor_id_to_index, adjacency

    def _select_sensor_ids(self, sensor_ids: Sequence[str], adjacency: np.ndarray) -> List[str]:
        if self.subset_nodes > len(sensor_ids):
            raise ValueError(
                f"subset_nodes={self.subset_nodes} exceeds the number of sensors available ({len(sensor_ids)})."
            )

        adjacency_no_self = adjacency.copy()
        np.fill_diagonal(adjacency_no_self, 0.0)
        degree = (adjacency_no_self != 0).sum(axis=1)
        ordered_indices = np.argsort(-degree, kind="stable")[: self.subset_nodes]
        return [sensor_ids[int(index)] for index in ordered_indices]

    def _slice_traffic_dataframe(self, traffic_df: pd.DataFrame, selected_sensor_ids: Sequence[str]) -> pd.DataFrame:
        missing = [sensor_id for sensor_id in selected_sensor_ids if sensor_id not in traffic_df.columns]
        if missing:
            raise ValueError(f"Selected sensors are missing from the traffic dataframe: {missing[:10]}")

        steps_per_day = self._infer_steps_per_day(traffic_df.index)
        max_steps = self.subset_days * steps_per_day
        if max_steps > len(traffic_df.index):
            raise ValueError(
                f"subset_days={self.subset_days} requires {max_steps} rows, but only {len(traffic_df.index)} exist."
            )

        subset_df = traffic_df.loc[:, list(selected_sensor_ids)].iloc[:max_steps].copy()
        subset_df.index = pd.to_datetime(subset_df.index)
        return subset_df

    def _load_locations(self) -> pd.DataFrame:
        location_path = self.source_root / self.spec.location_filename
        if not location_path.exists():
            raise FileNotFoundError(f"Location source file not found: {location_path}")

        locations_df = pd.read_csv(location_path)
        if "sensor_id" not in locations_df.columns:
            locations_df = pd.read_csv(
                location_path,
                header=None,
                names=["sensor_id", "latitude", "longitude"],
            )
        elif "index" in locations_df.columns:
            locations_df = locations_df.drop(columns=["index"])

        locations_df = locations_df.copy()
        locations_df["sensor_id"] = locations_df["sensor_id"].map(str)
        return locations_df

    def _build_geo_table(
        self,
        selected_sensor_ids: Sequence[str],
        selected_indices: Sequence[int],
        adjacency: np.ndarray,
        locations_df: pd.DataFrame,
    ) -> pd.DataFrame:
        location_map = locations_df.set_index("sensor_id")
        adjacency_no_self = adjacency.copy()
        np.fill_diagonal(adjacency_no_self, 0.0)
        degree = (adjacency_no_self != 0).sum(axis=1)

        rows: List[Dict[str, Any]] = []
        for local_index, (sensor_id, full_index) in enumerate(zip(selected_sensor_ids, selected_indices)):
            if sensor_id not in location_map.index:
                raise ValueError(f"Sensor {sensor_id} is missing from the location metadata.")
            location = location_map.loc[sensor_id]
            lat = float(location["latitude"])
            lon = float(location["longitude"])
            rows.append(
                {
                    "geo_id": sensor_id,
                    "type": "Point",
                    "coordinates": f"[{lon:.6f}, {lat:.6f}]",
                    "latitude": round(lat, 6),
                    "longitude": round(lon, 6),
                    "subset_index": local_index,
                    "graph_degree": int(degree[full_index]),
                }
            )
        return pd.DataFrame(rows)

    def _build_rel_table(
        self,
        selected_sensor_ids: Sequence[str],
        selected_indices: Sequence[int],
        adjacency: np.ndarray,
    ) -> pd.DataFrame:
        subset_adjacency = adjacency[np.ix_(selected_indices, selected_indices)]
        rel_rows: List[Dict[str, Any]] = []
        rel_id = 0
        for origin_local_index, origin_id in enumerate(selected_sensor_ids):
            for destination_local_index, destination_id in enumerate(selected_sensor_ids):
                if origin_local_index == destination_local_index:
                    continue
                weight = float(subset_adjacency[origin_local_index, destination_local_index])
                if weight == 0.0:
                    continue
                rel_rows.append(
                    {
                        "rel_id": rel_id,
                        "type": "geo",
                        "origin_id": origin_id,
                        "destination_id": destination_id,
                        "weight": round(weight, 8),
                    }
                )
                rel_id += 1
        return pd.DataFrame(rel_rows)

    def _build_dyna_table(self, traffic_df: pd.DataFrame) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        time_strings = [timestamp.strftime(ISO_TIMESTAMP_FORMAT) for timestamp in traffic_df.index]
        dyna_id = 0

        for sensor_id in traffic_df.columns:
            series = traffic_df[sensor_id].to_numpy(dtype=np.float32)
            for time_index, time_string in enumerate(time_strings):
                rows.append(
                    {
                        "dyna_id": dyna_id,
                        "type": "state",
                        "time": time_string,
                        "entity_id": str(sensor_id),
                        self.data_column_name: round(float(series[time_index]), 6),
                    }
                )
                dyna_id += 1

        return pd.DataFrame(rows)

    def _build_config(self) -> Dict[str, Any]:
        return {
            "info": {
                "geo_file": self.dataset_name,
                "rel_file": self.dataset_name,
                "dyna_file": self.dataset_name,
                "data_files": self.dataset_name,
                "output_dim": 1,
                "time_intervals": 300,
                "weight_col": "weight",
                "data_col": [self.data_column_name],
                "init_weight_inf_or_zero": "zero",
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
            "scaler": "standard",
            "load_external": False,
            "normal_external": False,
            "input_window": self.input_window,
            "output_window": self.output_window,
            "add_time_in_day": False,
            "add_day_in_week": False,
            "robustness_test": False,
        }

    def _infer_steps_per_day(self, index: pd.Index) -> int:
        if len(index) < 2:
            raise ValueError("Traffic dataframe must contain at least two timestamps.")
        timestamp_index = pd.to_datetime(index)
        interval_minutes = int((timestamp_index[1] - timestamp_index[0]).total_seconds() / 60)
        if interval_minutes <= 0 or 1440 % interval_minutes != 0:
            raise ValueError(f"Unsupported time interval: {interval_minutes} minutes.")
        return 1440 // interval_minutes


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert DCRNN HDF5 traffic data into a LibCity point-based atomic dataset.",
    )
    parser.add_argument("--source-root", required=True, help="Path to the DCRNN data directory.")
    parser.add_argument(
        "--dataset-key",
        default="metr-la",
        choices=sorted(SOURCE_SPECS),
        help="Which DCRNN dataset to convert.",
    )
    parser.add_argument("--dataset-name", default="METR_LA_SUB64", help="Output LibCity dataset folder name.")
    parser.add_argument("--subset-nodes", type=int, default=64, help="Number of sensors to keep in the subset.")
    parser.add_argument("--subset-days", type=int, default=28, help="How many contiguous days to keep from the start.")
    parser.add_argument("--input-window", type=int, default=12, help="LibCity input window length.")
    parser.add_argument("--output-window", type=int, default=12, help="LibCity output window length.")
    parser.add_argument(
        "--data-column-name",
        default="traffic_speed",
        help="Column name to write into the .dyna file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target raw_data/<dataset_name> directory if it already exists.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    converter = DCRNNToLibCityConverter(
        source_root=args.source_root,
        dataset_key=args.dataset_key,
        dataset_name=args.dataset_name,
        subset_nodes=args.subset_nodes,
        subset_days=args.subset_days,
        input_window=args.input_window,
        output_window=args.output_window,
        data_column_name=args.data_column_name,
    )
    result = converter.export(overwrite=args.overwrite)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
