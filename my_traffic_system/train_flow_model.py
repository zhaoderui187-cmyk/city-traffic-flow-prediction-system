from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def apply_numpy_compat_patches() -> Dict[str, str]:
    patched: Dict[str, str] = {}
    alias_map = {
        "float": float,
        "int": int,
        "bool": bool,
        "complex": complex,
        "object": object,
        "long": int,
    }
    for alias_name, target in alias_map.items():
        if alias_name not in np.__dict__:
            setattr(np, alias_name, target)
            patched[alias_name] = target.__name__
    return patched


def install_ray_stub_if_needed() -> bool:
    try:
        import ray  # noqa: F401

        return False
    except ModuleNotFoundError:
        tune_module = types.ModuleType("ray.tune")

        @contextmanager
        def checkpoint_dir(step: int | None = None):
            directory = tempfile.mkdtemp(prefix=f"ray-checkpoint-{step or 'step'}-")
            yield directory

        def report(**_: Any) -> None:
            return None

        tune_module.checkpoint_dir = checkpoint_dir
        tune_module.report = report

        ray_module = types.ModuleType("ray")
        ray_module.tune = tune_module

        sys.modules["ray"] = ray_module
        sys.modules["ray.tune"] = tune_module
        return True


NUMPY_PATCHES = apply_numpy_compat_patches()
RAY_STUBBED = install_ray_stub_if_needed()

from my_traffic_system.engine import (
    ConfigParser,
    LEGACY_CACHE_ROOT,
    REPO_ROOT,
    RUNTIME_CACHE_ROOT,
    get_dataset,
    load_executor_instance,
    load_model_instance,
    set_random_seed,
)
from my_traffic_system.engine.framework_adapter import sync_legacy_directory_to_runtime

LOGGER = logging.getLogger("my_traffic_system.train_flow_model")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a traffic flow prediction model for this project using the local training pipeline.",
    )
    parser.add_argument("--task", default="traffic_state_pred", help="Training task name.")
    parser.add_argument("--model", default="AGCRN", help="Model name. Default is AGCRN for flow prediction.")
    parser.add_argument("--dataset", default="PEMSD4", help="Dataset name under raw_data/.")
    parser.add_argument("--config_file", default=None, help="Optional JSON config override file.")
    parser.add_argument("--saved_model", type=str2bool, default=True, help="Whether to save the trained model.")
    parser.add_argument("--train", type=str2bool, default=True, help="Whether to train before evaluation.")
    parser.add_argument("--gpu", type=str2bool, default=False, help="Whether to use GPU.")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU id when gpu=true.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--max_epoch", type=int, default=30, help="Maximum training epochs.")
    parser.add_argument("--learning_rate", type=float, default=None, help="Optional learning rate override.")
    parser.add_argument("--train_rate", type=float, default=None, help="Optional training split ratio override.")
    parser.add_argument("--eval_rate", type=float, default=None, help="Optional validation split ratio override.")
    parser.add_argument("--input_window", type=int, default=12, help="Input window length.")
    parser.add_argument("--output_window", type=int, default=12, help="Output window length.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--exp_id", type=int, default=None, help="Optional experiment id.")
    parser.add_argument(
        "--export_weights_path",
        default=None,
        help="Optional stable path to copy the trained weight file to after training.",
    )
    parser.add_argument(
        "--cache_dataset",
        type=str2bool,
        default=False,
        help="Whether to cache processed dataset artifacts.",
    )
    parser.add_argument(
        "--pad_with_last_sample",
        type=str2bool,
        default=True,
        help="Whether to pad the final batch with the last sample.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only verify config and dataset/model loading without starting training.",
    )
    return parser


def build_other_args(args: argparse.Namespace) -> Dict[str, Any]:
    other_args: Dict[str, Any] = {
        "gpu": args.gpu,
        "gpu_id": args.gpu_id,
        "batch_size": args.batch_size,
        "max_epoch": args.max_epoch,
        "cache_dataset": args.cache_dataset,
        "pad_with_last_sample": args.pad_with_last_sample,
        "input_window": args.input_window,
        "output_window": args.output_window,
        "seed": args.seed,
    }
    if args.exp_id is not None:
        other_args["exp_id"] = args.exp_id
    if args.learning_rate is not None:
        other_args["learning_rate"] = args.learning_rate
    if args.train_rate is not None:
        other_args["train_rate"] = args.train_rate
    if args.eval_rate is not None:
        other_args["eval_rate"] = args.eval_rate
    return other_args
def export_artifacts_if_requested(
    args: argparse.Namespace,
    model_cache_file: str,
    config: ConfigParser,
    logger,
) -> tuple[Optional[str], Optional[str]]:
    if not args.export_weights_path:
        return None, None

    export_weights_path = Path(args.export_weights_path)
    if not export_weights_path.is_absolute():
        export_weights_path = (REPO_ROOT / export_weights_path).resolve()
    export_weights_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_cache_file, export_weights_path)
    logger.info("Copied trained weights to %s", export_weights_path)

    exported_config_path = export_weights_path.with_suffix(".json")
    exported_config_path.write_text(
        json.dumps(config.config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info("Saved config snapshot to %s", exported_config_path)
    return str(export_weights_path), str(exported_config_path)


def build_runtime_model_cache_path(exp_id: int, model_name: str, dataset_name: str) -> Path:
    cache_path = RUNTIME_CACHE_ROOT / str(exp_id) / "model_cache" / f"{model_name}_{dataset_name}.m"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return cache_path


def resolve_existing_model_cache(exp_id: int, model_name: str, dataset_name: str) -> Path:
    runtime_path = build_runtime_model_cache_path(exp_id, model_name, dataset_name)
    if runtime_path.exists():
        return runtime_path

    legacy_path = LEGACY_CACHE_ROOT / str(exp_id) / "model_cache" / f"{model_name}_{dataset_name}.m"
    if legacy_path.exists():
        runtime_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy_path, runtime_path)
        return runtime_path
    return runtime_path


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    other_args = build_other_args(args)
    config = ConfigParser(
        task=args.task,
        model=args.model,
        dataset=args.dataset,
        config_file=args.config_file,
        saved_model=args.saved_model,
        train=args.train,
        other_args=other_args,
    )

    exp_id = config.get("exp_id", None)
    if exp_id is None:
        exp_id = int(random.SystemRandom().random() * 100000)
        config["exp_id"] = exp_id

    logger = LOGGER
    if NUMPY_PATCHES:
        logger.info("Applied NumPy compatibility patches: %s", NUMPY_PATCHES)
    if RAY_STUBBED:
        logger.info("Ray is not installed. A lightweight compatibility stub was injected for non-hyper-tuning runs.")
    logger.info(
        "Starting training launcher with task=%s model=%s dataset=%s exp_id=%s",
        args.task,
        args.model,
        args.dataset,
        exp_id,
    )
    logger.info("Resolved training config: %s", config.config)

    set_random_seed(config.get("seed", 0))

    dataset = get_dataset(config)
    train_data, valid_data, test_data = dataset.get_data()
    data_feature = dataset.get_data_feature()
    logger.info(
        "Dataset loaded: num_nodes=%s feature_dim=%s output_dim=%s train_batches=%s valid_batches=%s test_batches=%s",
        data_feature.get("num_nodes"),
        data_feature.get("feature_dim"),
        data_feature.get("output_dim"),
        len(train_data),
        len(valid_data),
        len(test_data),
    )

    model = load_model_instance(config, data_feature)
    logger.info("Model loaded: %s", model.__class__.__name__)

    if args.dry_run:
        logger.info("Dry run completed successfully. Training was not started.")
        return {
            "exp_id": exp_id,
            "model": args.model,
            "dataset": args.dataset,
            "dry_run": True,
            "num_nodes": data_feature.get("num_nodes"),
            "feature_dim": data_feature.get("feature_dim"),
            "output_dim": data_feature.get("output_dim"),
        }

    executor = load_executor_instance(config, model, data_feature)
    model_cache_path = build_runtime_model_cache_path(exp_id, args.model, args.dataset)

    if args.train:
        logger.info("Training started.")
        executor.train(train_data, valid_data)
        if args.saved_model:
            executor.save_model(str(model_cache_path))
            logger.info("Model saved to %s", model_cache_path)
    else:
        cache_path = resolve_existing_model_cache(exp_id, args.model, args.dataset)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Requested evaluation-only mode, but no cached model was found at {cache_path.resolve()}."
            )
        logger.info("Loading cached model from %s", cache_path)
        executor.load_model(str(cache_path))

    exported_weights_path, exported_config_path = export_artifacts_if_requested(
        args=args,
        model_cache_file=model_cache_file,
        config=config,
        logger=logger,
    )

    test_result = None
    logger.info("Evaluation started.")
    try:
        test_result = executor.evaluate(test_data)
        sync_legacy_directory_to_runtime(exp_id, "evaluate_cache")
        logger.info("Evaluation finished.")
    except Exception as exc:
        logger.warning("Evaluation failed after weights were saved: %s", exc, exc_info=True)
    return {
        "exp_id": exp_id,
        "model": args.model,
        "dataset": args.dataset,
        "dry_run": False,
        "test_result": test_result,
        "model_cache_file": str(model_cache_path.resolve()),
        "exported_weights_path": exported_weights_path,
        "exported_config_path": exported_config_path,
    }


def main() -> None:
    args = build_parser().parse_args()
    result = run_training(args)
    print(result)


if __name__ == "__main__":
    main()
