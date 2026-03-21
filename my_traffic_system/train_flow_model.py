from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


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

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from libcity.config import ConfigParser
from libcity.data import get_dataset
from libcity.utils import get_logger, set_random_seed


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
        description="Train a traffic flow prediction model on LibCity without touching LibCity core files.",
    )
    parser.add_argument("--task", default="traffic_state_pred", help="LibCity task name.")
    parser.add_argument("--model", default="AGCRN", help="Model name. Default is AGCRN for flow prediction.")
    parser.add_argument("--dataset", default="PEMSD4", help="Dataset name under raw_data/.")
    parser.add_argument("--config_file", default=None, help="Optional LibCity JSON config override file.")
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
        help="Whether to let LibCity cache processed dataset artifacts.",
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


def camel_to_snake(name: str) -> str:
    first_pass = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first_pass).lower()


def load_class_from_file(module_name: str, file_path: Path, class_name: str):
    if not file_path.exists():
        raise FileNotFoundError(f"Unable to find module file for {class_name}: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise AttributeError(f"Class {class_name} was not found in {file_path}") from exc


def load_model_instance(config: ConfigParser, data_feature: Dict[str, Any]):
    model_name = config["model"]
    task = config["task"]

    candidate_dirs = []
    if task == "traffic_state_pred":
        candidate_dirs = [
            REPO_ROOT / "libcity" / "model" / "traffic_flow_prediction",
            REPO_ROOT / "libcity" / "model" / "traffic_speed_prediction",
        ]
    else:
        raise NotImplementedError(
            f"Custom launcher currently supports task=traffic_state_pred only, but received {task}."
        )

    for candidate_dir in candidate_dirs:
        candidate_file = candidate_dir / f"{model_name}.py"
        if candidate_file.exists():
            class_obj = load_class_from_file(
                module_name=f"my_traffic_system.dynamic_model_{candidate_dir.name}_{model_name}",
                file_path=candidate_file,
                class_name=model_name,
            )
            return class_obj(config, data_feature)

    search_roots = ", ".join(str(path) for path in candidate_dirs)
    raise FileNotFoundError(f"Unable to locate model file for {model_name} under: {search_roots}")


def install_executor_package_shim() -> None:
    package_name = "libcity.executor"
    abstract_module_name = "libcity.executor.abstract_executor"

    if package_name in sys.modules and abstract_module_name in sys.modules:
        return

    package_dir = REPO_ROOT / "libcity" / "executor"
    abstract_file = package_dir / "abstract_executor.py"

    package_module = types.ModuleType(package_name)
    package_module.__path__ = [str(package_dir.resolve())]
    package_module.__package__ = package_name

    abstract_spec = importlib.util.spec_from_file_location(abstract_module_name, abstract_file)
    if abstract_spec is None or abstract_spec.loader is None:
        raise ImportError(f"Unable to create import spec for executor shim: {abstract_file}")

    abstract_module = importlib.util.module_from_spec(abstract_spec)
    sys.modules[package_name] = package_module
    sys.modules[abstract_module_name] = abstract_module
    abstract_spec.loader.exec_module(abstract_module)

    package_module.abstract_executor = abstract_module
    if hasattr(abstract_module, "AbstractExecutor"):
        package_module.AbstractExecutor = abstract_module.AbstractExecutor


def load_executor_instance(config: ConfigParser, model, data_feature: Dict[str, Any]):
    executor_name = config["executor"]
    candidate_names = [
        f"{camel_to_snake(executor_name)}.py",
        f"{executor_name.replace('Executor', '').lower()}_executor.py",
    ]
    candidate_file = None
    for filename in candidate_names:
        file_path = REPO_ROOT / "libcity" / "executor" / filename
        if file_path.exists():
            candidate_file = file_path
            break

    if candidate_file is None:
        raise FileNotFoundError(
            f"Unable to locate executor file for {executor_name} under {REPO_ROOT / 'libcity' / 'executor'}."
        )

    install_executor_package_shim()
    class_obj = load_class_from_file(
        module_name=f"my_traffic_system.dynamic_executor_{executor_name}",
        file_path=candidate_file,
        class_name=executor_name,
    )
    return class_obj(config, model, data_feature)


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

    logger = get_logger(config, name="my_traffic_system.train_flow_model")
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
    model_cache_file = f"./libcity/cache/{exp_id}/model_cache/{args.model}_{args.dataset}.m"

    if args.train:
        logger.info("Training started.")
        executor.train(train_data, valid_data)
        if args.saved_model:
            executor.save_model(model_cache_file)
            logger.info("Model saved to %s", model_cache_file)
    else:
        cache_path = Path(model_cache_file)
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
        logger.info("Evaluation finished.")
    except Exception as exc:
        logger.warning("Evaluation failed after weights were saved: %s", exc, exc_info=True)
    return {
        "exp_id": exp_id,
        "model": args.model,
        "dataset": args.dataset,
        "dry_run": False,
        "test_result": test_result,
        "model_cache_file": str(Path(model_cache_file).resolve()),
        "exported_weights_path": exported_weights_path,
        "exported_config_path": exported_config_path,
    }


def main() -> None:
    args = build_parser().parse_args()
    result = run_training(args)
    print(result)


if __name__ == "__main__":
    main()
