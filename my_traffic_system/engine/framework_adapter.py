from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_ROOT = REPO_ROOT / "my_traffic_system"
RUNTIME_CACHE_ROOT = SYSTEM_ROOT / "runtime_cache"
LEGACY_CACHE_ROOT = REPO_ROOT / "libcity" / "cache"


def prepare_project_environment() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    os.chdir(REPO_ROOT)


def ensure_runtime_cache_root() -> Path:
    RUNTIME_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return RUNTIME_CACHE_ROOT


def get_runtime_experiment_dir(exp_id: int | str) -> Path:
    return ensure_runtime_cache_root() / str(exp_id)


def get_legacy_experiment_dir(exp_id: int | str) -> Path:
    return LEGACY_CACHE_ROOT / str(exp_id)


def sync_legacy_directory_to_runtime(exp_id: int | str, relative_subdir: str) -> Path | None:
    source_dir = get_legacy_experiment_dir(exp_id) / relative_subdir
    if not source_dir.exists():
        return None

    target_dir = get_runtime_experiment_dir(exp_id) / relative_subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    for file_path in source_dir.glob("*"):
        if file_path.is_file():
            shutil.copy2(file_path, target_dir / file_path.name)
    return target_dir


prepare_project_environment()

from libcity.config import ConfigParser  # noqa: E402
from libcity.data import get_dataset  # noqa: E402
from libcity.data.batch import Batch  # noqa: E402
from libcity.utils import get_logger, get_model, set_random_seed  # noqa: E402
