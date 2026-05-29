"""
配置加载模块：管理 local_settings.json 和环境变量。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from my_traffic_system.engine import REPO_ROOT

LOGGER = logging.getLogger("my_traffic_system.config_loader")

# 配置文件路径
LOCAL_SETTINGS_PATH = REPO_ROOT / "my_traffic_system" / "local_settings.json"

# 本地设置缓存（按文件修改时间戳刷新）
_LOCAL_SETTINGS_CACHE: Optional[Dict[str, Any]] = None
_LOCAL_SETTINGS_MTIME: Optional[float] = None


def load_local_settings() -> Dict[str, Any]:
    """加载 local_settings.json 并按 mtime 缓存，避免每次请求都解析文件。"""
    global _LOCAL_SETTINGS_CACHE, _LOCAL_SETTINGS_MTIME

    if not LOCAL_SETTINGS_PATH.exists():
        _LOCAL_SETTINGS_CACHE = {}
        _LOCAL_SETTINGS_MTIME = None
        return _LOCAL_SETTINGS_CACHE

    try:
        current_mtime = LOCAL_SETTINGS_PATH.stat().st_mtime
    except OSError:
        _LOCAL_SETTINGS_CACHE = {}
        _LOCAL_SETTINGS_MTIME = None
        return _LOCAL_SETTINGS_CACHE

    if _LOCAL_SETTINGS_CACHE is not None and _LOCAL_SETTINGS_MTIME == current_mtime:
        return _LOCAL_SETTINGS_CACHE

    try:
        with LOCAL_SETTINGS_PATH.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        LOGGER.warning("Failed to parse %s: %s", LOCAL_SETTINGS_PATH, exc)
        _LOCAL_SETTINGS_CACHE = {}
        _LOCAL_SETTINGS_MTIME = current_mtime
        return _LOCAL_SETTINGS_CACHE

    if not isinstance(data, dict):
        LOGGER.warning("local_settings.json top-level value is not a dict, ignoring.")
        _LOCAL_SETTINGS_CACHE = {}
        _LOCAL_SETTINGS_MTIME = current_mtime
        return _LOCAL_SETTINGS_CACHE

    _LOCAL_SETTINGS_CACHE = data
    _LOCAL_SETTINGS_MTIME = current_mtime
    LOGGER.info("Reloaded local_settings.json (mtime=%.6f)", current_mtime)
    return _LOCAL_SETTINGS_CACHE


def reset_local_settings_cache() -> None:
    """清除本地设置缓存（用于测试）。"""
    global _LOCAL_SETTINGS_CACHE, _LOCAL_SETTINGS_MTIME
    _LOCAL_SETTINGS_CACHE = None
    _LOCAL_SETTINGS_MTIME = None


def get_setting(name: str, default: str = "") -> str:
    """
    获取配置项：环境变量 > local_settings.json > 代码默认值。
    环境变量名使用 MY_TRAFFIC_ 前缀。
    """
    env_key = f"MY_TRAFFIC_{name}"
    env_value = os.getenv(env_key)
    if env_value is not None:
        return env_value

    settings = load_local_settings()
    if name in settings:
        return str(settings[name])

    return default


def get_int_setting(name: str, default: int = 0, minimum: Optional[int] = None) -> int:
    """获取整数配置项，支持最小值限制。"""
    raw = get_setting(name, str(default))
    try:
        parsed = int(raw)
    except (ValueError, TypeError):
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    return parsed


def parse_cors_origins() -> list:
    """解析 CORS 来源列表（环境变量 MY_TRAFFIC_CORS_ORIGINS，逗号分隔）。"""
    # 安全加固：默认仅允许开发环境地址，生产环境必须显式配置
    default_origins = "http://localhost:5173,http://localhost:4173,http://127.0.0.1:5173,http://127.0.0.1:4173"
    raw = os.getenv("MY_TRAFFIC_CORS_ORIGINS", default_origins).strip()
    if not raw:
        return [origin.strip() for origin in default_origins.split(",")]
    if raw == "*":
        LOGGER.warning("CORS configured to allow all origins ('*'). This is insecure for production!")
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    # 验证 URL 格式
    valid_origins = []
    for origin in origins:
        if origin.startswith(("http://", "https://")):
            valid_origins.append(origin)
        else:
            LOGGER.warning("Invalid CORS origin ignored (must start with http:// or https://): %s", origin)
    return valid_origins if valid_origins else [origin.strip() for origin in default_origins.split(",")]


def env_flag(name: str, default: bool = False) -> bool:
    """读取布尔环境变量（true/1/yes 为真）。"""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("true", "1", "yes")


def mask_secret(value: str) -> str:
    """对密钥进行脱敏处理，保留前 7 位和后 4 位。"""
    if not value or len(value) < 12:
        return "***"
    return f"{value[:7]}...{value[-4:]}"
