"""
LLM 提供商抽象基类和实现。
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from my_traffic_system.config_loader import mask_secret

LOGGER = logging.getLogger("my_traffic_system.llm.provider")


class LLMProvider(ABC):
    """LLM 提供商抽象基类。"""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """提供商名称。"""
        ...

    @abstractmethod
    def call(
        self,
        payload: Dict[str, Any],
        timeout_seconds: int,
    ) -> Dict[str, Any]:
        """调用 LLM API，返回解析后的响应。"""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """检查提供商是否可用（API Key 已配置等）。"""
        ...


class HttpLLMProvider(LLMProvider):
    """基于 HTTP 的 LLM 提供商基类。"""

    def __init__(
        self,
        api_key: str,
        model: str,
        api_url: str,
        provider_label: str,
    ):
        self._api_key = api_key
        self._model = model
        self._api_url = api_url
        self._provider_label = provider_label

    @property
    def provider_name(self) -> str:
        return self._provider_label

    def is_available(self) -> bool:
        return bool(self._api_key)

    def call(
        self,
        payload: Dict[str, Any],
        timeout_seconds: int,
    ) -> Dict[str, Any]:
        """调用 LLM API（使用 httpx 连接池 + 指数退避重试）。"""
        import httpx

        masked_key = mask_secret(self._api_key)
        max_retries = 3
        last_error = ""

        for attempt in range(max_retries):
            start_time = time.time()
            try:
                with httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=10.0)) as client:
                    response = client.post(
                        self._api_url,
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    response.raise_for_status()

                elapsed_ms = (time.time() - start_time) * 1000
                LOGGER.info("%s API responded in %.0fms (attempt %d)", self._provider_label, elapsed_ms, attempt + 1)
                return response.json()

            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                error_body = exc.response.text[:400] if exc.response.text else ""
                last_error = f"HTTP {status_code}: {error_body}"

                if status_code < 500 or attempt == max_retries - 1:
                    LOGGER.warning("%s API failed (HTTP %d): %s", self._provider_label, status_code, error_body)
                    break
                LOGGER.info("%s API retrying after %ds (attempt %d/%d)", self._provider_label, 2 ** attempt, attempt + 1, max_retries)
                time.sleep(2 ** attempt)

            except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout) as exc:
                last_error = f"Connection error: {exc}"
                if attempt == max_retries - 1:
                    LOGGER.warning("%s API connection failed: %s", self._provider_label, exc)
                    break
                LOGGER.info("%s API retrying after %ds (attempt %d/%d)", self._provider_label, 2 ** attempt, attempt + 1, max_retries)
                time.sleep(2 ** attempt)

            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                LOGGER.warning("%s API unexpected error: %s", self._provider_label, exc)
                break

        raise ConnectionError(f"{self._provider_label} API failed after {max_retries} attempts: {last_error}")


class DeepSeekProvider(HttpLLMProvider):
    """DeepSeek LLM 提供商。"""

    def __init__(self, api_key: str, model: str = "deepseek-v4-pro", api_url: str = "https://api.deepseek.com/chat/completions"):
        super().__init__(api_key=api_key, model=model, api_url=api_url, provider_label="DeepSeek")


class QwenProvider(HttpLLMProvider):
    """通义千问 LLM 提供商。"""

    def __init__(self, api_key: str, model: str = "qwen-plus", api_url: str = "https://dashscope.aliyun.com/compatible-mode/v1/chat/completions"):
        super().__init__(api_key=api_key, model=model, api_url=api_url, provider_label="Qwen")


class LLMProviderRegistry:
    """LLM 提供商注册表。"""

    def __init__(self):
        self._providers: Dict[str, LLMProvider] = {}

    def register(self, provider: LLMProvider) -> None:
        """注册提供商。"""
        self._providers[provider.provider_name.lower()] = provider

    def get_provider(self, name: str) -> Optional[LLMProvider]:
        """获取提供商。"""
        return self._providers.get(name.lower())

    def list_providers(self) -> list:
        """列出所有已注册提供商。"""
        return list(self._providers.values())

    def get_available_providers(self, preferred: Optional[str] = None) -> list:
        """获取可用的提供商列表，按优先级排序。"""
        available = [p for p in self._providers.values() if p.is_available()]
        if preferred:
            preferred_lower = preferred.lower()
            available.sort(key=lambda p: 0 if p.provider_name.lower() == preferred_lower else 1)
        return available
