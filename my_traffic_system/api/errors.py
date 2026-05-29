"""
统一错误码体系。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from fastapi import HTTPException


class ErrorCode(str, Enum):
    """业务错误码枚举。"""
    # 4xx 客户端错误
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    WEIGHTS_NOT_FOUND = "WEIGHTS_NOT_FOUND"
    WEIGHTS_LOAD_FAILED = "WEIGHTS_LOAD_FAILED"
    PATH_FORBIDDEN = "PATH_FORBIDDEN"
    INVALID_INPUT = "INVALID_INPUT"
    DATASET_NAME_INVALID = "DATASET_NAME_INVALID"
    DATASET_RESERVED = "DATASET_RESERVED"
    RATE_LIMITED = "RATE_LIMITED"

    # 5xx 服务端错误
    PREDICTION_FAILED = "PREDICTION_FAILED"
    LLM_PROVIDER_ERROR = "LLM_PROVIDER_ERROR"
    LLM_RESPONSE_PARSE_ERROR = "LLM_RESPONSE_PARSE_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    DATASET_IMPORT_FAILED = "DATASET_IMPORT_FAILED"


class AppError(HTTPException):
    """应用异常基类，携带统一错误码。"""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        status_code: int,
        detail: Optional[Any] = None,
    ):
        self.error_code = code
        self.error_message = message
        super().__init__(status_code=status_code, detail=message)
