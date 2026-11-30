"""Stateless Qwen API client using an OpenAI-compatible chat completions endpoint.

Every request sent through :class:`QwenClient` is completely stateless: the
caller must supply the full ``messages`` list (system instructions, compressed
or recent conversation history, retrieved RAG/OCR context, and the current user
query) on every invocation.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import logging
import mimetypes
import os
from pathlib import Path
import time
from typing import Any, Literal, Mapping, Sequence, TypedDict

try:
    import requests
except ImportError:  # pragma: no cover - handled gracefully at runtime
    requests = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)

DEFAULT_QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-plus"
VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ChatMessage(TypedDict):
    """OpenAI-compatible chat message payload."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]]


class QwenClientError(RuntimeError):
    """Base exception for Qwen API client failures."""


class QwenConfigurationError(QwenClientError):
    """Raised when required client configuration or dependencies are missing."""


class QwenAuthenticationError(QwenClientError):
    """Raised when the Qwen API rejects credentials (HTTP 401/403)."""


class QwenRateLimitError(QwenClientError):
    """Raised when rate limits persist after all configured retries."""


class QwenAPIError(QwenClientError):
    """Raised for non-retryable or exhausted HTTP/API errors."""

    def __init__(self, message: str, status_code: int | None = None, response_body: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


@dataclass(slots=True)
class QwenConfig:
    """Configuration for connecting to an OpenAI-compatible Qwen endpoint."""

    api_key: str
    base_url: str = DEFAULT_QWEN_BASE_URL
    model: str = DEFAULT_QWEN_MODEL
    timeout_seconds: float = 60.0
    max_retries: int = 3
    backoff_factor: float = 1.5
    default_temperature: float = 0.2
    default_max_tokens: int | None = None

    @classmethod
    def from_env(
        cls,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> QwenConfig:
        """Load configuration from environment variables with optional overrides.

        Supports both ``QWEN_*`` variables and UNIMATE's existing ``DASHSCOPE_*`` /
        ``AI_MODEL`` variables.
        """
        resolved_key = (
            api_key
            or os.getenv("QWEN_API_KEY", "")
            or os.getenv("DASHSCOPE_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise QwenConfigurationError(
                "QWEN_API_KEY or DASHSCOPE_API_KEY is not set. Provide it via environment variable or constructor argument."
            )

        resolved_base_url = (
            base_url
            or os.getenv("QWEN_BASE_URL")
            or os.getenv("DASHSCOPE_BASE_URL")
            or DEFAULT_QWEN_BASE_URL
        ).strip()
        resolved_model = (
            model
            or os.getenv("QWEN_MODEL")
            or os.getenv("AI_MODEL")
            or DEFAULT_QWEN_MODEL
        ).strip()

        raw_timeout = os.getenv("QWEN_TIMEOUT_SECONDS")
        resolved_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else _parse_positive_float(raw_timeout, default=60.0, name="QWEN_TIMEOUT_SECONDS")
        )

        raw_retries = os.getenv("QWEN_MAX_RETRIES")
        resolved_retries = (
            max_retries
            if max_retries is not None
            else _parse_non_negative_int(raw_retries, default=3, name="QWEN_MAX_RETRIES")
        )

        return cls(
            api_key=resolved_key,
            base_url=resolved_base_url,
            model=resolved_model,
            timeout_seconds=resolved_timeout,
            max_retries=resolved_retries,
        )


@dataclass(slots=True)
class QwenResponse:
    """Normalized response returned by :meth:`QwenClient.chat`."""

    content: str
    model: str
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _parse_positive_float(raw: str | None, *, default: float, name: str) -> float:
    if not raw or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise QwenConfigurationError(f"Invalid float for {name}: {raw!r}") from exc
    if value <= 0:
        raise QwenConfigurationError(f"{name} must be > 0, got {value}")
    return value


def _parse_non_negative_int(raw: str | None, *, default: int, name: str) -> int:
    if not raw or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise QwenConfigurationError(f"Invalid integer for {name}: {raw!r}") from exc
    if value < 0:
        raise QwenConfigurationError(f"{name} must be >= 0, got {value}")
    return value


class QwenClient:
    """Stateless HTTP client for Qwen OpenAI-compatible chat completions."""

    def __init__(
        self,
        config: QwenConfig | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        session: Any | None = None,
    ) -> None:
        if requests is None and session is None:
            raise QwenConfigurationError(
                "The 'requests' package is required for QwenClient. Install it via `pip install requests`."
            )

        if config is not None:
            self.config = config
        else:
            self.config = QwenConfig.from_env(
                api_key=api_key,
                base_url=base_url,
                model=model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )

        self._session = session if session is not None else requests.Session()
        self._endpoint = self._build_endpoint(self.config.base_url)

    @staticmethod
    def _build_endpoint(base_url: str) -> str:
        cleaned = base_url.strip().rstrip("/")
        if cleaned.endswith("/chat/completions"):
            return cleaned
        return f"{cleaned}/chat/completions"

    @staticmethod
    def _validate_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not messages:
            raise ValueError("messages must be a non-empty sequence of chat messages.")

        normalized: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            role = msg.get("role")
            content = msg.get("content")
            if role not in VALID_ROLES:
                raise ValueError(
                    f"Message at index {idx} has invalid role {role!r}. Expected one of {sorted(VALID_ROLES)}."
                )
            if isinstance(content, str):
                if not content.strip():
                    raise ValueError(f"Message at index {idx} must have non-empty string 'content'.")
            elif isinstance(content, list):
                if not content:
                    raise ValueError(f"Message at index {idx} must have non-empty multimodal 'content'.")
            else:
                raise ValueError(f"Message at index {idx} must have string or list 'content'.")
            normalized.append({"role": str(role), "content": content})
        return normalized

    @staticmethod
    def _compute_retry_delay(attempt: int, backoff_factor: float, retry_after: str | None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after.strip())
                if parsed > 0:
                    return min(parsed, 60.0)
            except ValueError:
                pass
        return min(backoff_factor * (2 ** attempt), 30.0)

    @staticmethod
    def _extract_error_message(response: Any) -> str:
        text = getattr(response, "text", "") or ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
                if payload.get("message"):
                    return str(payload["message"])
        except Exception:
            pass
        return text[:500] if text else f"HTTP {getattr(response, 'status_code', 'unknown')}"

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> QwenResponse:
        """Send a stateless chat completion request with the full message list."""
        normalized_messages = self._validate_messages(messages)
        target_model = (model or self.config.model).strip()

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": normalized_messages,
            "temperature": (
                self.config.default_temperature if temperature is None else temperature
            ),
        }
        resolved_max_tokens = (
            self.config.default_max_tokens if max_tokens is None else max_tokens
        )
        if resolved_max_tokens is not None:
            payload["max_tokens"] = resolved_max_tokens
        if extra_params:
            for key, value in extra_params.items():
                if key not in {"model", "messages"}:
                    payload[key] = value

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        total_attempts = self.config.max_retries + 1

        for attempt in range(total_attempts):
            try:
                response = self._session.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                )
            except Exception as exc:
                last_exc = exc
                is_transient = (
                    requests is not None
                    and isinstance(exc, (requests.Timeout, requests.ConnectionError))
                ) or isinstance(exc, (TimeoutError, ConnectionError))
                if is_transient and attempt + 1 < total_attempts:
                    delay = self._compute_retry_delay(attempt, self.config.backoff_factor, None)
                    logger.warning(
                        "Qwen API network error (%s). Retrying in %.2fs (attempt %d/%d).",
                        type(exc).__name__,
                        delay,
                        attempt + 1,
                        total_attempts,
                    )
                    time.sleep(delay)
                    continue
                raise QwenAPIError(
                    f"Request to Qwen API failed: {type(exc).__name__}: {exc}"
                ) from exc

            status_code = int(getattr(response, "status_code", 0))

            if status_code in (401, 403):
                err_msg = self._extract_error_message(response)
                raise QwenAuthenticationError(
                    f"Qwen API authentication failed (HTTP {status_code}): {err_msg}"
                )

            if status_code in RETRYABLE_STATUS_CODES:
                err_msg = self._extract_error_message(response)
                if attempt + 1 < total_attempts:
                    retry_after = None
                    resp_headers = getattr(response, "headers", None)
                    if resp_headers is not None:
                        retry_after = resp_headers.get("Retry-After")
                    delay = self._compute_retry_delay(
                        attempt, self.config.backoff_factor, retry_after
                    )
                    logger.warning(
                        "Qwen API returned HTTP %d (%s). Retrying in %.2fs (attempt %d/%d).",
                        status_code,
                        err_msg,
                        delay,
                        attempt + 1,
                        total_attempts,
                    )
                    time.sleep(delay)
                    continue

                if status_code == 429:
                    raise QwenRateLimitError(
                        f"Qwen API rate limit exceeded after {total_attempts} attempts: {err_msg}"
                    )
                raise QwenAPIError(
                    f"Qwen API returned HTTP {status_code} after {total_attempts} attempts: {err_msg}",
                    status_code=status_code,
                    response_body=getattr(response, "text", None),
                )

            if status_code < 200 or status_code >= 300:
                err_msg = self._extract_error_message(response)
                raise QwenAPIError(
                    f"Qwen API error (HTTP {status_code}): {err_msg}",
                    status_code=status_code,
                    response_body=getattr(response, "text", None),
                )

            try:
                data = response.json()
            except ValueError as exc:
                raise QwenAPIError(
                    "Qwen API returned non-JSON response payload.",
                    status_code=status_code,
                    response_body=getattr(response, "text", None),
                ) from exc

            return self._parse_completion_payload(data, fallback_model=target_model)

        raise QwenAPIError(f"Qwen API request failed after retries: {last_exc}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Convenience wrapper for single-turn stateless system + user completions."""
        resp = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.content

    def extract_text_from_image_bytes(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        model: str | None = None,
    ) -> str:
        """Fallback OCR using a Qwen VL model when local OCR binaries are unavailable."""
        encoded = base64.b64encode(image_bytes).decode("ascii")
        target_model = (
            model
            or os.getenv("QWEN_OCR_MODEL")
            or os.getenv("AI_MODEL")
            or "qwen-vl-ocr"
        ).strip()
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Extract and transcribe all visible text accurately in its original "
                            "language (Arabic/English), preserving structure and equations. "
                            "Return only the extracted text."
                        ),
                    },
                ],
            }
        ]
        resp = self.chat(messages, model=target_model, temperature=0.0)
        return resp.content.strip()

    def extract_text_from_image_file(
        self,
        image_path: str | Path,
        *,
        model: str | None = None,
    ) -> str:
        """Read an image file and extract text using Qwen VL OCR."""
        path = Path(image_path)
        mime_type, _ = mimetypes.guess_type(str(path))
        return self.extract_text_from_image_bytes(
            path.read_bytes(),
            mime_type=mime_type or "image/png",
            model=model,
        )

    @staticmethod
    def _parse_completion_payload(data: Any, *, fallback_model: str) -> QwenResponse:
        if not isinstance(data, dict):
            raise QwenAPIError("Unexpected Qwen API JSON response type (expected object).")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise QwenAPIError("Qwen API response missing 'choices' list.")

        first = choices[0]
        if not isinstance(first, dict):
            raise QwenAPIError("Malformed choice entry in Qwen API response.")

        message = first.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise QwenAPIError("Qwen API choice missing 'message.content' string.")

        raw_usage = data.get("usage")
        usage: dict[str, int] = {}
        if isinstance(raw_usage, dict):
            for key, val in raw_usage.items():
                if isinstance(val, int):
                    usage[str(key)] = val

        return QwenResponse(
            content=message["content"],
            model=str(data.get("model") or fallback_model),
            finish_reason=(
                str(first["finish_reason"]) if first.get("finish_reason") is not None else None
            ),
            usage=usage,
            raw=data,
        )
