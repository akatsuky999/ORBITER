from __future__ import annotations

import json
import time
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import LLMEndpointConfig

T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):
    def complete(
        self, messages: list[dict[str, str]], response_model: type[T], *, role: str
    ) -> T: ...


class StructuredOutputError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    pass


class OpenAIStructuredClient:
    def __init__(self, config: LLMEndpointConfig):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "the `openai` package is required for agent execution"
            ) from exc
        self.config = config
        self._client = OpenAI(
            api_key=config.resolved_api_key(),
            base_url=config.base_url.rstrip("/"),
            timeout=config.timeout_s,
            max_retries=0,
        )
        self.request_count = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self.call_log: list[dict[str, Any]] = []

    def complete(
        self, messages: list[dict[str, str]], response_model: type[T], *, role: str
    ) -> T:
        validation_errors: list[str] = []
        current = list(messages)
        if self.config.structured_output == "json_object":
            current.append(
                {
                    "role": "user",
                    "content": "Respond with one JSON object that validates against this schema: "
                    + json.dumps(
                        response_model.model_json_schema(), ensure_ascii=False
                    ),
                }
            )
        for repair_attempt in range(2):
            try:
                parsed, raw = self._request_with_retry(current, response_model)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                request_id = getattr(exc, "request_id", None)
                details = [f"type={type(exc).__name__}"]
                if status is not None:
                    details.append(f"status={status}")
                if request_id:
                    details.append(f"request_id={request_id}")
                raise LLMRequestError(
                    f"{role} request failed ({', '.join(details)})"
                ) from None
            try:
                if isinstance(parsed, response_model):
                    return parsed
                if isinstance(parsed, BaseModel):
                    return response_model.model_validate(parsed.model_dump(mode="json"))
                if isinstance(parsed, dict):
                    return response_model.model_validate(parsed)
                return response_model.model_validate_json(str(parsed))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                validation_errors.append(str(exc))
                if repair_attempt == 0:
                    current = [
                        *messages,
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": f"Return one corrected JSON object only. The previous object failed schema validation: {exc}. Required schema: {json.dumps(response_model.model_json_schema(), ensure_ascii=False)}",
                        },
                    ]
        raise StructuredOutputError(
            f"{role} failed structured-output validation after one repair: "
            + " | ".join(validation_errors)
        )

    def _request_with_retry(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> tuple[Any, str]:
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return self._request_once(messages, response_model)
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "status_code", None)
                retryable = (
                    status in {408, 409, 429, 500, 502, 503, 504} or status is None
                )
                if not retryable or attempt >= self.config.max_retries:
                    raise
                delay = self.config.retry_backoff_s * 2**attempt
                if delay:
                    time.sleep(delay)
        assert last_error is not None
        raise last_error

    def _request_once(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> tuple[Any, str]:
        self.request_count += 1
        before = dict(self.usage)
        started = time.perf_counter()
        status = "ok"
        try:
            if self.config.api_mode == "responses":
                return self._responses_request(messages, response_model)
            return self._chat_request(messages, response_model)
        except Exception as exc:
            status = f"error:{getattr(exc, 'status_code', None) or type(exc).__name__}"
            raise
        finally:
            self.call_log.append(
                {
                    "latency_s": round(time.perf_counter() - started, 4),
                    "status": status,
                    **{key: self.usage[key] - before[key] for key in self.usage},
                }
            )

    def _responses_request(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> tuple[Any, str]:
        if self.config.structured_output == "json_schema":
            response = self._client.responses.parse(
                model=self.config.model,
                input=messages,
                text_format=response_model,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_output_tokens,
                store=self.config.store,
            )
            self._record_usage(getattr(response, "usage", None))
            parsed = getattr(response, "output_parsed", None)
            raw = getattr(response, "output_text", "") or ""
            if parsed is None:
                parsed = raw
            return (parsed, str(raw))
        response = self._client.responses.create(
            model=self.config.model,
            input=messages,
            text={"format": {"type": "json_object"}},
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            store=self.config.store,
        )
        self._record_usage(getattr(response, "usage", None))
        raw = getattr(response, "output_text", "") or ""
        return (raw, str(raw))

    def _chat_request(
        self, messages: list[dict[str, str]], response_model: type[T]
    ) -> tuple[Any, str]:
        if self.config.structured_output == "json_schema":
            response = self._client.chat.completions.parse(
                model=self.config.model,
                messages=messages,
                response_format=response_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_output_tokens,
                store=self.config.store,
                extra_body=self.config.extra_body or None,
            )
            self._record_usage(getattr(response, "usage", None))
            message = response.choices[0].message
            raw = message.content or ""
            parsed = getattr(message, "parsed", None)
            return (parsed if parsed is not None else raw, raw)
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=self.config.temperature,
            max_tokens=self.config.max_output_tokens,
            store=self.config.store,
            extra_body=self.config.extra_body or None,
        )
        self._record_usage(getattr(response, "usage", None))
        raw = response.choices[0].message.content or ""
        return (raw, raw)

    def _record_usage(self, usage: Any) -> None:
        if usage is None:
            return
        input_tokens = int(
            getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0)) or 0
        )
        output_tokens = int(
            getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0)) or 0
        )
        total_tokens = int(
            getattr(usage, "total_tokens", input_tokens + output_tokens) or 0
        )
        self.usage["input_tokens"] += input_tokens
        self.usage["output_tokens"] += output_tokens
        self.usage["total_tokens"] += total_tokens
