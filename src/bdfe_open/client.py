"""Portable, hardened LLM API client supporting OpenAI, Anthropic, and OpenAI-compatible endpoints.

Fixes all P0/P1 transport defects identified in the audit:
- Zero hardcoded internal endpoints, key files, or abrupt process-killing calls.
- Explicit UTF-8 SSE decoding with strict chunk validation and response context managers.
- Unified validation for both streaming and non-streaming JSON payloads (rejects 200-OK error bodies).
- Strict monotonic wall-clock deadline enforced across reads, retries, and `Retry-After` backoff.
- No sleeping after the final permitted attempt; sanitized error messages without leaking URLs/keys.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class ProviderConfig:
    provider_type: str = "openai"          # openai | anthropic | openai-compatible
    model: str = "gpt-4o"
    api_key_env: str = "OPENAI_API_KEY"
    base_url: Optional[str] = None
    connect_timeout_sec: float = 30.0
    read_timeout_sec: float = 180.0
    wall_timeout_sec: float = 1800.0
    max_attempts: int = 2


@dataclass
class CompletionResult:
    ok: bool
    text: str
    finish_reason: Optional[str]
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    elapsed_sec: float
    error_category: Optional[str] = None   # None | timeout | refusal | auth | rate_limit | bad_request | transport
    error_message: Optional[str] = None    # Sanitized (never contains API keys or private URLs)


def _sanitize_error(msg: str) -> str:
    """Strip URLs and potential bearer tokens from recorded error strings."""
    import re
    cleaned = re.sub(r"https?://\S+", "<redacted-url>", str(msg))
    cleaned = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "<redacted-key>", cleaned)
    return cleaned[:400]


def _classify_http_error(status: int, body_text: str) -> str:
    low = body_text.lower()
    if status in (401, 403):
        return "auth"
    if status == 429:
        return "rate_limit"
    if any(k in low for k in ("content_policy", "safety", "refus", "policy_violation")):
        return "refusal"
    if 400 <= status < 500:
        return "bad_request"
    return "transport"


class LLMClient:
    """Provider-agnostic chat completion client with monotonic deadlines and safe retries."""

    def __init__(self, cfg: ProviderConfig):
        if cfg.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.cfg = cfg

    def _resolve_endpoint(self) -> tuple[str, Dict[str, str]]:
        api_key = os.environ.get(self.cfg.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {self.cfg.api_key_env}")

        ptype = self.cfg.provider_type.lower()
        if ptype == "anthropic":
            base = (self.cfg.base_url or "https://api.anthropic.com").rstrip("/")
            url = f"{base}/v1/messages"
            headers = {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            return url, headers
        if ptype in ("openai", "openai-compatible"):
            base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
            url = f"{base}/chat/completions"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            return url, headers
        raise ValueError(f"Unsupported provider_type: {self.cfg.provider_type}")

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int = 8192,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        stream: bool = True,
    ) -> CompletionResult:
        import requests

        t0 = time.monotonic()
        deadline = t0 + self.cfg.wall_timeout_sec
        url, headers = self._resolve_endpoint()
        ptype = self.cfg.provider_type.lower()

        if ptype == "anthropic":
            payload: Dict[str, Any] = {
                "model": self.cfg.model,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "max_tokens": max_output_tokens,
            }
            if temperature is not None:
                payload["temperature"] = temperature
            use_stream = False
        else:
            payload = {
                "model": self.cfg.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_completion_tokens": max_output_tokens,
                "stream": bool(stream),
            }
            if stream:
                payload["stream_options"] = {"include_usage": True}
            if temperature is not None:
                payload["temperature"] = temperature
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
            use_stream = bool(stream)

        last_err_cat = "transport"
        last_err_msg = "No attempts executed"

        for attempt in range(1, self.cfg.max_attempts + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                return CompletionResult(
                    ok=False, text="", finish_reason="timeout",
                    prompt_tokens=None, completion_tokens=None,
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    error_category="timeout", error_message="Wall-clock deadline exceeded",
                )
            read_to = min(self.cfg.read_timeout_sec, max(1.0, remaining))
            conn_to = min(self.cfg.connect_timeout_sec, max(1.0, remaining))

            try:
                with requests.post(
                    url, headers=headers, json=payload,
                    timeout=(conn_to, read_to), stream=use_stream,
                ) as resp:
                    if resp.status_code != 200:
                        body = resp.text[:500]
                        last_err_cat = _classify_http_error(resp.status_code, body)
                        last_err_msg = _sanitize_error(f"HTTP {resp.status_code}: {body}")
                        if last_err_cat in ("auth", "refusal", "bad_request"):
                            return CompletionResult(
                                ok=False, text="", finish_reason=last_err_cat,
                                prompt_tokens=None, completion_tokens=None,
                                elapsed_sec=round(time.monotonic() - t0, 3),
                                error_category=last_err_cat, error_message=last_err_msg,
                            )
                        retry_after = resp.headers.get("Retry-After")
                        wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(30.0, 2.0 ** attempt)
                    else:
                        ctype = (resp.headers.get("Content-Type") or "").lower()
                        if use_stream and "text/event-stream" in ctype:
                            res = self._decode_sse(resp, t0, deadline)
                        elif ptype == "anthropic":
                            res = self._decode_anthropic_json(resp, t0)
                        else:
                            res = self._decode_openai_json(resp, t0)
                        if res.ok or res.error_category in ("refusal", "bad_request", "timeout"):
                            return res
                        last_err_cat = res.error_category or "transport"
                        last_err_msg = res.error_message or "Malformed provider payload"
                        wait_s = min(30.0, 2.0 ** attempt)
            except requests.Timeout:
                last_err_cat = "timeout"
                last_err_msg = "Socket timeout"
                wait_s = min(30.0, 2.0 ** attempt)
            except Exception as exc:
                last_err_cat = "transport"
                last_err_msg = _sanitize_error(exc)
                wait_s = min(30.0, 2.0 ** attempt)

            # Never sleep after exhausting final attempt or past wall deadline
            if attempt < self.cfg.max_attempts:
                rem = deadline - time.monotonic()
                if rem <= 1.0:
                    break
                time.sleep(min(wait_s, max(0.0, rem - 1.0)))

        return CompletionResult(
            ok=False, text="", finish_reason=last_err_cat,
            prompt_tokens=None, completion_tokens=None,
            elapsed_sec=round(time.monotonic() - t0, 3),
            error_category=last_err_cat, error_message=last_err_msg,
        )

    def _decode_sse(self, resp: Any, t0: float, deadline: float) -> CompletionResult:
        chunks: list[str] = []
        finish_reason: Optional[str] = None
        prompt_tok: Optional[int] = None
        comp_tok: Optional[int] = None
        saw_done = False

        for raw_line in resp.iter_lines(decode_unicode=False):
            if time.monotonic() > deadline:
                return CompletionResult(
                    ok=False, text="", finish_reason="timeout",
                    prompt_tokens=prompt_tok, completion_tokens=comp_tok,
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    error_category="timeout", error_message="Wall-clock deadline exceeded mid-stream",
                )
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                return CompletionResult(
                    ok=False, text="", finish_reason="corrupt_stream",
                    prompt_tokens=prompt_tok, completion_tokens=comp_tok,
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    error_category="transport", error_message="Corrupted SSE JSON chunk",
                )
            if "error" in obj:
                err_txt = _sanitize_error(json.dumps(obj["error"]))
                cat = _classify_http_error(500, err_txt)
                return CompletionResult(
                    ok=False, text="", finish_reason=cat,
                    prompt_tokens=prompt_tok, completion_tokens=comp_tok,
                    elapsed_sec=round(time.monotonic() - t0, 3),
                    error_category=cat, error_message=err_txt,
                )
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tok = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    comp_tok = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                delta = c0.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    chunks.append(delta["content"])
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])

        text = "".join(chunks)
        if not text.strip() and finish_reason != "length":
            return CompletionResult(
                ok=False, text="", finish_reason=finish_reason or "empty",
                prompt_tokens=prompt_tok, completion_tokens=comp_tok,
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport",
                error_message="Empty completion stream" + ("" if saw_done else " (missing [DONE])"),
            )
        return CompletionResult(
            ok=True, text=text, finish_reason=finish_reason or ("stop" if saw_done else "unknown"),
            prompt_tokens=prompt_tok, completion_tokens=comp_tok,
            elapsed_sec=round(time.monotonic() - t0, 3),
        )

    def _decode_openai_json(self, resp: Any, t0: float) -> CompletionResult:
        try:
            obj = resp.json()
        except Exception as exc:
            return CompletionResult(
                ok=False, text="", finish_reason="bad_json",
                prompt_tokens=None, completion_tokens=None,
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport", error_message=_sanitize_error(exc),
            )
        if "error" in obj:
            err_txt = _sanitize_error(json.dumps(obj["error"]))
            cat = _classify_http_error(400, err_txt)
            return CompletionResult(
                ok=False, text="", finish_reason=cat,
                prompt_tokens=None, completion_tokens=None,
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category=cat, error_message=err_txt,
            )
        usage = obj.get("usage") or {}
        choices = obj.get("choices") or []
        if not choices:
            return CompletionResult(
                ok=False, text="", finish_reason="empty",
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport", error_message="No choices in JSON response",
            )
        c0 = choices[0]
        msg = c0.get("message") or {}
        text = msg.get("content") or ""
        fin = c0.get("finish_reason")
        if not text.strip() and fin != "length":
            return CompletionResult(
                ok=False, text="", finish_reason=fin or "empty",
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport", error_message="Empty message content",
            )
        return CompletionResult(
            ok=True, text=text, finish_reason=fin or "stop",
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            elapsed_sec=round(time.monotonic() - t0, 3),
        )

    def _decode_anthropic_json(self, resp: Any, t0: float) -> CompletionResult:
        try:
            obj = resp.json()
        except Exception as exc:
            return CompletionResult(
                ok=False, text="", finish_reason="bad_json",
                prompt_tokens=None, completion_tokens=None,
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport", error_message=_sanitize_error(exc),
            )
        if obj.get("type") == "error":
            err_txt = _sanitize_error(json.dumps(obj.get("error", obj)))
            cat = _classify_http_error(400, err_txt)
            return CompletionResult(
                ok=False, text="", finish_reason=cat,
                prompt_tokens=None, completion_tokens=None,
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category=cat, error_message=err_txt,
            )
        blocks = obj.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = obj.get("usage") or {}
        fin = obj.get("stop_reason")
        if not text.strip() and fin != "max_tokens":
            return CompletionResult(
                ok=False, text="", finish_reason=fin or "empty",
                prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
                elapsed_sec=round(time.monotonic() - t0, 3),
                error_category="transport", error_message="Empty Anthropic content blocks",
            )
        return CompletionResult(
            ok=True, text=text, finish_reason=fin or "end_turn",
            prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
            elapsed_sec=round(time.monotonic() - t0, 3),
        )
