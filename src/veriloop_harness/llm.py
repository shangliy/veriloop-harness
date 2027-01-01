"""Zero-dependency LLM clients supporting OpenAI Chat Completions and native Google Gemini Function Calling.

Key leaderboard-grade invariants:
  - Preserves model reasoning (`reasoning_content` for OpenAI-compatible endpoints; raw `thoughtSignature`
    parts for Gemini 3+) across multi-turn tool calls.
  - Respects caller-provided `context_window`, `max_output_tokens`, and `reasoning_effort` without
    imposing hidden hardcoded caps or forced `temperature` overrides.
  - Classifies provider context-window overflow refusals (`is_context_overflow=True`) cleanly so
    the agent loop can compact and retry.
  - Never logs, prints, or exposes API keys to child processes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

# Per-million-token pricing (USD) used for local benchmark accounting
_MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    # (input_non_cached, input_cached, output_incl_thinking)
    "gemini-2.5-flash": (0.30, 0.075, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-3-flash-preview": (0.50, 0.125, 3.00),
    "gemini-3.1-flash-lite": (0.15, 0.0375, 0.60),
    "gemini-3.1-flash-lite-preview": (0.15, 0.0375, 0.60),
}

_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "input token count",
    "context window",
    "too many tokens",
)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""


@dataclass(frozen=True)
class LLMUsage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    wall_clock_sec: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: LLMUsage
    cost_usd: float
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning_content: str = ""
    raw_model_parts: tuple[dict[str, Any], ...] = ()
    finish_reason: str = ""
    error: str = ""
    is_context_overflow: bool = False


def load_api_key_from_file(path: Path | str) -> str:
    """Read raw token or KEY=VALUE from a local key file without ever printing or echoing it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Key file not found: {p}")
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[len("export ") :].strip()
        if "=" in s:
            _, val = s.split("=", 1)
            val = val.strip().strip('"').strip("'")
            if val:
                return val
        else:
            return s
    raise ValueError(f"No API key found in {p}")


def estimate_gemini_cost_usd(model: str, usage: LLMUsage) -> float:
    clean = str(model).removeprefix("gemini/").removeprefix("models/")
    in_p, cached_p, out_p = _MODEL_PRICING_PER_M.get(clean, (0.50, 0.125, 3.00))
    non_cached_in = max(0, usage.input_tokens - usage.cached_tokens)
    out_billed = usage.output_tokens + usage.thinking_tokens
    return round((non_cached_in * in_p + usage.cached_tokens * cached_p + out_billed * out_p) / 1_000_000.0, 6)


def _looks_like_overflow(code: int, detail: str) -> bool:
    if code not in (400, 413, 422):
        return False
    low = detail.lower()
    return "exceeds the maximum" in low or any(m in low for m in _OVERFLOW_MARKERS)


def _image_http_error(code: int, detail: str) -> tuple[str, bool]:
    """Classify privately. Even an opaque refusal can echo the entire request."""
    if code not in (400, 404, 413, 415, 422):
        return f"http_{code}:image_request", False
    low = detail.lower()
    # A generic maximum can refer to image size or dimensions.
    if any(marker in low for marker in _OVERFLOW_MARKERS) or (
        "exceeds the maximum" in low and ("context" in low or "token" in low)
    ):
        return f"http_{code}:context_overflow", True
    return "image_rejected", False


def _safe_parse_json_args(raw: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw, dict):
        return dict(raw), json.dumps(raw, ensure_ascii=False)
    s = str(raw or "").strip()
    if not s:
        return {}, ""
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed, s
    except Exception:
        pass
    return {"_parse_error": f"Invalid JSON arguments: {s[:300]}"}, s


def _openai_tool_to_gemini_decl(tool: Mapping[str, Any]) -> dict[str, Any]:
    fn = tool.get("function") or tool
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    return {
        "name": str(fn["name"]),
        "description": str(fn.get("description") or ""),
        "parameters": _sanitize_gemini_schema(params),
    }


def _sanitize_gemini_schema(schema: Any) -> Any:
    """Convert standard JSON Schema subset into Gemini-compatible OpenAPI schema."""
    if not isinstance(schema, Mapping):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("additionalProperties", "$schema", "default"):
            continue
        if k == "properties" and isinstance(v, Mapping):
            out["properties"] = {pk: _sanitize_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = _sanitize_gemini_schema(v)
        else:
            out[k] = v
    return out


class OpenAIChatClient:
    """OpenAI-compatible Chat Completions client (Harbor / Harness-Leaderboard / vLLM / SGLang / routers)."""

    protocol = "openai"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        key_file: Path | str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_sec: int = 180,
        max_retries: int = 5,
    ) -> None:
        self.model = str(model)
        self.base_url = str(base_url).rstrip("/")
        resolved = api_key or os.environ.get(api_key_env) or ""
        if not resolved and key_file:
            resolved = load_api_key_from_file(key_file)
        self._api_key = resolved
        self.reasoning_effort = reasoning_effort.strip() if isinstance(reasoning_effort, str) and reasoning_effort.strip() else None
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens if (max_output_tokens is not None and max_output_tokens > 0) else None
        self.timeout_sec = int(timeout_sec)
        self.max_retries = int(max_retries)

    supports_image_parts = True

    def _build_messages(self, system_prompt: str, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        for m in messages:
            role = str(m.get("role") or "user")
            if role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("reasoning_content"):
                    msg["reasoning_content"] = str(m["reasoning_content"])
                tcs = m.get("tool_calls") or []
                if tcs:
                    msg["tool_calls"] = [
                        {
                            "id": str(tc["id"]),
                            "type": "function",
                            "function": {
                                "name": str(tc["name"]),
                                "arguments": tc.get("raw_arguments") or json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for tc in tcs
                    ]
                    if not msg["content"]:
                        msg["content"] = None
                out.append(msg)
            elif role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(m.get("tool_call_id") or ""),
                        "content": m.get("content") if isinstance(m.get("content"), (str, list)) else str(m.get("content") or ""),
                    }
                )
            else:
                out.append({"role": "user", "content": m.get("content") if isinstance(m.get("content"), (str, list)) else str(m.get("content") or "")})
        return out

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        allowed_tools: Sequence[str] | None = None,
    ) -> LLMResponse:
        endpoint = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(system_prompt, messages),
        }
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = "auto"
        if self.max_output_tokens is not None:
            body["max_completion_tokens"] = self.max_output_tokens
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)

        with_images = any(
            isinstance(part, Mapping) and part.get("type") == "image_url"
            for msg in body["messages"] if isinstance(msg.get("content"), list)
            for part in msg["content"]
        )
        raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        t0 = time.monotonic()
        last_err = ""
        overflow = False
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(endpoint, data=raw_bytes, method="POST", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                u = data.get("usage") or {}
                pdet = u.get("prompt_tokens_details") or {}
                cdet = u.get("completion_tokens_details") or {}
                in_tok = int(u.get("prompt_tokens") or 0)
                cached_tok = int(pdet.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
                r_tok = int(cdet.get("reasoning_tokens") or 0)
                c_tok = int(u.get("completion_tokens") or 0)
                out_tok = max(0, c_tok - r_tok) if (r_tok > 0 and c_tok >= r_tok) else c_tok
                usage = LLMUsage(
                    input_tokens=in_tok,
                    cached_tokens=cached_tok,
                    output_tokens=out_tok,
                    thinking_tokens=r_tok,
                    wall_clock_sec=elapsed,
                )
                choices = data.get("choices") or []
                text = ""
                reasoning = ""
                finish_reason = ""
                parsed_calls: list[ToolCall] = []
                if choices:
                    ch = choices[0]
                    finish_reason = str(ch.get("finish_reason") or "")
                    msg = ch.get("message") or {}
                    text = str(msg.get("content") or "").strip()
                    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    for idx, tc in enumerate(msg.get("tool_calls") or []):
                        fn = tc.get("function") or {}
                        args_dict, raw_args = _safe_parse_json_args(fn.get("arguments"))
                        parsed_calls.append(
                            ToolCall(
                                id=str(tc.get("id") or f"call_{idx}"),
                                name=str(fn.get("name") or ""),
                                arguments=args_dict,
                                raw_arguments=raw_args,
                            )
                        )
                return LLMResponse(
                    text=text,
                    usage=usage,
                    cost_usd=estimate_gemini_cost_usd(self.model, usage),
                    tool_calls=tuple(parsed_calls),
                    reasoning_content=reasoning,
                    finish_reason=finish_reason,
                )
            except urllib.error.HTTPError as exc:
                code = exc.code
                try:
                    detail = exc.read(2048).decode("utf-8", errors="replace")[:500]
                except Exception:
                    detail = str(exc)
                if with_images:
                    last_err, overflow = _image_http_error(code, detail)
                else:
                    last_err = f"http_{code}:{detail}"
                    overflow = _looks_like_overflow(code, detail)
                if overflow:
                    break
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(20.0, 2.0 * (2**attempt)))
                    continue
                break
            except Exception as exc:
                last_err = "image_transport_error" if with_images else f"{type(exc).__name__}:{str(exc)[:240]}"
                if attempt < self.max_retries:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                break

        return LLMResponse(
            text="",
            usage=LLMUsage(wall_clock_sec=round(time.monotonic() - t0, 3)),
            cost_usd=0.0,
            error=last_err or "unknown_llm_error",
            is_context_overflow=overflow,
        )


_GEMINI_THINKING_LEVELS = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH"})


class GeminiClient:
    """Native Google Gemini `generateContent` REST client with full Function Calling & thoughtSignature support."""

    protocol = "gemini"

    def __init__(
        self,
        *,
        model: str = "gemini-3-flash-preview",
        api_key: str | None = None,
        key_file: Path | str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = 8192,
        reasoning_effort: str | None = None,
        timeout_sec: int = 120,
        max_retries: int = 5,
    ) -> None:
        self.model = str(model).removeprefix("gemini/").removeprefix("models/")
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not resolved_key and key_file:
            resolved_key = load_api_key_from_file(key_file)
        if not resolved_key:
            raise ValueError("GeminiClient requires api_key, GEMINI_API_KEY env var, or key_file")
        self._api_key = resolved_key
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens if (max_output_tokens is not None and max_output_tokens > 0) else None
        if reasoning_effort is not None and str(reasoning_effort).strip():
            norm_effort = str(reasoning_effort).strip().upper()
            if norm_effort not in _GEMINI_THINKING_LEVELS:
                raise ValueError(
                    f"Unsupported Gemini reasoning_effort={reasoning_effort!r}; expected one of {sorted(_GEMINI_THINKING_LEVELS)}"
                )
            self.reasoning_effort: str | None = norm_effort
        else:
            self.reasoning_effort = None
        self.timeout_sec = int(timeout_sec)
        self.max_retries = int(max_retries)

    def _build_contents(self, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Translate canonical messages (user / assistant+tool_calls / tool results) into Gemini `contents`."""
        contents: list[dict[str, Any]] = []
        i = 0
        n = len(messages)
        while i < n:
            m = messages[i]
            role = str(m.get("role") or "user")
            if role in ("assistant", "model"):
                raw_parts = m.get("raw_model_parts")
                if raw_parts:
                    parts = list(raw_parts)
                else:
                    parts = []
                    txt = str(m.get("content") or "")
                    if txt:
                        parts.append({"text": txt})
                    for tc in m.get("tool_calls") or []:
                        parts.append({"functionCall": {"name": str(tc["name"]), "args": dict(tc.get("arguments") or {})}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
                i += 1
            elif role == "tool":
                # Batch consecutive tool responses into a single Gemini user turn of functionResponse parts
                fr_parts: list[dict[str, Any]] = []
                while i < n and str(messages[i].get("role") or "") == "tool":
                    tm = messages[i]
                    resp_obj: dict[str, Any] = {"output": str(tm.get("content") or "")}
                    if tm.get("is_error"):
                        resp_obj["is_error"] = True
                    fr_parts.append(
                        {
                            "functionResponse": {
                                "name": str(tm.get("name") or "tool"),
                                "response": resp_obj,
                            }
                        }
                    )
                    i += 1
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].extend(fr_parts)
                else:
                    contents.append({"role": "user", "parts": fr_parts})
            else:
                part = {"text": str(m.get("content") or "")}
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
                i += 1
        return contents

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        allowed_tools: Sequence[str] | None = None,
    ) -> LLMResponse:
        gen_cfg: dict[str, Any] = {}
        if self.max_output_tokens is not None:
            gen_cfg["maxOutputTokens"] = self.max_output_tokens
        if self.temperature is not None:
            gen_cfg["temperature"] = float(self.temperature)
        if self.reasoning_effort is not None:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.reasoning_effort}

        body: dict[str, Any] = {
            "contents": self._build_contents(messages),
            "generationConfig": gen_cfg,
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [_openai_tool_to_gemini_decl(t) for t in tools]}]
            if allowed_tools is not None:
                body["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "VALIDATED",
                        "allowedFunctionNames": list(allowed_tools),
                    }
                }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")

        t0 = time.monotonic()
        last_err = ""
        overflow = False
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                url,
                data=raw_bytes,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._api_key,
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed = round(time.monotonic() - t0, 3)
                um = data.get("usageMetadata") or {}
                usage = LLMUsage(
                    input_tokens=int(um.get("promptTokenCount") or 0),
                    cached_tokens=int(um.get("cachedContentTokenCount") or 0),
                    output_tokens=int(um.get("candidatesTokenCount") or 0),
                    thinking_tokens=int(um.get("thoughtsTokenCount") or 0),
                    wall_clock_sec=elapsed,
                )
                cands = data.get("candidates") or []
                text_parts: list[str] = []
                thought_parts: list[str] = []
                raw_parts: list[dict[str, Any]] = []
                parsed_calls: list[ToolCall] = []
                finish_reason = ""
                if cands:
                    finish_reason = str(cands[0].get("finishReason") or "")
                    for idx, part in enumerate((cands[0].get("content") or {}).get("parts") or []):
                        if not isinstance(part, dict):
                            continue
                        raw_parts.append(part)
                        if "functionCall" in part:
                            fc = part["functionCall"] or {}
                            args_dict, raw_args = _safe_parse_json_args(fc.get("args") or {})
                            parsed_calls.append(
                                ToolCall(
                                    id=f"call_{int(time.time() * 1000)}_{idx}",
                                    name=str(fc.get("name") or ""),
                                    arguments=args_dict,
                                    raw_arguments=raw_args,
                                )
                            )
                        elif "text" in part:
                            if part.get("thought"):
                                thought_parts.append(str(part["text"]))
                            else:
                                text_parts.append(str(part["text"]))
                return LLMResponse(
                    text="\n".join(text_parts).strip(),
                    usage=usage,
                    cost_usd=estimate_gemini_cost_usd(self.model, usage),
                    tool_calls=tuple(parsed_calls),
                    reasoning_content="\n".join(thought_parts).strip(),
                    raw_model_parts=tuple(raw_parts),
                    finish_reason=finish_reason,
                )
            except urllib.error.HTTPError as exc:
                code = exc.code
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    detail = str(exc)
                last_err = f"http_{code}:{detail}"
                if _looks_like_overflow(code, detail):
                    overflow = True
                    break
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(20.0, 2.0 * (2**attempt)))
                    continue
                break
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{str(exc)[:240]}"
                if attempt < self.max_retries:
                    time.sleep(min(10.0, 1.5 * (2**attempt)))
                    continue
                break

        return LLMResponse(
            text="",
            usage=LLMUsage(wall_clock_sec=round(time.monotonic() - t0, 3)),
            cost_usd=0.0,
            error=last_err or "unknown_llm_error",
            is_context_overflow=overflow,
        )
