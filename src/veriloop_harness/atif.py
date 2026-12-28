"""Harbor ATIF-v1.7 trajectory serializer for `harness-hub/harness-leaderboard` compliance."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def build_atif_report(
    *,
    session_id: str | None = None,
    agent_name: str = "veriloop-harness",
    agent_version: str = "0.2.0",
    model_name: str,
    task_prompt: str,
    agent_steps: Sequence[Mapping[str, Any]],
    total_prompt_tokens: int = 0,
    total_completion_tokens: int = 0,
    total_cached_tokens: int = 0,
    cost_usd: float = 0.0,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Harbor ATIF-v1.7 JSON document with monotonic `step_id` starting at 1."""
    steps: list[dict[str, Any]] = [
        {
            "step_id": 1,
            "timestamp": utc_now_iso(),
            "source": "user",
            "message": str(task_prompt),
        }
    ]
    for raw in agent_steps:
        step: dict[str, Any] = {
            "step_id": len(steps) + 1,
            "timestamp": str(raw.get("timestamp") or utc_now_iso()),
            "source": str(raw.get("source") or "agent"),
            "message": str(raw.get("message") or ""),
        }
        if raw.get("reasoning_content"):
            step["reasoning_content"] = str(raw["reasoning_content"])
        if raw.get("reasoning_effort"):
            step["reasoning_effort"] = str(raw["reasoning_effort"])
        if raw.get("tool_calls"):
            step["tool_calls"] = list(raw["tool_calls"])
        if raw.get("observation"):
            step["observation"] = dict(raw["observation"])
        if raw.get("metrics"):
            step["metrics"] = dict(raw["metrics"])
        steps.append(step)

    return {
        "schema_version": "ATIF-v1.7",
        "session_id": session_id or f"vlh-{uuid.uuid4().hex[:12]}",
        "agent": {
            "name": agent_name,
            "version": agent_version,
            "model_name": model_name,
        },
        "steps": steps,
        "final_metrics": {
            "total_prompt_tokens": int(total_prompt_tokens),
            "total_completion_tokens": int(total_completion_tokens),
            "total_cached_tokens": int(total_cached_tokens),
            "total_cost_usd": round(float(cost_usd), 6),
        },
        "extra": dict(extra or {}),
    }


def write_atif_report(path: Path | str, report: Mapping[str, Any]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dst
