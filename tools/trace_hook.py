#!/usr/bin/env python3
"""Hermes shell hook: append one accounting line per event to <profile HERMES_HOME>/trace/calls.jsonl.

Installed into every run home's profile config by `common.apply_trace` (observer events only: Hermes ignores what
these hooks print, so tracing cannot change what an agent does). Records numbers and names only; no prompt,
response, tool argument or tool output text is written. Fails silent: a tracing error must never touch a run.

Events
    post_api_request     one per model call: prompt/output/cache/reasoning tokens, the model's context length,
                         the model that actually answered (response_model),
                         messages sent, latency, time to first token, finish reason, tool calls requested
    api_request_error    one per failed provider attempt: status code, retry count, retryable, reason (200 chars)
    post_auxiliary_call  Hermes' own side calls (context compression, titles, ...): task, model, tokens, latency
    post_tool_call       tool name, status, duration, size of the tool's output in characters (what enters context)
    on_skill_lifecycle   skill created/used/patched (learning arms)
"""
import json
import os
import sys
import time
from pathlib import Path

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
              "prompt_tokens", "total_tokens")


def usage(u):
    return {k: u.get(k) for k in USAGE_KEYS if isinstance(u, dict) and u.get(k) is not None} or None


def record(p: dict) -> dict | None:
    ev = p.get("hook_event_name")
    x = p.get("extra") or {}
    base = {"ev": ev, "t": round(time.time(), 3), "profile": p.get("profile"), "session_id": p.get("session_id"),
            "task_id": x.get("task_id"), "turn_id": x.get("turn_id")}
    if ev == "post_api_request":
        start, first = x.get("started_at"), x.get("first_chunk_at")
        return {**base, "model": x.get("model"), "response_model": x.get("response_model"),
                "call": x.get("api_call_count"), "usage": usage(x.get("usage")),
                "context_length": x.get("context_length"), "messages": x.get("message_count"),
                "duration_s": x.get("api_duration"),
                "ttft_s": round(first - start, 3) if isinstance(first, (int, float)) and isinstance(start, (int, float)) else None,
                "finish": x.get("finish_reason"), "tool_calls": x.get("assistant_tool_call_count"),
                "out_chars": x.get("assistant_content_chars")}
    if ev == "api_request_error":
        return {**base, "model": x.get("model"), "call": x.get("api_call_count"), "status": x.get("status_code"),
                "retry": x.get("retry_count"), "max_retries": x.get("max_retries"), "retryable": x.get("retryable"),
                "duration_s": x.get("api_duration"), "reason": str(x.get("reason") or "")[:200]}
    if ev == "post_auxiliary_call":
        return {**base, "aux_task": x.get("aux_task"), "model": x.get("model"), "usage": usage(x.get("usage")),
                "duration_s": x.get("api_duration"), "error_type": x.get("error_type")}
    if ev == "post_tool_call":
        res = x.get("result")
        return {**base, "tool": p.get("tool_name"), "status": x.get("status"), "duration_ms": x.get("duration_ms"),
                "result_chars": len(res) if isinstance(res, str) else len(json.dumps(res, default=str)) if res is not None else 0,
                "error_type": x.get("error_type")}
    if ev == "on_skill_lifecycle":
        return {**base, "action": x.get("action"), "skill": x.get("skill_name"), "use_count": x.get("use_count"),
                "reused": x.get("reused")}
    return None


def main() -> int:
    try:
        rec = record(json.loads(sys.stdin.read() or "{}"))
        if rec:
            out = Path(os.environ.get("HERMES_HOME", ".")) / "trace" / "calls.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
