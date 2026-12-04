"""trace_stats: how each agent used its context window and the API, per role and per window. Free (reads files).

    python trace_stats.py runs/<run_id> [--md out.md] [--json out.json]

Sources, joined through the board snapshot (card attempt -> worker_session_id -> role's state.db):
  * runs/<id>/board/<window>/t_*.json     card attempts: role, outcome (completed / rate_limited / ...), times
  * home/profiles/<role>/state.db         per session: API calls, tool calls, tokens (input, cache read/write,
                                          output, reasoning), estimated cost, compression counters (read-only)
  * home/profiles/<role>/trace/calls.jsonl per call, from tools/trace_hook.py (runs made after 2026-12-03):
                                          exact prompt size per call, context length, latency, errors, retries,
                                          compression side calls, tool output sizes, the model that answered
  * home/profiles/<role>/context_length_cache.yaml   the model's context window when the trace has none

Context window: "peak prompt" is the largest prompt one call sent (system + tools + history), and "peak %" is
that over the model's context window. With a trace it is exact. Without one (older runs) it is ESTIMATED: the
session's total prompt tokens are fitted as calls x B + r x (history characters before each call), per role over
all its sessions (B = fixed part: system prompt and tool schemas; r = tokens per character), and the last call's
prompt is B + r x its history. Marked "est" wherever used.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import hscore
from common import HERMES_PROFILES

R_FALLBACK = 0.27  # tokens per character when a role has too few sessions to fit


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def load_attempts(run_dir: Path) -> list[dict]:
    out = []
    for wdir in sorted((run_dir / "board").glob("*")):
        if not wdir.is_dir():
            continue
        for f in sorted(wdir.glob("t_*.json")):
            d = json.loads(f.read_text())
            task = d.get("task") or {}
            title = (task.get("task") or {}).get("title") if isinstance(task.get("task"), dict) else None
            for r in d.get("runs") or []:
                out.append({"window": wdir.name, "card": f.stem, "title": title, "role": r.get("profile"),
                            "outcome": r.get("outcome"), "started": r.get("started_at"), "ended": r.get("ended_at"),
                            "session": ((r.get("metadata") or {}).get("worker_session_id"))})
    return out


def context_length(profile_dir: Path) -> int | None:
    f = profile_dir / "context_length_cache.yaml"
    if not f.exists():
        return None
    import yaml
    vals = list(((yaml.safe_load(f.read_text()) or {}).get("context_lengths") or {}).values())
    return int(vals[0]) if vals else None


def load_sessions(profile_dir: Path, ids: set[str]) -> dict[str, dict]:
    db = profile_dir / "state.db"
    if not db.exists() or not ids:
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("pragma table_info(sessions)")}
    want = [c for c in ("id", "model", "api_call_count", "tool_call_count", "message_count", "input_tokens",
                        "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens",
                        "estimated_cost_usd", "end_reason", "started_at", "ended_at", "system_prompt",
                        "compression_ineffective_count", "compression_fallback_streak",
                        "compression_overload_streak", "compression_failure_error") if c in cols]
    if "system_prompt_hash" in cols:
        want.append("system_prompt_hash")
    sp_len = {}
    if con.execute("select 1 from sqlite_master where name='system_prompts'").fetchone():
        sp_len = {h: n for h, n in con.execute("select hash, length(prompt) from system_prompts")}
    out = {}
    q = ",".join("?" * len(ids))
    for row in con.execute(f"select {','.join(want)} from sessions where id in ({q})", list(ids)):
        s = dict(row)
        s["system_prompt_chars"] = len(s.pop("system_prompt", None) or "") or sp_len.get(s.pop("system_prompt_hash", None)) or 0
        # history characters before each model call, for the peak estimate
        hist, acc = [], 0
        compressed = 0
        for m in con.execute("select role, content, tool_calls, compacted, _compressed_summary from messages "
                             "where session_id=? order by id", (s["id"],)):
            if m["role"] == "assistant":
                hist.append(acc)
            acc += len(m["content"] or "") + len(m["tool_calls"] or "")
            compressed += bool(m["compacted"] or m["_compressed_summary"])
        s["hist_before_calls"] = hist
        s["compressed_messages"] = compressed
        out[s["id"]] = s
    con.close()
    return out


def load_trace(profile_dir: Path) -> dict[str, list[dict]]:
    f = profile_dir / "trace" / "calls.jsonl"
    by = defaultdict(list)
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            by[r.get("session_id") or ""].append(r)
    return by


def fit_prompt_model(sessions: list[dict]) -> tuple[float, float, str]:
    """Least squares P = B*N + r*S (no intercept) over a role's sessions; returns B, r, how it was obtained."""
    rows = []
    for s in sessions:
        n = s.get("api_call_count") or 0
        h = s["hist_before_calls"][:n] if n else []
        p = (s.get("input_tokens") or 0) + (s.get("cache_read_tokens") or 0) + (s.get("cache_write_tokens") or 0)
        if n and len(h) == n and p:
            rows.append((n, sum(h), p))
    if len(rows) >= 3:
        a11 = sum(n * n for n, _, _ in rows); a12 = sum(n * S for n, S, _ in rows); a22 = sum(S * S for _, S, _ in rows)
        b1 = sum(n * p for n, _, p in rows); b2 = sum(S * p for _, S, p in rows)
        det = a11 * a22 - a12 * a12
        if det:
            B, r = (b1 * a22 - b2 * a12) / det, (a11 * b2 - a12 * b1) / det
            if B > 0 and 0.1 <= r <= 0.6:
                return B, r, f"fitted on {len(rows)} sessions"
    if rows:
        r = R_FALLBACK
        B = st.median((p - r * S) / n for n, S, p in rows)
        if B > 0:
            return B, r, f"r fixed at {R_FALLBACK}, B from {len(rows)} sessions"
    return 0.0, R_FALLBACK, "no usable sessions"


def session_stats(s: dict, trace: list[dict], ctx: int | None, model: tuple[float, float, str]) -> dict:
    prompt_total = sum(s.get(k) or 0 for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens"))
    calls = [t for t in trace if t.get("ev") == "post_api_request"]
    errs = [t for t in trace if t.get("ev") == "api_request_error"]
    aux = [t for t in trace if t.get("ev") == "post_auxiliary_call"]
    tools = [t for t in trace if t.get("ev") == "post_tool_call"]
    if calls:
        prompts = [(t.get("usage") or {}).get("prompt_tokens") for t in calls]
        peak, src = max((p for p in prompts if p is not None), default=None), "trace"
        ctx = next((t["context_length"] for t in calls if t.get("context_length")), ctx)
    else:
        B, r, _ = model
        h = s["hist_before_calls"]
        n = s.get("api_call_count") or len(h)
        peak = B + r * h[min(len(h), n) - 1] if h and B > 0 else (prompt_total / n if n else None)
        src = "est"
    return {
        "calls": s.get("api_call_count"), "tool_calls": s.get("tool_call_count"), "prompt_total": prompt_total,
        "output": s.get("output_tokens") or 0, "reasoning": s.get("reasoning_tokens") or 0,
        "cache_read": s.get("cache_read_tokens") or 0, "cost": s.get("estimated_cost_usd"),
        "peak_prompt": peak, "peak_src": src, "context_length": ctx,
        "mean_prompt": prompt_total / s["api_call_count"] if s.get("api_call_count") else None,
        "system_prompt_chars": s.get("system_prompt_chars"),
        "peak_pct": peak / ctx if peak and ctx else None,
        "compression": (s.get("compressed_messages") or 0) + sum("compress" in str(a.get("aux_task")) for a in aux),
        "compression_failures": bool(s.get("compression_failure_error")),
        "truncated": sum(t.get("finish") == "length" for t in calls),
        "errors": Counter(str(e.get("status")) for e in errs),
        "latency": [t.get("duration_s") for t in calls], "ttft": [t.get("ttft_s") for t in calls],
        "max_tool_output_chars": max((t.get("result_chars") or 0 for t in tools), default=None) if tools else None,
        "tools_used": Counter(t.get("tool") for t in tools),
        "model_mismatch": sum(1 for t in calls if t.get("response_model") and t.get("model")
                              and t["model"].split("/")[-1] not in t["response_model"]),
        "skill_events": Counter(t.get("action") for t in trace if t.get("ev") == "on_skill_lifecycle"),
        "end_reason": s.get("end_reason"),
    }


def window_sizes(run_dir: Path) -> dict[str, int]:
    out = {}
    for w in (run_dir / "work").glob("*/window.jsonl"):
        out[w.parent.name] = sum(1 for line in w.read_text().splitlines() if line.strip())
    return out


def stats(run_dir: Path) -> dict:
    info = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    home = run_dir / "home"
    attempts = load_attempts(run_dir)
    per_role_sessions, models, ctxs, traces = {}, {}, {}, {}
    for role in HERMES_PROFILES:
        pd = home / "profiles" / role
        ids = {a["session"] for a in attempts if a["role"] == role and a["session"]}
        per_role_sessions[role] = load_sessions(pd, ids)
        models[role] = fit_prompt_model(list(per_role_sessions[role].values()))
        ctxs[role] = context_length(pd)
        traces[role] = load_trace(pd)
    rows = []
    for a in attempts:
        s = per_role_sessions.get(a["role"], {}).get(a["session"])
        row = {**a, "has_session": s is not None}
        if s:
            row.update(session_stats(s, traces[a["role"]].get(a["session"], []), ctxs[a["role"]], models[a["role"]]))
        rows.append(row)
    # per window
    sizes = window_sizes(run_dir)
    try:
        f1 = {w: r["f1"] for w, r in hscore.score_run(run_dir, info.get("split") or "dev",
                                                      Path(info["data_root"]) if info.get("data_root") else hscore.DATA_DIR)["per_window"].items()}
    except (SystemExit, OSError, ValueError, KeyError):
        f1 = {}
    windows = []
    for w in sorted({r["window"] for r in rows}):
        rs = [r for r in rows if r["window"] == w]
        t0 = min((r["started"] for r in rs if r["started"]), default=None)
        t1 = max((r["ended"] for r in rs if r["ended"]), default=None)
        win = {"window": w, "alerts": sizes.get(w), "f1": f1.get(w), "attempts": len(rs),
               "rate_limited": sum(r["outcome"] == "rate_limited" for r in rs),
               "failed": sum(r["outcome"] not in ("completed", "rate_limited") for r in rs),
               "wall_min": (t1 - t0) / 60 if t0 and t1 else None,
               "active_min": sum((r["ended"] - r["started"]) for r in rs
                                 if r["outcome"] == "completed" and r["started"] and r["ended"]) / 60,
               "cost": sum(r.get("cost") or 0 for r in rs if r.get("has_session"))}
        for role in HERMES_PROFILES:
            rr = [r for r in rs if r["role"] == role and r.get("has_session")]
            win[f"{role}_peak"] = max((r["peak_prompt"] for r in rr if r.get("peak_prompt")), default=None)
            win[f"{role}_calls"] = sum(r["calls"] or 0 for r in rr)
        windows.append(win)
    roles = {}
    for role in HERMES_PROFILES:
        rr = [r for r in rows if r["role"] == role and r.get("has_session")]
        if not rr:
            continue
        lat = [x for r in rr for x in r["latency"] if x is not None]
        out_tok = sum(r["output"] for r in rr)
        roles[role] = {
            "sessions": len(rr), "context_length": ctxs[role],
            "calls_median": st.median(r["calls"] or 0 for r in rr), "calls_max": max(r["calls"] or 0 for r in rr),
            "tool_calls_median": st.median(r["tool_calls"] or 0 for r in rr),
            "peak_median": pct([r["peak_prompt"] for r in rr], 0.5), "peak_max": pct([r["peak_prompt"] for r in rr], 1.0),
            "peak_pct_max": pct([r["peak_pct"] for r in rr], 1.0),
            "mean_prompt_per_call": sum(r["prompt_total"] for r in rr) / max(1, sum(r["calls"] or 0 for r in rr)),
            "system_prompt_chars_median": pct([r["system_prompt_chars"] for r in rr], 0.5),
            "system_prompt_chars_max": pct([r["system_prompt_chars"] for r in rr], 1.0),
            "peak_src": "trace" if all(r["peak_src"] == "trace" for r in rr) else
                        "est" if all(r["peak_src"] == "est" for r in rr) else "mixed",
            "estimate": {"B_tokens": round(models[role][0]), "tokens_per_char": round(models[role][1], 3),
                         "how": models[role][2]},
            "prompt_tokens_total": sum(r["prompt_total"] for r in rr), "output_tokens_total": out_tok,
            "cache_share": sum(r["cache_read"] for r in rr) / max(1, sum(r["prompt_total"] for r in rr)),
            "reasoning_share": sum(r["reasoning"] for r in rr) / out_tok if out_tok else None,
            "compression_events": sum(r["compression"] for r in rr),
            "truncated_outputs": sum(r["truncated"] for r in rr),
            "errors": dict(sum((r["errors"] for r in rr), Counter())),
            "latency_p50_s": pct(lat, 0.5), "latency_p95_s": pct(lat, 0.95),
            "max_tool_output_chars": max((r["max_tool_output_chars"] or 0 for r in rr), default=None),
            "model_mismatch_calls": sum(r["model_mismatch"] for r in rr),
            "skill_events": dict(sum((r["skill_events"] for r in rr), Counter())),
            "cost": sum(r["cost"] or 0 for r in rr),
        }
    pairs = [(w["alerts"], w["lead_peak"], w["f1"]) for w in windows]
    corr = {
        "alerts_vs_lead_peak": spearman([a for a, p, _ in pairs if a and p], [p for a, p, _ in pairs if a and p]),
        "lead_peak_vs_f1": spearman([p for _, p, f in pairs if p and f is not None], [f for _, p, f in pairs if p and f is not None]),
        "alerts_vs_f1": spearman([a for a, _, f in pairs if a and f is not None], [f for a, _, f in pairs if a and f is not None]),
    }
    traced = any(traces[r] for r in traces)
    return {"run": run_dir.name, "traced": traced, "roles": roles, "windows": windows, "correlations": corr,
            "attempt_outcomes": dict(Counter(r["outcome"] for r in rows)),
            "attempts_without_session": sum(1 for r in rows if not r["has_session"] and r["outcome"] != "rate_limited")}


def spearman(x, y):
    from metric_audit import spearman as sp
    return sp(list(x), list(y))


def f(x, nd=0, p=False):
    if x is None:
        return "-"
    return f"{100 * x:.{max(nd, 1)}f}%" if p else f"{x:,.{nd}f}"


def to_markdown(r: dict) -> str:
    L = [f"# Trace stats: {r['run']}", "",
         f"Per-call trace: {'yes (exact)' if r['traced'] else 'no (run predates tools/trace_hook.py; peak prompt ESTIMATED)'}. "
         f"Attempt outcomes: {r['attempt_outcomes']}.", "",
         "## Per role", "",
         "| Role | Sessions | Context window | Calls/session (median, max) | Mean prompt/call (exact) | Peak prompt (median, max) | "
         "Peak % of window | System prompt chars (median, max) | Cache share | Reasoning share of output | Compressions | "
         "Truncated outputs | Errors | Latency p50/p95 s | Cost |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for role, s in r["roles"].items():
        L.append(f"| {role} | {s['sessions']} | {f(s['context_length'])} | {f(s['calls_median'], 1)}, {s['calls_max']} | "
                 f"{f(s['mean_prompt_per_call'])} | {f(s['peak_median'])}, {f(s['peak_max'])} ({s['peak_src']}) | "
                 f"{f(s['peak_pct_max'], 2, True)} | {f(s['system_prompt_chars_median'])}, {f(s['system_prompt_chars_max'])} | "
                 f"{f(s['cache_share'], 0, True)} | {f(s['reasoning_share'], 0, True)} | {s['compression_events']} | "
                 f"{s['truncated_outputs']} | {s['errors'] or '-'} | {f(s['latency_p50_s'], 1)}/{f(s['latency_p95_s'], 1)} | "
                 f"${s['cost']:.2f} |")
    if not r["traced"]:
        L += ["", "Estimate per role (prompt = B + r x history chars): " + "; ".join(
            f"{k} B={v['estimate']['B_tokens']:,} r={v['estimate']['tokens_per_char']} ({v['estimate']['how']})"
            for k, v in r["roles"].items()) + "."]
    L += ["", "## Per window", "",
          "| Window | Alerts | F1 | Wall min | Active min | Attempts | Rate-limited | Failed | Peak prompt analyst / correlator / lead | Calls a/c/l | Cost |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in r["windows"]:
        L.append(f"| {w['window']} | {w['alerts'] or '-'} | {f(w['f1'], 3)} | {f(w['wall_min'], 1)} | {f(w['active_min'], 1)} | {w['attempts']} | "
                 f"{w['rate_limited']} | {w['failed']} | {f(w['analyst_peak'])} / {f(w['correlator_peak'])} / {f(w['lead_peak'])} | "
                 f"{w['analyst_calls']}/{w['correlator_calls']}/{w['lead_calls']} | ${w['cost']:.2f} |")
    c = r["correlations"]
    L += ["", f"Spearman over windows: alerts vs Lead peak prompt {f(c['alerts_vs_lead_peak'], 2)}; "
              f"Lead peak prompt vs F1 {f(c['lead_peak_vs_f1'], 2)}; alerts vs F1 {f(c['alerts_vs_f1'], 2)}."]
    if r["attempts_without_session"]:
        L.append(f"{r['attempts_without_session']} non-rate-limited attempts had no session in state.db.")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    r = stats(a.run_dir)
    md = to_markdown(r)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1, default=str))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
