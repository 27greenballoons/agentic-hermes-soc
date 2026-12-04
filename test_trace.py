"""Offline tests for tools/trace_hook.py, common.apply_trace and trace_stats (no Hermes, no model calls)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from common import HERE, HERMES_PROFILES, TRACE_EVENTS, apply_trace
import trace_stats as ts

sys.path.insert(0, str(HERE / "tools"))
import trace_hook  # noqa: E402

SECRET = "TOP-SECRET-PROMPT-TEXT"


class Hook(unittest.TestCase):
    def payload(self, ev, **extra):
        return {"hook_event_name": ev, "session_id": "s1", "profile": "lead", "tool_name": extra.pop("tool_name", None),
                "tool_input": {"command": SECRET}, "extra": extra}

    def test_post_api_request_fields_and_no_content(self):
        p = self.payload("post_api_request", model="m/a", response_model="a-2026", api_call_count=3,
                         usage={"input_tokens": 10, "cache_read_tokens": 90, "output_tokens": 5, "prompt_tokens": 100,
                                "raw_usage": {"x": SECRET}},
                         context_length=1000, message_count=7, api_duration=2.0, started_at=10.0, first_chunk_at=10.5,
                         finish_reason="length", assistant_tool_call_count=2, assistant_content_chars=40,
                         response={"text": SECRET}, assistant_message=SECRET, conversation_history=[SECRET])
        r = trace_hook.record(p)
        self.assertEqual(r["usage"]["prompt_tokens"], 100)
        self.assertEqual(r["context_length"], 1000)
        self.assertEqual(r["ttft_s"], 0.5)
        self.assertEqual(r["finish"], "length")
        self.assertNotIn(SECRET, json.dumps(r))

    def test_tool_call_records_size_not_text(self):
        r = trace_hook.record(self.payload("post_tool_call", tool_name="terminal", result=SECRET, duration_ms=5,
                                           status="ok", args={"command": SECRET}))
        self.assertEqual(r["result_chars"], len(SECRET))
        self.assertNotIn(SECRET, json.dumps(r))

    def test_other_events_ignored(self):
        self.assertIsNone(trace_hook.record(self.payload("pre_llm_call", user_message=SECRET)))

    def test_script_writes_jsonl_and_never_fails(self):
        with tempfile.TemporaryDirectory() as t:
            script = HERE / "tools" / "trace_hook.py"
            for stdin in (json.dumps(self.payload("post_api_request", usage={"prompt_tokens": 5})), "not json", ""):
                r = subprocess.run(["/usr/bin/python3", "-I", str(script)], input=stdin, text=True,
                                   capture_output=True, env={"HERMES_HOME": t})
                self.assertEqual(r.returncode, 0)
                self.assertEqual(r.stdout, "")  # nothing for Hermes to parse: pure observer
            lines = (Path(t) / "trace" / "calls.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1)


class Install(unittest.TestCase):
    def test_apply_trace_idempotent_and_keeps_other_hooks(self):
        with tempfile.TemporaryDirectory() as t:
            home = Path(t)
            for p in HERMES_PROFILES:
                (home / "profiles" / p).mkdir(parents=True)
                (home / "profiles" / p / "config.yaml").write_text(yaml.safe_dump(
                    {"model": {"default": "x"}, "hooks": {"post_tool_call": [{"command": "other.sh"}]}}))
            apply_trace(home)
            apply_trace(home)
            cfg = yaml.safe_load((home / "profiles" / "lead" / "config.yaml").read_text())
            self.assertTrue(cfg["hooks_auto_accept"])
            self.assertEqual(cfg["model"]["default"], "x")
            for ev in TRACE_EVENTS:
                mine = [e for e in cfg["hooks"][ev] if "trace_hook.py" in e["command"]]
                self.assertEqual(len(mine), 1, ev)
            self.assertIn("other.sh", [e["command"] for e in cfg["hooks"]["post_tool_call"]])


class Stats(unittest.TestCase):
    def sess(self, n, hist, B, r):
        p = sum(B + r * h for h in hist)
        return {"api_call_count": n, "hist_before_calls": hist, "input_tokens": p, "cache_read_tokens": 0,
                "cache_write_tokens": 0}

    def test_fit_recovers_known_prompt_model(self):
        B, r = 12000, 0.3
        sessions = [self.sess(n, [k * 3000 + n * 100 for k in range(n)], B, r) for n in (3, 5, 8, 11, 6)]
        b, rr, how = ts.fit_prompt_model(sessions)
        self.assertAlmostEqual(b, B, delta=1)
        self.assertAlmostEqual(rr, r, places=4)
        self.assertIn("fitted", how)

    def test_trace_beats_estimate(self):
        s = {**self.sess(2, [0, 1000], 100, 0.3), "tool_call_count": 1, "output_tokens": 1, "reasoning_tokens": 0,
             "estimated_cost_usd": 0.0}
        trace = [{"ev": "post_api_request", "usage": {"prompt_tokens": 900}, "context_length": 10000,
                  "finish": "stop", "duration_s": 1.0},
                 {"ev": "post_api_request", "usage": {"prompt_tokens": 4000}, "context_length": 10000,
                  "finish": "length", "duration_s": 3.0},
                 {"ev": "api_request_error", "status": 429}]
        out = ts.session_stats(s, trace, None, (100, 0.3, "x"))
        self.assertEqual(out["peak_prompt"], 4000)
        self.assertEqual(out["peak_src"], "trace")
        self.assertAlmostEqual(out["peak_pct"], 0.4)
        self.assertEqual(out["truncated"], 1)
        self.assertEqual(out["errors"]["429"], 1)
        est = ts.session_stats(s, [], 10000, (100, 0.3, "x"))
        self.assertEqual(est["peak_src"], "est")
        self.assertAlmostEqual(est["peak_prompt"], 100 + 0.3 * 1000)


if __name__ == "__main__":
    unittest.main()
