"""A Hermes API-server gateway for the learning arm's feedback turns (H5).

Kanban workers run as `hermes chat -q`, a single-query session, and Hermes hides `skill_manage` there
(agent/oneshot_footprint.py: ONESHOT_HIDDEN_TOOLS, plus a skills prompt that says "do not create or edit skills").
A feedback card could save memory but never a skill, so H5 would measure memory only. Gateway (API-server)
sessions never carry the single-query marker, so the feedback turns go through one instead:

- one gateway for the training home only, bound to 127.0.0.1 on a free port, with a fresh random key per profile
  (served at /p/<profile>/v1 by the multiplexed default listener); keys are removed from the home when it stops;
- started for one window's feedback turns and stopped right after, so the window's own work runs exactly as in
  every other condition (kanban, no gateway); its embedded kanban dispatcher is off in any case;
- the feedback session gets the same tools a feedback card had, minus kanban and delegation: files, memory,
  skills (the toolset that carries skill_manage). No terminal, so no command can wait on an approval prompt.

No model is called by anything here except `Gateway.turn`.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import signal
import socket
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from common import HERMES_PROFILES, link_auth

TOOLSETS = ["file", "memory", "skills"]
ENV_KEYS = ("API_SERVER_ENABLED", "API_SERVER_HOST", "API_SERVER_PORT", "API_SERVER_KEY")
ONESHOT_SKILLS_LINE = "do not create or edit skills"  # agent/oneshot_footprint.py ONESHOT_SKILLS_LOAD_GUIDANCE
QUOTA_TEXT = re.compile(r"rate-limited|usage_window|credits_exhausted|\b402\b|quota", re.I)


def configure(home: Path, extra: tuple[str, ...] = ()) -> None:
    """Gateway settings that live in config: no embedded kanban dispatcher (the runner dispatches), and the
    API-server toolsets of every profile (`extra` adds to them, e.g. session_search in the native arms; once
    added, a later call without `extra` keeps them). Idempotent."""
    path = home / "config.yaml"
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = cfg or {}
    cfg.setdefault("kanban", {})["dispatch_in_gateway"] = False
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    for p in HERMES_PROFILES:
        path = home / "profiles" / p / "config.yaml"
        cfg = yaml.safe_load(path.read_text()) or {}
        have = cfg.setdefault("platform_toolsets", {}).get("api_server") or []
        cfg["platform_toolsets"]["api_server"] = list(TOOLSETS) + [t for t in [*have, *extra]
                                                                   if t not in TOOLSETS and t in ("session_search",)]
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def wait_quiet(home: Path, profiles=HERMES_PROFILES, quiet: float = 30, timeout: float = 600, poll: float = 5,
               clock=time.time, sleep=time.sleep) -> float:
    """Wait until no profile's session database has been written for `quiet` seconds (or `timeout`). Hermes runs
    its memory / skill review in the background after a turn is delivered; stopping the gateway right after the
    reply would kill that review. Returns the seconds waited."""
    def newest() -> float:
        ts = [f.stat().st_mtime for p in profiles for f in (Path(home) / "profiles" / p).glob("state.db*")]
        return max(ts, default=0.0)
    t0 = clock()
    while clock() - t0 < timeout:
        if clock() - newest() >= quiet:
            break
        sleep(poll)
    return clock() - t0


def unconfigure(home: Path) -> None:
    """Drop the API-server toolsets again (the frozen test home has no use for them)."""
    for p in HERMES_PROFILES:
        path = home / "profiles" / p / "config.yaml"
        cfg = yaml.safe_load(path.read_text()) or {}
        (cfg.get("platform_toolsets") or {}).pop("api_server", None)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def _set_env(path: Path, values: dict) -> None:
    """Replace our keys in a .env, keep any other line; an empty file is removed."""
    keep = [ln for ln in (path.read_text().splitlines() if path.exists() else [])
            if ln.split("=", 1)[0].strip() not in ENV_KEYS]
    lines = keep + [f"{k}={v}" for k, v in values.items()]
    if not lines:
        path.unlink(missing_ok=True)
        return
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o600)


def write_keys(home: Path, port: int) -> dict:
    """Fresh keys for one gateway start: the listener's own, and one per profile for its /p/<profile> mirror."""
    _set_env(home / ".env", {"API_SERVER_ENABLED": "true", "API_SERVER_HOST": "127.0.0.1",
                             "API_SERVER_PORT": str(port), "API_SERVER_KEY": secrets.token_hex(24)})
    keys = {}
    for p in HERMES_PROFILES:
        keys[p] = secrets.token_hex(24)
        _set_env(home / "profiles" / p / ".env", {"API_SERVER_KEY": keys[p]})
    return keys


def remove_keys(home: Path) -> None:
    _set_env(home / ".env", {})
    for p in HERMES_PROFILES:
        _set_env(home / "profiles" / p / ".env", {})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def parse_response(data: dict) -> tuple[str, list[str]]:
    """The reply text and the names of the tools called, from a /v1/responses body."""
    text, tools = [], []
    for item in data.get("output") or []:
        if item.get("type") == "function_call":
            tools.append(item.get("name", ""))
        elif item.get("type") == "message":
            for c in item.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    text.append(c["text"])
    return "\n".join(text), tools


def session_info(home: Path, profile: str, session_id: str) -> dict:
    """From the profile's state.db: was skill_manage offered (the one-shot skills line is absent from the system
    prompt), and which tools the session called. Empty when the session is not there."""
    db = home / "profiles" / profile / "state.db"
    if not db.exists() or not session_id:
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute("select system_prompt, source from sessions where id = ?", (session_id,)).fetchone()
        calls = [tc for (tc,) in con.execute("select tool_calls from messages where session_id = ? and "
                                             "tool_calls is not null", (session_id,))]
    finally:
        con.close()
    if row is None:
        return {}
    names = []
    for tc in calls:
        try:
            for c in json.loads(tc):
                names.append(((c or {}).get("function") or {}).get("name") or (c or {}).get("name") or "")
        except (ValueError, TypeError, AttributeError):
            pass
    prompt = row[0] or ""
    return {"source": row[1], "skill_manage_offered": ONESHOT_SKILLS_LINE not in prompt.lower(),
            "tools_called": names}


class Gateway:
    """`with Gateway(home, log, cwd) as gw: gw.turn(profile, text, conversation)`."""

    def __init__(self, home: Path, log: Path, cwd: Path | None = None, start_timeout: float = 120):
        self.home, self.log, self.cwd, self.start_timeout = Path(home), Path(log), cwd, start_timeout
        self.proc, self.port, self.keys = None, None, {}

    def url(self, profile: str, path: str) -> str:
        return f"http://127.0.0.1:{self.port}/p/{profile}/v1/{path}"

    def _request(self, profile: str, path: str, body: dict | None = None, timeout: float = 10):
        req = urllib.request.Request(self.url(profile, path), method="POST" if body is not None else "GET",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.keys[profile]}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}"), dict(r.headers)

    def __enter__(self) -> "Gateway":
        configure(self.home)
        self.port = free_port()
        self.keys = write_keys(self.home, self.port)
        env = dict(os.environ, HERMES_HOME=str(link_auth(Path(self.home))), GATEWAY_MULTIPLEX_PROFILES="true")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as f:
            f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} gateway on 127.0.0.1:{self.port}\n")
        self._logf = self.log.open("a")
        self.proc = subprocess.Popen(["hermes", "gateway", "run"], env=env, cwd=self.cwd,
                                     stdout=self._logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < self.start_timeout:
            if self.proc.poll() is not None:
                self._close()
                raise RuntimeError(f"gateway exited ({self.proc.returncode}); see {self.log}")
            try:
                if all(self._request(p, "models")[0] is not None for p in self.keys):
                    return self
            except (urllib.error.URLError, ConnectionError, OSError, ValueError):
                pass
            time.sleep(1)
        self._close()
        raise RuntimeError(f"gateway not ready after {self.start_timeout:.0f}s; see {self.log}")

    def _close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=10)
            except ProcessLookupError:
                pass
        if getattr(self, "_logf", None):
            self._logf.close()
        remove_keys(self.home)

    def __exit__(self, *exc) -> None:
        self._close()

    def turn(self, profile: str, text: str, conversation: str, timeout: float = 1200) -> dict:
        """One agent turn in a gateway session of `profile`. Returns the reply, the session id (for cost) and the
        tools the reply reports calling. Raises on HTTP errors; a provider refusal comes back as reply text."""
        data, headers = self._request(profile, "responses",
                                      {"input": text, "conversation": conversation, "store": True}, timeout)
        reply, tools = parse_response(data)
        sid = next((v for k, v in headers.items() if k.lower() == "x-hermes-session-id"), None)
        return {"profile": profile, "reply": reply, "session_id": sid, "tools": tools,
                "usage": data.get("usage"), "status": data.get("status")}
