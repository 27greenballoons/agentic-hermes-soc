"""Shared helpers for the Hermes SOC exercise. Standalone: no imports from /data/asoc."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

HERE = Path(__file__).parent
# ACE's data root, or an external-dataset root (/data/ext_datasets/<name>) via HERMES_DATA_DIR.
DATA_DIR = Path(os.environ.get("HERMES_DATA_DIR", "/data/asoc/data"))
HERMES_PROFILES = ("lead", "analyst", "correlator")
ALERT_FIELDS = ("event_id", "ts", "detector", "rule_id", "rule_desc", "level", "host", "src_ip",
                "dst_ip", "user", "process", "message", "count")

# A caller runs one Hermes profile on a prompt and returns its stdout.
# (profile, prompt, usage_file or None) -> text. Tests pass a fake one.
Caller = Callable[[str, str, "Path | None"], str]


def dataset_of(window_id: str, data_dir: Path = DATA_DIR) -> str:
    """The manifest's `dataset` field when present (external datasets). Otherwise derived from the
    window files, not the ground truth: AIT-ADS windows are wazuh+aminer only; StealthCup windows
    carry suricata/ot-nids/etc."""
    man = data_dir / "windows" / "manifest.json"
    if man.exists():
        ds = json.loads(man.read_text()).get("dataset")
        if ds:
            return ds
    split = window_id.split("-")[0]
    detectors = {a["detector"] for a in read_window(window_id, split, data_dir)}
    return "ait-ads" if detectors <= {"wazuh", "aminer"} else "stealthcup"


def window_path(window_id: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "windows" / window_id.split("-")[0] / f"{window_id}.jsonl"


def read_window(window_id: str, split: str | None = None, data_dir: Path = DATA_DIR) -> list[dict]:
    path = window_path(window_id, data_dir)
    alerts = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    ids = [a["event_id"] for a in alerts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: repeated event_id")
    extra = {k for a in alerts for k in a} - set(ALERT_FIELDS)
    if extra:  # a label or scenario name would leak ground truth to the agents
        raise ValueError(f"{path}: unexpected fields {sorted(extra)}")
    return alerts


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def write_prediction(path: Path, window_id: str, condition: str, groups: list[dict],
                     window_ids: set[str]) -> dict:
    """Validate and write a prediction: unique group ids, disjoint groups, known ids, confidence in [0,1]."""
    seen_g, seen_e = set(), set()
    for g in groups:
        if not g["event_ids"]:
            raise ValueError(f"{window_id}: group {g['group_id']} is empty")
        if g["group_id"] in seen_g:
            raise ValueError(f"{window_id}: group_id {g['group_id']} repeats")
        seen_g.add(g["group_id"])
        if not 0 <= g["confidence"] <= 1:
            raise ValueError(f"{window_id}: confidence {g['confidence']} outside [0,1]")
        for e in g["event_ids"]:
            if e not in window_ids:
                raise ValueError(f"{window_id}: event_id {e} not in the window")
            if e in seen_e:
                raise ValueError(f"{window_id}: event_id {e} in two groups")
            seen_e.add(e)
    pred = {"window_id": window_id, "condition": condition,
            "groups": [{k: g[k] for k in ("group_id", "event_ids", "confidence")} for g in groups]}
    write_json(path, pred)
    return pred


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of model output that may carry prose or code fences."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\" and not esc)
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in model output")


def hermes_version() -> str:
    r = subprocess.run(["hermes", "--version"], capture_output=True, text=True)
    return r.stdout.splitlines()[0] if r.stdout else "unknown"


class HermesCaller:
    """Run `hermes -p <profile> -z <prompt>` under an optional isolated HERMES_HOME."""

    def __init__(self, home: Path | None = None, timeout: int = 900):
        self.env = dict(os.environ)
        if home:
            self.env["HERMES_HOME"] = str(link_auth(Path(home)))
        self.timeout = timeout

    def __call__(self, profile: str, prompt: str, usage_file: Path | None = None) -> str:
        cmd = ["hermes", "-p", profile, "-z", prompt]
        if usage_file:
            usage_file.parent.mkdir(parents=True, exist_ok=True)
            cmd += ["--usage-file", str(usage_file)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, env=self.env)
        if r.returncode != 0:
            raise RuntimeError(f"hermes -p {profile} exited {r.returncode}: {r.stderr[-400:]}")
        return r.stdout


def make_fresh_home(home: Path, source: Path = Path.home() / ".hermes") -> Path:
    """A clean Hermes home for one run: profile config and SOUL.md copied, no memory/sessions/skills.
    auth.json is symlinked, never copied, so the login token is not duplicated into run folders."""
    if home.exists():
        shutil.rmtree(home)
    for p in HERMES_PROFILES:
        (home / "profiles" / p).mkdir(parents=True)
        for f in ("config.yaml", "SOUL.md", "profile.yaml"):
            shutil.copy(source / "profiles" / p / f, home / "profiles" / p / f)
    shutil.copy(source / "config.yaml", home / "config.yaml")
    link_auth(home, source)
    apply_trace(home)
    return home


TRACE_EVENTS = ("post_api_request", "api_request_error", "post_auxiliary_call", "post_tool_call", "on_skill_lifecycle")


def apply_trace(home: Path) -> None:
    """Install tools/trace_hook.py as a shell hook in every profile of a run home, so each model call, failed
    attempt, side call (e.g. context compression), tool call and skill event leaves one accounting line in
    <home>/profiles/<role>/trace/calls.jsonl (read by trace_stats.py). Observer events only: Hermes ignores their
    output, so tracing cannot change agent behaviour. hooks_auto_accept is set in the run home's profile config
    only (the consent allowlist is written inside the run home, never ~/.hermes). Idempotent."""
    import yaml
    cmd = f"/usr/bin/python3 -I {(HERE / 'tools' / 'trace_hook.py').resolve()}"
    for profile in HERMES_PROFILES:
        path = home / "profiles" / profile / "config.yaml"
        if not path.exists():
            continue
        cfg = yaml.safe_load(path.read_text()) or {}
        hooks = cfg.get("hooks") or {}
        for ev in TRACE_EVENTS:
            entries = [e for e in (hooks.get(ev) or []) if "trace_hook.py" not in str(e.get("command", ""))]
            hooks[ev] = entries + [{"command": cmd, "timeout": 10}]
        cfg["hooks"] = hooks
        cfg["hooks_auto_accept"] = True
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def link_auth(home: Path, source: Path = Path.home() / ".hermes") -> Path:
    """Point a run home's auth.json AND auth.lock at the real ones. Nous refresh tokens are single-use, and Hermes
    takes its cross-process lock at <home>/auth.lock without following the auth.json symlink, so a run home with its
    own auth.lock lets a run's workers and another process (the autopilot's balance check) refresh the same token at
    once; the portal then revokes the whole login as token reuse (2026-11-12). Idempotent; safe on resumed homes."""
    if Path(home).resolve() == Path(source).resolve():
        return home
    (source / "auth.lock").touch(exist_ok=True)
    for name in ("auth.json", "auth.lock"):
        link, target = home / name, source / name
        if link.is_symlink() and Path(os.readlink(link)) == target:
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    return home


def apply_models(home: Path, models: dict) -> None:
    """Set each profile's default model inside an isolated home, so cards a Lead creates later (which carry no
    per-card override) still run on the model the condition specifies."""
    env = dict(os.environ, HERMES_HOME=str(link_auth(Path(home))))
    for profile, model in models.items():
        r = subprocess.run(["hermes", "-p", profile, "config", "set", "model.default", model],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"could not set {profile} model: {r.stderr[-200:]}")


def apply_toolsets(home: Path, toolsets: dict | None) -> None:
    """Replace the CLI toolsets of the named profiles inside an isolated home (kanban workers get exactly their
    profile's CLI toolsets). Used by conditions that give a role more tools than the reference team has."""
    import yaml
    for profile, tools in (toolsets or {}).items():
        path = home / "profiles" / profile / "config.yaml"
        cfg = yaml.safe_load(path.read_text()) or {}
        cfg.setdefault("platform_toolsets", {})["cli"] = list(tools)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
