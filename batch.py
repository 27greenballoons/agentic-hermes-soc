"""Run one experiment condition over its windows, with resume, a cost cap and a pinned Hermes version.

    python batch.py H1_main --repeat 1                 # dry run: prints the plan and what it would skip
    python batch.py H1_main --repeat 1 --execute --cap-usd 5   # actually calls models (spends credit)

Safety defaults: nothing is called unless --execute is given. The run stops when the summed cost from the
usage files reaches --cap-usd, or when a completed window reports no cost at all (cost cannot be capped
blind), or after --max-failures failed windows. Re-running the same command resumes: windows that already
have a prediction are skipped. Each run (condition + repeat) gets its own fresh Hermes home.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

from common import HERE, HermesCaller, apply_models, hermes_version, make_fresh_home, write_json
import kanban_runner
from hscore import read_usage
from team import run_team


def run_dir_for(condition: str, repeat: int) -> Path:
    return HERE / "runs" / f"{condition}-r{repeat}"


def run_cost(run_dir: Path) -> tuple[float, bool]:
    """Total cost from usage files; second value is False if any usage file lacks a cost."""
    total, complete = 0.0, True
    for p in (run_dir / "usage").glob("*.json"):
        c = read_usage(p).get("cost_usd")
        if c is None:
            complete = False
        else:
            total += c
    return total, complete


def soul_hashes(home: Path) -> dict:
    """Short hash of each role prompt as copied into this run's home, so results can be tied to a prompt version."""
    import hashlib
    return {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
            for p in sorted((home / "profiles").glob("*/SOUL.md"))}


def check_version(cfg: dict, cfg_path: Path, execute: bool) -> str:
    v = hermes_version()
    pin = cfg.get("hermes_version_pin")
    if pin is None and execute:  # first paid run pins the version
        cfg["hermes_version_pin"] = v
        cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
        print(f"pinned Hermes version: {v}")
    elif pin is not None and pin != v:
        raise SystemExit(f"Hermes is '{v}' but the experiment is pinned to '{pin}'. Reinstall that version or "
                         "clear hermes_version_pin on purpose and start new runs.")
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("condition")
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "experiments.json")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--windows", help="comma list overriding the condition's windows (e.g. a one-window trial)")
    ap.add_argument("--execute", action="store_true", help="really call models")
    ap.add_argument("--cap-usd", type=float, default=2.0)
    ap.add_argument("--max-failures", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args(argv)

    cfg = json.loads(a.config.read_text())
    if a.condition not in cfg["conditions"]:
        raise SystemExit(f"unknown condition {a.condition}; choose from {list(cfg['conditions'])}")
    cond = cfg["conditions"][a.condition]
    wins = a.windows.split(",") if a.windows else cfg[cond["windows"]]
    out = run_dir_for(a.condition, a.repeat)
    todo = [w for w in wins if not (out / "predictions" / f"{w}.json").exists()]
    print(f"{a.condition} repeat {a.repeat}: mode {cond['mode']}, {len(wins)} windows, "
          f"{len(wins) - len(todo)} done, {len(todo)} to run -> {out}")
    version = check_version(cfg, a.config, a.execute)
    if not a.execute:
        print("dry run: nothing called. Add --execute (and a --cap-usd) to spend credit.")
        return 0

    home = out / "home"
    if cond.get("learning") and not (home / "FROZEN.json").exists():
        raise SystemExit("learning runs only from a frozen home: run learning.py train, then learning.py freeze")
    if not home.exists():
        make_fresh_home(home)
        apply_models(home, {**cfg["models"], **cond.get("models_override", {})})
    caller = HermesCaller(home=home, timeout=a.timeout)
    write_json(out / "run.json", {"condition": f"hermes-{cond['mode']}", "run_id": out.name,
                                  "experiment": a.condition, "repeat": a.repeat, "hermes_version": version,
                                  "models": cfg["models"], "soul_sha256": soul_hashes(home),
                                  "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    failures, log = 0, out / "failures.log"
    for w in todo:
        spent, complete = run_cost(out)
        if spent >= a.cap_usd:
            print(f"cap reached: ${spent:.2f} >= ${a.cap_usd:.2f}; stopping. Re-run to resume.")
            return 2
        t0 = time.time()
        try:
            if cond["mode"] == "kanban":
                ans = kanban_runner.run_window(w, out, cond, cfg, home, out.name)
            else:
                ans = run_team(w, out, cond["mode"], caller, cfg["review_rounds"])
            print(f"{w}: {len(ans['groups'])} groups, rounds={ans['review_rounds']}, {time.time() - t0:.0f}s, "
                  f"repairs={sum(ans['repairs'].values())}")
        except Exception:
            failures += 1
            with log.open("a") as f:
                f.write(f"--- {w}\n{traceback.format_exc()}\n")
            print(f"{w}: FAILED (see {log.name})")
            if failures >= a.max_failures:
                print("too many failures; stopping")
                return 3
            continue
        spent, complete = run_cost(out)
        if not complete:
            print("a completed window reported no cost in its usage file, so the cap cannot be enforced; "
                  "stopping. Check the usage file format and fix read_usage in hscore.py.")
            return 4
    spent, _ = run_cost(out)
    print(f"done. spent ${spent:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
