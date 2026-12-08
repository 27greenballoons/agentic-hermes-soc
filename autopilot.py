"""Unattended runner for the one-time credit purchase (up to $500; FUNDING_PLAN.md): runs without any Claude session.
It plans from the live portal balance, so it adapts to whatever was bought (non-core stages that no longer fit are
skipped, first fit; core 1-5 waits). See the money rule in next_stage.

Cron starts it every 15 minutes under `flock -n`, so exactly one copy runs; a running copy loops until there is
nothing left to do, and a crashed or rebooted one is restarted by the next tick and resumes (every stage is
resumable: batch.py skips windows that have predictions, learning.py resumes training and freezing).

Phases (state in runs/autopilot/state.json):
  1. stage0   from 2026-11-11 17:35 UTC: `funded_queue.sh 0 --execute` (free inside the Plus allowance). A quota stop
              retries 30 minutes later. When done: measured $/window r, mechanics report (revision rounds, raw-alert
              reads, background coverage, dev F1), band; report to runs/autopilot/STAGE0_REPORT.md and Telegram.
  2. purchase waits (read-only portal check) until purchased credit appears, then records the purchase (spend.py
              mark) and picks the band from r. Band G (r > 0.85) or a broken stage 0 holds until the file
              runs/autopilot/GO exists.
  3. run      three lanes in parallel (v4 order, 2026-11-12). Lane L: learning_native chain (1, 3, 7, B2, B6, B11,
              B8). Lane S: the native stream (5). Lane H: the reference team and the rest (2, 4, 6a, 6b, 8, B10, B1,
              B3, B12, B4, B5, B7, B9). Stages 1, 5, 6a and 6b are new code paths: each waits for the file
              runs/autopilot/OK_<stage>, created after its one-window live check. A stage starts only if the portal balance covers its high
              estimate x1.4 plus what running stages and every unfinished main stage still reserve, plus the $40
              floor until 2026-11-18. Backups that do not fit are skipped (first fit). Main stages are never skipped:
              if one cannot be afforded the lane holds and says so. No stage starts after LAST_START (2026-12-08 12:00 UTC).
              If stage 0 showed no revision rounds, B5 (forced-revision Lead) is moved to the front of the backups.

Control files in runs/autopilot/: PAUSE (finish running stages, start nothing new), GO (release a hold),
STOP (also used by tests: exit at the next loop). Log: runs/autopilot/autopilot.log; one log per stage.

    python3 autopilot.py --status        # what it is doing and what it would do next (read-only)
    python3 autopilot.py --once          # one decision step, then exit (cron uses the default loop)
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain_updates as plain  # noqa: E402
AP = HERE / "runs" / "autopilot"
STATE = AP / "state.json"
STAGE0_AT = dt.datetime(2026, 11, 11, 17, 35, tzinfo=dt.timezone.utc)
FLOOR_FROM = dt.datetime(2026, 11, 18, 0, 0, tzinfo=dt.timezone.utc)
LAST_START = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.timezone.utc)  # due 12-09 (moved from 11-24 on 12-05)
FLOOR = 40.0
MIN_PURCHASE = 50.0          # purchased credit above this means the user bought
BAND_G = 0.85                # $/window above which the v4 core (1-5, 532 windows) no longer fits: hold
# Global priority (funding_plan.py order, v4 of 2026-11-12: Hermes-specific arms first). Stages are split into
# the plan's units where it helps first fit.
# 2026-12-07 (user): 8 and leave-one-dataset-out 2 and 4 (B6b, B6d) moved ahead of 7. Pass 2 of the learning team
# added nothing on the main test, so whether learning carries over to unseen datasets is the open question now.
PRIORITY = ["1", "2", "3", "4", "5", "6a", "6b", "8", "B6b", "B6d", "7", "B2", "B6a", "B6c", "B6e", "B10", "B11",
            "B1", "B3", "B12", "B4a", "B4b", "B5", "B7", "B8", "B9a", "B9b"]
LEARNING = {"1", "3", "7", "B2", "B6a", "B6b", "B6c", "B6d", "B6e", "B11", "B8"}
STREAM = {"5"}               # one home, strictly sequential, long: its own lane
LANES = {"L": [s for s in PRIORITY if s in LEARNING], "S": [s for s in PRIORITY if s in STREAM],
         "H": [s for s in PRIORITY if s not in LEARNING and s not in STREAM]}
CORE = {"1", "2", "3", "4", "5"}            # never skipped
MAIN = CORE | {"6a", "6b", "7", "8"}
DEPS = {"3": {"1"}, "B1": {"1"}, "B3": {"1"}}
# Stages whose code path has never run against a model. Each waits for runs/autopilot/OK_<stage>, created by hand
# after its one-window live check passed (PLAN_v2.md, v4 verification). 7 and the learning backups reuse stage 1's path.
NEEDS_CHECK = {"1", "5", "6a", "6b"}
# stage -> (funding_plan item prefix, unit labels or None for the whole item)
ITEM = {"1": ("S1", None), "2": ("S2", None), "3": ("S3", None), "4": ("S4", None), "5": ("S5", None),
        "6a": ("S6", ["D_tools"]), "6b": ("S6", ["D_selfdirected"]), "7": ("S7", None), "8": ("S8", None),
        "B2": ("B2", None), "B6a": ("B6", ["fold cptc2018"]), "B6b": ("B6", ["fold excytin"]),
        "B6c": ("B6", ["fold ainception"]), "B6d": ("B6", ["fold guide"]), "B6e": ("B6", ["fold cptc2019"]),
        "B10": ("B10", None), "B11": ("B11", None), "B1": ("B1", None), "B3": ("B3", None), "B12": ("B12", None),
        "B4a": ("B4", ["D_tools r2", "D_swapmodels r2", "D_samemodel r2", "H3_noreview r2"]),
        "B4b": ("B4", ["D_tools r3", "D_swapmodels r3", "D_samemodel r3", "H3_noreview r3"]), "B5": ("B5", None),
        "B7": ("B7", None), "B8": ("B8", None), "B9a": ("B9", ["r4"]), "B9b": ("B9", ["r5"])}
POLL = 60
PORTAL_RETRY = 600       # seconds before a failed balance check is tried again


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def log(msg: str) -> None:
    AP.mkdir(parents=True, exist_ok=True)
    line = f"{now():%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line, flush=True)
    with (AP / "autopilot.log").open("a") as f:
        f.write(line + "\n")


def _portal_total() -> float | None:
    p = portal()
    return float(p["total_usable_credits"]) if p and p.get("total_usable_credits") is not None else None


def notify(msg: str) -> None:
    """Telegram via the existing ASOC bot (best effort; never fails the run)."""
    log("notify: " + msg.splitlines()[0])
    try:
        spec = importlib.util.spec_from_file_location("asoc_bot", Path.home() / "asoc-notify" / "asoc_bot.py")
        bot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bot)
        bot.send("Hermes autopilot: " + msg)
    except Exception as e:  # noqa: BLE001
        log(f"notify failed: {e}")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"phase": "stage0", "done": [], "skipped": [], "failed": [], "running": {}, "notes": [], "notified": []}


def save_state(st: dict) -> None:
    AP.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def once_notify(st: dict, key: str, msg: str) -> None:
    if key not in st["notified"]:
        st["notified"].append(key)
        notify(msg)


# --- measurements ------------------------------------------------------------------------------------------

def stage0_report(run_dir: Path = HERE / "runs" / "pilot_dev-r3") -> dict:
    """Cost per window and the mechanics stage 0 is meant to check. Read-only."""
    sys.path.insert(0, str(HERE))
    import batch
    import hscore
    preds = sorted((run_dir / "predictions").glob("*.json"))
    spent, complete = batch.run_cost(run_dir)
    n = len(preds)
    rep = {"windows": n, "spent": round(spent, 3), "cost_complete": complete,
           "rate": round(spent / n, 4) if n else None, "revision_rounds": {}, "unassigned_clusters": {},
           "raw_alert_reads": 0, "f1_by_dataset": {}}
    for p in preds:
        a = json.loads((run_dir / "work" / p.stem / "answer.json").read_text())
        rep["revision_rounds"][p.stem] = a.get("review_rounds")
        rep["unassigned_clusters"][p.stem] = (a.get("repairs") or {}).get("unassigned_clusters")
    for prof in ("correlator", "lead"):
        db = run_dir / "home" / "profiles" / prof / "state.db"
        if db.exists():
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rep["raw_alert_reads"] += sum(1 for (tc,) in con.execute(
                "select tool_calls from messages where tool_calls is not null") if "window.jsonl" in (tc or ""))
            con.close()
    if n:
        sc = hscore.score_run(run_dir, "dev")
        rep["f1_by_dataset"] = {ds: round(v["f1"], 3) for ds, v in sc.get("by_dataset", {}).items()}
    rep["windows_with_revisions"] = sum(1 for v in rep["revision_rounds"].values() if v)
    return rep


_ITEMS: list = []


def stage_windows(stage: str) -> float:
    import funding_plan as fp
    if not _ITEMS:
        _ITEMS.extend(fp.items(json.loads((HERE / "configs" / "experiments.json").read_text())))
    name, units = ITEM[stage]
    it = next(i for i in _ITEMS if i["name"].split(" ")[0] == name)
    return sum(w for lab, w in it["units"] if units is None or lab in units)


def n_stage0_done(run_dir: Path = HERE / "runs" / "pilot_dev-r3") -> int:
    return len(list((run_dir / "predictions").glob("*.json")))


DONE_LINE = re.compile(r"^\S+: (\d+ groups, rounds=|F1 |NO ANSWER)", re.M)


def windows_done(stage: str) -> int:
    """Windows the stage has finished so far, over all its attempts: batch.py and learning.py print one line per
    finished window and never reprint a window a re-run skips. Lines lost to a crash only make this low (safe)."""
    try:
        return len(DONE_LINE.findall((AP / f"stage_{stage}.log").read_text(errors="replace")))
    except OSError:
        return 0


def stage_left(stage: str) -> float:
    """Windows the stage still has to run (2026-12-07: a retried stage used to reserve money for all of them)."""
    return max(0.0, stage_windows(stage) - windows_done(stage))


def stage_high(stage: str, rate: float) -> float:
    """High estimate of what one stage still costs: windows left x rate x 1.25, the margin the per-command caps use."""
    return stage_left(stage) * rate * 1.25


_PORTAL = {"at": 0.0, "value": None}


def portal(max_age: float = 300.0) -> dict | None:
    """Read-only balance check, cached for max_age seconds (pass 0 to force a fresh read)."""
    if _PORTAL["value"] is not None and time.time() - _PORTAL["at"] < max_age:
        return _PORTAL["value"]
    # A failed check is not retried for PORTAL_RETRY seconds (it used to run every minute for days while logged out).
    if _PORTAL["value"] is None and time.time() - _PORTAL.get("failed_at", 0.0) < PORTAL_RETRY:
        return None
    hp = Path.home() / ".hermes/tools/python-3.14.7+20260901-linux-x64/bin/python3"
    r = subprocess.run([str(hp), "-I", str(HERE / "tools" / "portal_balance.py")], capture_output=True, text=True,
                       timeout=90)
    try:
        v = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        _PORTAL.update(value=None, failed_at=time.time())
        log(f"portal check failed: {(r.stderr or r.stdout)[-200:]}")
        return None
    if v.get("total_usable_credits") is None:
        _PORTAL.update(value=None, failed_at=time.time())
        if v.get("logged_in") is False or v.get("error"):
            if not _PORTAL.get("warned"):
                _PORTAL["warned"] = True
                notify("Nous Portal login is gone (balance check: logged out). Nothing will start until you run "
                       "`hermes auth add nous` on the server.")
        log(f"portal check gave no balance: {v}")
        return None
    _PORTAL.update(at=time.time(), value=v, warned=False)
    return v


# --- decisions (pure, tested offline) ----------------------------------------------------------------------

def priority(st: dict) -> list[str]:
    pr = list(PRIORITY)
    if st.get("promote_b5"):
        pr.remove("B5")
        pr.insert(pr.index("B1"), "B5")
    return pr


def order(st: dict) -> dict[str, list[str]]:
    pr = priority(st)
    return {"L": [s for s in pr if s in LEARNING], "S": [s for s in pr if s in STREAM],
            "H": [s for s in pr if s not in LEARNING and s not in STREAM]}


def live_ok(stage: str) -> bool:
    """True unless the stage still waits for its one-window live check (the file runs/autopilot/OK_<stage>)."""
    return stage not in NEEDS_CHECK or (AP / f"OK_{stage}").exists()


def next_stage(st: dict, lane: str, t: dt.datetime, balance: float, rate: float, high=stage_high,
               checked=None, real_balance: float | None = None) -> tuple[str | None, str]:
    """The stage this lane should start now, or None with the reason.

    Money rule: a stage may start if the balance covers its high estimate plus the high estimates of every
    stage ahead of it in global priority that has not started yet (in either lane), plus what running stages
    reserve, plus the $40 floor until 11-18. Core stages (1-5) are never skipped: the lane waits. Any other stage
    that does not fit now waits if it could fit once the floor is released and the stages ahead have started or
    been skipped; it is skipped only if it cannot fit even then (first fit), so smaller later stages get the rest."""
    if t >= LAST_START:
        return None, f"past the last start date ({LAST_START:%Y-%m-%d %H:%M} UTC)"
    finished = set(st["done"]) | set(st["skipped"]) | set(st["failed"])
    running = set(st["running"])
    pr = priority(st)
    reserve_running = sum(high(s, rate) for s in st["running"])  # what running stages still need, not their start
    floor = FLOOR if t < FLOOR_FROM else 0.0
    unchecked: list[str] = []
    for s in order(st)[lane]:
        if s in finished or s in running:
            continue
        if any(d not in st["done"] for d in DEPS.get(s, ())):
            return None, f"{s} waits for {sorted(DEPS[s])}"
        if not (checked or live_ok)(s):
            if s in CORE:
                return None, f"{s} waits for its live check (runs/autopilot/OK_{s})"
            unchecked.append(s)  # a non-core stage without its check is passed over, not skipped: later stages go on
            continue
        need = high(s, rate)
        ahead = [p for p in pr[:pr.index(s)] if p not in finished and p not in running]
        reserve_ahead = sum(high(p, rate) for p in ahead)
        free = balance - reserve_running - floor - reserve_ahead
        if need <= free:
            return s, f"start {s}: needs ${need:.0f}, free ${free:.0f}"
        if s in CORE:
            return None, f"core stage {s} needs ${need:.0f}, free ${free:.0f}: waiting (core is never skipped)"
        if need <= balance - reserve_running:  # could fit once the floor is released and the stages ahead resolve
            return None, (f"{s} needs ${need:.0f}, free ${free:.0f}: waiting for "
                          + ("the floor release on 11-18" if floor else "") + (" and " if floor and ahead else "")
                          + (f"the stages ahead ({', '.join(ahead[:4])})" if ahead else ""))
        st["skipped"].append(s)
        finished.add(s)  # stages behind it no longer reserve money for it
        st["notes"].append(f"{t:%m-%d %H:%M} skipped {s}: needs ${need:.0f}, free ${free:.0f}")
    if unchecked:
        return None, f"{', '.join(unchecked)} waits for its live check (runs/autopilot/OK_<stage>)"
    return circle_back(st, lane, rate, high, real_balance)


def circle_back(st: dict, lane: str, rate: float, high=stage_high, real_balance: float | None = None
                ) -> tuple[str | None, str]:
    """Called when a lane has nothing left but stages skipped for money (2026-12-07, user). Those get a second look
    against the real money left (real_balance: Hermes' estimates x the measured k, no extra margin), first fit in
    priority order, after reserving what running stages and every unstarted, unskipped stage still need. While
    anything else still runs or waits to start, the lane waits instead of finishing, as money may free up."""
    skipped = [s for s in order(st)[lane] if s in st["skipped"]]
    if not skipped:
        return None, "lane finished"
    finished = set(st["done"]) | set(st["skipped"]) | set(st["failed"])
    waiting = [s for s in priority(st) if s not in finished and s not in st["running"]]
    free = -math.inf if real_balance is None else (
        real_balance - REAL_SAFETY - sum(high(s, rate) for s in st["running"]) - sum(high(s, rate) for s in waiting))
    pr = priority(st)
    for s in skipped:
        need = high(s, rate)
        # a skipped main stage ahead of s in another lane keeps its money: an extra never takes it from step 7
        main_ahead = [p for p in pr[:pr.index(s)] if p in st["skipped"] and p in MAIN and p not in order(st)[lane]]
        if need <= free - sum(high(p, rate) for p in main_ahead):
            st["skipped"].remove(s)
            st.setdefault("circled_back", []).append(s)
            return s, f"circle back to {s}: needs ${need:.0f}, real money free ${free:.0f}"
    if st["running"] or waiting:
        return None, f"waiting to circle back to {', '.join(skipped)} (real money free ${free:.0f})"
    return None, "lane finished"


def band_ok(rate: float | None, rep: dict) -> tuple[bool, str]:
    if not rep.get("windows"):
        return False, "stage 0 produced no predictions"
    if rep["windows"] < 8:
        return False, f"only {rep['windows']}/10 dev windows produced a prediction"
    if not rep.get("cost_complete"):
        return False, "a window reported no cost"
    if rate is None or rate > BAND_G:
        return False, f"cost ${rate}/window is band G (> ${BAND_G:.2f}): apply cost levers first"
    return True, "ok"


# --- the loop ----------------------------------------------------------------------------------------------

def run_stage(stage: str, floor_released: bool, rate: float = 0.35) -> subprocess.Popen:
    AP.mkdir(parents=True, exist_ok=True)
    out = open(AP / f"stage_{stage}.log", "a")
    out.write(f"\n=== {now():%Y-%m-%dT%H:%M:%SZ} start stage {stage}\n")
    out.flush()
    args = ["bash", str(HERE / "funded_queue.sh"), stage, "--execute"] + (["--floor-released"] if floor_released else [])
    env = {**__import__("os").environ, "CAP_SCALE": f"{cap_scale(rate):.3f}", "SKIP_AFFORD": "1",
           "PYTHONUNBUFFERED": "1"}  # one log line per finished window as it happens (windows_done, watchdog)
    return subprocess.Popen(args, cwd=HERE, stdout=out, stderr=subprocess.STDOUT, env=env)


class Adopted:
    """A stage process left running by a previous autopilot copy (not our child, so no exit code): finished when
    the pid is gone; its exit code is read from the stage log ("stopped (exit N)" since the stage's last start,
    else 0, as funded_queue.sh prints that line on every failure)."""

    def __init__(self, stage: str, pid: int):
        self.stage, self.pid = stage, pid

    def poll(self) -> int | None:
        if live_stage_pid(self.stage) == self.pid:
            return None
        try:
            text = (AP / f"stage_{self.stage}.log").read_text(errors="replace")
        except OSError:
            return 1
        last = text.rsplit("start stage ", 1)[-1]
        m = re.findall(r"^stopped \(exit (\d+)\)", last, re.M)
        return int(m[-1]) if m else 0

    def wait(self) -> int:
        while (rc := self.poll()) is None:
            time.sleep(POLL)
        return rc


def live_stage_pid(stage: str) -> int | None:
    """pid of a running `funded_queue.sh <stage>` process, if any."""
    for d in Path("/proc").glob("[0-9]*"):
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        for i, a in enumerate(args[:-1]):
            if a.endswith(b"funded_queue.sh") and args[i + 1].decode(errors="replace") == stage:
                return int(d.name)
    return None


def retry_requests(st: dict) -> None:
    """runs/autopilot/RETRY_<stage>: put a failed or skipped stage back in the queue (after a fix), then the file
    is removed. The stage resumes where it stopped."""
    for f in sorted(AP.glob("RETRY_*")):
        s = f.name[len("RETRY_"):]
        for k in ("failed", "skipped"):
            if s in st[k]:
                st[k].remove(s)
        for lane, stages in LANES.items():  # a lane marked finished must look again (2026-12-07: B2 sat unstarted)
            if s in stages and lane in st.get("lane_done", []):
                st["lane_done"].remove(lane)
        f.unlink()
        log(f"stage {s}: retry requested; back in the queue")


def cap_scale(rate: float) -> float:
    """funded_queue.sh caps assume about $0.40/window (1.25x of it); scale them up when the measured rate is higher."""
    return max(1.0, rate / 0.40)


def step(st: dict, procs: dict) -> bool:
    """One decision step. Returns False when there is nothing left to do."""
    t = now()
    if (AP / "STOP").exists():
        return False
    if st["phase"] == "stage0":
        if t < STAGE0_AT:
            return True
        if "0" in procs:
            rc = procs["0"].poll()
            if rc is None:
                return True
            del procs["0"]
            st["running"].pop("0", None)
            if rc == 5 and n_stage0_done() < 8:
                st["retry_stage0_at"] = (t + dt.timedelta(minutes=30)).isoformat()
                log("stage 0 hit the usage window; retrying in 30 minutes")
                return True
            if rc == 5:
                log(f"stage 0 hit the usage window after {n_stage0_done()}/10 windows: enough for the gate, reporting")
            rep = stage0_report()
            st["stage0"] = rep
            st["rate"] = rep["rate"]
            st["promote_b5"] = rep["windows_with_revisions"] == 0
            write_stage0_report(rep)
            ok, why = band_ok(rep["rate"], rep)
            st["phase"] = "purchase"
            st["hold"] = None if ok else why
            notify(stage0_text(rep, ok, why))
            return True
        retry = st.get("retry_stage0_at")
        if retry and t < dt.datetime.fromisoformat(retry):
            return True
        procs["0"] = run_stage("0", False)
        st["running"]["0"] = {"since": t.isoformat(), "reserve": 0.0}
        log("stage 0 started")
        return True
    if st["phase"] == "purchase":
        if st.get("hold") and not (AP / "GO").exists():
            once_notify(st, "hold:" + st["hold"], f"holding before purchase use: {st['hold']}. "
                        "Create runs/autopilot/GO to continue anyway.")
            return True
        p = portal()
        if not p or (p.get("purchased_credits_remaining") or 0) < MIN_PURCHASE:
            return True
        p = portal(max_age=0)
        bal = float(p["total_usable_credits"])
        import spend
        est = sum(v for v in spend.ledger().values() if v == v)
        spend.MARK.write_text(json.dumps({"balance": bal, "estimated": est, "purchased": bal}, indent=1))
        st["phase"] = "run"
        st["purchase"] = {"balance": bal, "estimated": est, "at": t.isoformat()}
        notify(f"credits detected (${bal:.2f}); purchase recorded. Starting the plan at ${st['rate']}/window. "
               "Make sure 'Keep going on credits' is on in the Nous Portal.")
        return True
    # phase run
    retry_requests(st)
    for s, pr in list(procs.items()):
        rc = pr.poll()
        if rc is None:
            continue
        del procs[s]
        st["running"].pop(s, None)
        if rc == 0:
            st["done"].append(s)
            log(f"stage {s} done")
            plain.send(plain.finished(st, s, _portal_total()))
        elif rc == 5:
            st["quota_wait_until"] = (t + dt.timedelta(minutes=30)).isoformat()
            log(f"stage {s}: provider quota (exit 5); retrying every 30 minutes")
            if f"quota:{t:%m-%d}" not in st["notified"]:
                st["notified"].append(f"quota:{t:%m-%d}")
                plain.send(plain.quota(_portal_total()))
        elif rc == 3:
            st["skipped"].append(s)
            log(f"stage {s}: balance check refused it; skipped")
        else:
            st["failed"].append(s)
            log(f"stage {s} FAILED (exit {rc}); see runs/autopilot/stage_{s}.log")
            plain.send(plain.failed(st, s, rc, _portal_total()))
    if plain.digest_due(st, t):
        st["last_digest"] = t.isoformat()
        plain.send(plain.digest(st, stage_windows, _portal_total(), (AP / "PAUSE").exists()))
    if (AP / "PAUSE").exists():
        return bool(procs)
    qw = st.get("quota_wait_until")
    if qw and t < dt.datetime.fromisoformat(qw):
        return True
    rate = recut_rate(st)
    busy_lanes = {st["running"][s]["lane"] for s in st["running"] if "lane" in st["running"][s]}
    st.setdefault("lane_done", [])
    for lane in LANES:
        if lane in busy_lanes or lane in st["lane_done"]:
            continue
        p = portal(max_age=0 if not procs else 300)
        if not p:
            return True
        total = float(p["total_usable_credits"])
        s, why = next_stage(st, lane, t, plan_balance(st, total), rate,
                            real_balance=plan_balance(st, total, real=True))
        if why == "lane finished":
            st["lane_done"].append(lane)
            log(f"lane {lane} finished")
        if s:
            plain.begin(st, s)
            procs[s] = run_stage(s, t >= FLOOR_FROM, rate)
            st["running"][s] = {"since": t.isoformat(), "lane": lane, "reserve": stage_high(s, rate)}
            log(f"lane {lane}: {why}")
            plain.send(plain.started(s, round(stage_left(s)), rate, stage_high(s, rate), _portal_total()))
        elif why.startswith("core stage"):
            once_notify(st, f"mainhold:{lane}:{why[:20]}", why)
        elif why.startswith("waiting to circle back"):
            once_notify(st, f"circle:{lane}:{why[:40]}", f"lane {lane}: {why}")
        elif "live check" in why:
            once_notify(st, f"check:{why[:12]}", f"lane {lane}: stage {why}. The other lanes go on.")
    finished = set(st["done"]) | set(st["skipped"]) | set(st["failed"])
    all_stages = set(PRIORITY)
    if not procs and (finished >= all_stages or t >= LAST_START):
        once_notify(st, "finished", f"all stages finished or past the last start date. done {sorted(st['done'])}, "
                    f"skipped {sorted(st['skipped'])}, failed {sorted(st['failed'])}. Next: funded_queue.sh analyze.")
        return False
    return True


BUDGET_MARGIN = 1.10  # spend since the purchase mark is counted at max(k, 1) x this, so Hermes' estimates can be 10% low


REAL_SAFETY = 10.0  # dollars the circle-back pass leaves unspent under the budget


def plan_balance(st: dict, portal_total: float, real: bool = False) -> float:
    """Money the plan may still use. With a total budget in spend_purchase.json ("budget", set 2026-12-05 because
    the account auto-refills up to it), it is the budget minus the spend since the purchase mark (Hermes estimates
    x max(k, 1) x BUDGET_MARGIN), whatever the portal shows at the moment; without one, the live portal balance."""
    try:
        import spend
        m = json.loads(spend.MARK.read_text()) if spend.MARK.exists() else {}
    except (OSError, ValueError):
        m = {}
    if not m.get("budget"):
        return portal_total
    est = sum(v for v in spend.ledger().values() if v == v)
    if real:  # the circle-back pass: what the portal actually charged (estimates x measured k), no margin
        return float(m["budget"]) - max(0.0, est - m["estimated"]) * (st.get("k") or 1.0)
    spent = max(0.0, est - m["estimated"]) * max(st.get("k") or 1.0, 1.0) * BUDGET_MARGIN
    return float(m["budget"]) - spent


def recut_rate(st: dict) -> float:
    """r x k once enough has been spent since the purchase to measure k (spend.py)."""
    r = st.get("rate") or 0.35
    k = st.get("k")
    if time.time() - st.get("k_checked", 0) < 1800:
        return r * (k or 1.0)
    st["k_checked"] = time.time()
    try:
        import spend
        if spend.MARK.exists():
            est = sum(v for v in spend.ledger().values() if v == v)
            p = portal()
            mark = json.loads(spend.MARK.read_text())
            if p and float(p["total_usable_credits"]) > mark["balance"] + 0.01:
                st["refilled"] = True  # an auto refill raised the balance: portal deltas no longer measure k
            if p and not st.get("refilled"):
                kk = spend.k_factor(json.loads(spend.MARK.read_text()), float(p["total_usable_credits"]), est)
                if kk and (est - json.loads(spend.MARK.read_text())["estimated"]) >= 20:
                    if not k or abs(kk - k) > 0.05:
                        st["k"] = kk
                        log(f"k = {kk:.2f} (portal / estimate)")
                        if kk > 1.2:
                            once_notify(st, "k>1.2", f"the portal charges {kk:.2f}x Hermes' estimates; the queue is "
                                        "re-cut with that factor.")
                    k = st["k"]
    except Exception as e:  # noqa: BLE001
        log(f"k check failed: {e}")
    return r * (k or 1.0)


def stage0_text(rep: dict, ok: bool, why: str) -> str:
    return (f"stage 0 (v3 dev check) finished: {rep['windows']}/10 windows, ${rep['spent']:.2f} "
            f"(${rep['rate']}/window). Revision rounds on {rep['windows_with_revisions']} windows; raw-alert reads "
            f"{rep['raw_alert_reads']}; dev F1 {rep['f1_by_dataset']}. "
            + ("Ready: buy the credits (up to $500) and turn on 'Keep going on credits'; the autopilot starts on its own."
               if ok else f"HOLD: {why}. Create runs/autopilot/GO to continue anyway.")
            + " Details: runs/autopilot/STAGE0_REPORT.md")


def write_stage0_report(rep: dict) -> None:
    import funding_plan as fp
    cfg = json.loads((HERE / "configs" / "experiments.json").read_text())
    lines = ["# Stage 0 report (v3 dev mechanics check)", "", "```", json.dumps(rep, indent=1), "```", ""]
    if rep.get("rate"):
        s = fp.scenario(cfg, rep["rate"])
        lines += [f"Band {fp.band(rep['rate'])} at ${rep['rate']}/window:", "",
                  "| Band | $/window | Main | Backups by 11-18 | With the floor | $ by 11-18 | $ floor | $ unspent | Core |",
                  "|---|---|---|---|---|---|---|---|---|", f"| {fp.band(rep['rate'])} " + fp.describe(s)]
    (AP / "STAGE0_REPORT.md").write_text("\n".join(lines) + "\n")


def status() -> int:
    st = load_state()
    print(json.dumps({k: st.get(k) for k in ("phase", "rate", "k", "hold", "done", "skipped", "failed", "running")},
                     indent=1))
    print(f"stage 0 starts at {STAGE0_AT:%Y-%m-%d %H:%M} UTC; floor released {FLOOR_FROM:%m-%d}; "
          f"no starts after {LAST_START:%m-%d}")
    for f in ("PAUSE", "GO", "STOP"):
        if (AP / f).exists():
            print(f"control file present: {f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        return status()
    st = load_state()
    procs: dict = {}
    for s in list(st["running"]):  # a previous copy died: adopt its stages that still run, resume the others
        pid = live_stage_pid(s)
        if pid:
            procs[s] = Adopted(s, pid)
            log(f"stage {s} is still running (pid {pid}) from the last copy; adopted")
            continue
        log(f"stage {s} was running when the last copy stopped; it will be resumed")
        st["running"].pop(s)
    log(f"autopilot up (phase {st['phase']})")
    while True:
        more = step(st, procs)
        save_state(st)
        if a.once or not more:
            break
        time.sleep(POLL)
    for pr in procs.values():
        pr.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
