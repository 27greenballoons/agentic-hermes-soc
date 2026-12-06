"""Urgent Telegram alerts for the paid Hermes runs (user, 2026-12-05: "if theres any major bottlenecks or major
spending at any point, send me an urgent message on telegram").

Runs from cron every 10 minutes, separate from autopilot.py (which is busy running stages and should not be
restarted mid-run). Reads autopilot's state.json, the spend ledger, the stage logs and, at most every 30 minutes,
the Nous balance. Each alert is sent at most once per COOLDOWN for the same cause. Its own memory:
runs/autopilot/watchdog.json.

Major spending: more than SPEND_PER_HOUR in the last hour; the budget passing 75% / 90%; a step costing more than
its expected cost x 1.25; the Nous balance below LOW_BALANCE (auto refill may not be working).
Bottlenecks: a step with no progress for STALL; the autopilot not running or nothing running while work is left;
Nous making runs wait (usage limit); the Nous login gone; a step failing; core steps not started near the deadline.

    python3 watchdog.py            # one check (what cron runs)
    python3 watchdog.py --dry-run  # print what would be sent, send nothing, change nothing
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import autopilot as ap  # noqa: E402
import plain_updates as pu  # noqa: E402

WD = ap.AP / "watchdog.json"
SPEND_PER_HOUR = 35.0        # three lanes at ~$0.60/window and ~5.5 min/window are about $20/hour
STAGE_OVERRUN = 1.25         # a step past its expected cost x this
LOW_BALANCE = 20.0           # Nous balance below this while budget is left: is auto refill working?
STALL = dt.timedelta(minutes=60)
IDLE = dt.timedelta(minutes=30)
COOLDOWN = dt.timedelta(hours=3)
PORTAL_EVERY = dt.timedelta(minutes=30)
CORE = ("1", "2", "3", "4", "5")


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def autopilot_alive() -> bool:
    r = subprocess.run(["pgrep", "-f", "python3 autopilot.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def portal(wd: dict, t: dt.datetime) -> dict | None:
    """Nous balance via the read-only check, at most every PORTAL_EVERY (cached in watchdog.json)."""
    last = wd.get("portal_at")
    if last and t - dt.datetime.fromisoformat(last) < PORTAL_EVERY:
        return wd.get("portal")
    hp = ap.Path.home() / ".hermes/tools/python-3.14.7+20260901-linux-x64/bin/python3"
    try:
        r = subprocess.run([str(hp), "-I", str(HERE / "tools" / "portal_balance.py")], capture_output=True,
                           text=True, timeout=60)
        v = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        v = None
    wd["portal_at"], wd["portal"] = t.isoformat(), v
    return v


def checks(st: dict, wd: dict, t: dt.datetime, p: dict | None, alive: bool, paused: bool) -> list[tuple[str, str]]:
    """(key, message) for every urgent condition true right now."""
    out: list[tuple[str, str]] = []
    mark = pu._mark()
    led = pu._ledger()
    est = sum(led.values())
    spent = max(0.0, est - mark.get("estimated", 0.0))
    budget = mark.get("budget") or mark.get("purchased") or 0.0
    bal = p.get("total_usable_credits") if p else None

    # --- spending ---
    hist = [h for h in wd.get("spend_hist", []) if t - dt.datetime.fromisoformat(h[0]) <= dt.timedelta(hours=2)]
    hist.append([t.isoformat(), spent])
    wd["spend_hist"] = hist
    old = [h for h in hist if t - dt.datetime.fromisoformat(h[0]) >= dt.timedelta(minutes=55)]
    if old:
        last_hour = spent - old[-1][1]
        if last_hour > SPEND_PER_HOUR:
            out.append(("fast", f"Spending is faster than planned: about ${last_hour:.2f} in the last hour "
                                f"(normal is about $20). If you want to stop new steps, tell me (or create the "
                                f"file runs/autopilot/PAUSE)."))
    if budget:
        for pct in (90, 75):
            if spent >= budget * pct / 100:
                out.append((f"budget{pct}", f"{pct}% of the ${budget:.0f} budget is used (about ${spent:.2f}). "
                                            f"About ${budget - spent:.2f} left."))
                break
    for s in st.get("running", {}):
        cost, wins = pu.stage_cost(st, s)
        expected = ap.stage_windows(s) * (st.get("rate") or 0.6)
        if expected and cost > expected * STAGE_OVERRUN:
            out.append((f"over:{s}", f"{pu.name(s)} has cost about ${cost:.2f}, more than expected "
                                     f"(about ${expected:.0f}). It has {wins} of {ap.stage_windows(s):.0f} windows "
                                     f"done. Its own cost limit will stop it if it keeps going."))
    if bal is not None and bal < LOW_BALANCE and budget - spent > LOW_BALANCE:
        out.append(("lowbal", f"The Nous balance is down to ${bal:.2f} but about ${budget - spent:.2f} of the "
                              f"budget is left. Auto refill may not have kicked in: please check the Nous Portal."))

    # --- bottlenecks ---
    if p is not None and p.get("logged_in") is False:
        out.append(("login", "Hermes is logged out of Nous, so nothing can run. Please log in on the server: "
                             "hermes auth add nous"))
    seen = set(wd.get("failed_seen", []))
    for s in st.get("failed", []):
        if s not in seen:
            out.append((f"failed:{s}", f"{pu.name(s)} stopped with an error. The other steps keep going."))
    wd["failed_seen"] = list(st.get("failed", []))
    qw = st.get("quota_wait_until")
    if qw and t < dt.datetime.fromisoformat(qw):
        out.append(("quota", "Nous is refusing more requests right now (usage limit) even though there is money. "
                             "Runs are waiting and retry every 30 minutes. If this keeps happening, purchased "
                             "credit is probably not being used: check the Nous Portal billing settings."))
    prog = wd.setdefault("progress", {})
    for s in st.get("running", {}):
        cur = list(pu.stage_cost(st, s))
        prev = prog.get(s)
        if not prev or prev["v"] != cur:
            prog[s] = {"v": cur, "at": t.isoformat()}
        elif t - dt.datetime.fromisoformat(prev["at"]) >= STALL:
            mins = int((t - dt.datetime.fromisoformat(prev["at"])).total_seconds() // 60)
            out.append((f"stall:{s}", f"{pu.name(s)} has made no progress for {mins} minutes "
                                      f"(stuck at {cur[1]} windows, ${cur[0]:.2f})."))
    for s in list(prog):
        if s not in st.get("running", {}):
            prog.pop(s)
    finished = set(st.get("done", [])) | set(st.get("skipped", [])) | set(st.get("failed", []))
    work_left = not finished >= set(ap.PRIORITY) and t < ap.LAST_START
    if st.get("phase") == "run" and work_left and not paused:
        if not alive:
            out.append(("dead", "The autopilot program is not running, so no new steps will start. It should "
                                "restart by itself within 15 minutes; if this message repeats, it needs a look."))
        if not st.get("running"):
            idle_since = wd.setdefault("idle_since", t.isoformat())
            if t - dt.datetime.fromisoformat(idle_since) >= IDLE:
                out.append(("idle", "Nothing has been running for 30+ minutes although work is left. Most likely "
                                    "it is waiting for money (budget) or a step is on hold. Last note: "
                                    + last_reason()))
        else:
            wd.pop("idle_since", None)
    if ap.LAST_START - t <= dt.timedelta(hours=12):
        missing = [s for s in CORE if s not in st.get("done", []) and s not in st.get("running", {})]
        if missing:
            out.append(("deadline", f"Less than 12 hours before the last start time "
                                    f"({ap.LAST_START:%m-%d %H:%M} UTC) and core steps {', '.join(missing)} have "
                                    f"not started. They may not finish by the 12-09 deadline."))
    return out


def last_reason() -> str:
    try:
        lines = (ap.AP / "autopilot.log").read_text().splitlines()
    except OSError:
        return "none"
    for ln in reversed(lines):
        if "autopilot up" not in ln:
            return ln[21:200]
    return "none"


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--dry-run", action="store_true")
    args = a.parse_args(argv)
    t = now()
    st = load(ap.STATE, {})
    wd = load(WD, {})
    p = portal(wd, t)
    alerts = checks(st, wd, t, p, autopilot_alive(), (ap.AP / "PAUSE").exists())
    sent = wd.setdefault("sent", {})
    for key, msg in alerts:
        last = sent.get(key)
        if last and t - dt.datetime.fromisoformat(last) < COOLDOWN:
            continue
        bal = p.get("total_usable_credits") if p else None
        text = "URGENT: " + msg + "\n" + pu.money(bal) + "\n" + pu.REPLY_HINT
        if args.dry_run:
            print(text + "\n")
            continue
        pu.send(text)
        sent[key] = t.isoformat()
        with (ap.AP / "autopilot.log").open("a") as f:
            f.write(f"{t:%Y-%m-%dT%H:%M:%SZ} watchdog URGENT {key}: {msg[:150]}\n")
    if not args.dry_run:
        WD.write_text(json.dumps(wd, indent=1))
    elif not alerts:
        print("no urgent conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
