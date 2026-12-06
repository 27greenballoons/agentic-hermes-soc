"""Plain-language Telegram updates for the Hermes autopilot (user, 2026-12-05: "Give frequent updates with the
telegram bot to me in simple language. Also, at each step, tell me how much money is being spent.").

Every message says what happened in everyday words and how much money it took. Costs are Hermes' own estimates
(the same numbers spend.py adds up); the Nous balance is quoted next to them so the two can be compared.
A stage's own cost = the growth, since the stage started, of the run folders its log names (two stages can run at
the same time, so a plain "spent since then" would mix them)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
AP = HERE / "runs" / "autopilot"
DIGEST_EVERY = dt.timedelta(hours=1)

NAMES = {
    "1": "Step 1: teach the learning team on 18 practice windows, then lock in what it learned",
    "2": "Step 2: run the standard team 3 times on the main test set (the score to beat)",
    "3": "Step 3: test the learning team on the main test set and on 5 datasets it has never seen",
    "4": "Step 4: run the standard team twice on those 5 unseen datasets",
    "5": "Step 5: one long non-stop run where the team keeps learning as it goes",
    "6a": "Step 6a: try a version of the team with extra tools",
    "6b": "Step 6b: try a version of the team that organizes its own work",
    "7": "Step 7: second practice round for the learning team, then test again",
    "8": "Step 8: swap which AI model plays which role, and a check without the review step",
    "B1": "Extra: 3 new GUIDE customer datasets",
    "B2": "Extra: train the learning team on more kinds of data",
    "B3": "Extra: CPTC 2019 regional datasets",
    "B4a": "Extra: repeat the variant tests (round 2)", "B4b": "Extra: repeat the variant tests (round 3)",
    "B5": "Extra: test how the team lead revises its answers",
    "B6a": "Extra: leave-one-dataset-out learning (1 of 5)", "B6b": "Extra: leave-one-dataset-out learning (2 of 5)",
    "B6c": "Extra: leave-one-dataset-out learning (3 of 5)", "B6d": "Extra: leave-one-dataset-out learning (4 of 5)",
    "B6e": "Extra: leave-one-dataset-out learning (5 of 5)",
    "B7": "Extra: a cheaper team using only the smallest model",
    "B8": "Extra: learning in two passes",
    "B9a": "Extra: standard team, 4th repeat on unseen data", "B9b": "Extra: standard team, 5th repeat on unseen data",
    "B10": "Extra: standard team, 3rd repeat on unseen data",
    "B11": "Extra: third practice round for the learning team",
    "B12": "Extra: older comparison runs",
}


def name(stage: str) -> str:
    return NAMES.get(stage, f"Step {stage}")


REPLY_HINT = "(Reply to this message to ask Claude about it, or /hdo <fix> to get a fix proposal.)"


def send(msg: str) -> None:
    """Telegram via the ASOC bot; best effort, never raises."""
    try:
        spec = importlib.util.spec_from_file_location("asoc_bot", Path.home() / "asoc-notify" / "asoc_bot.py")
        bot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bot)
        bot.send("Hermes: " + msg)
    except Exception:  # noqa: BLE001
        pass


def _ledger() -> dict[str, float]:
    import spend
    return {k: v for k, v in spend.ledger().items() if v == v}


def _mark() -> dict:
    import spend
    try:
        return json.loads(spend.MARK.read_text())
    except (OSError, ValueError):
        return {}


def money(portal_total: float | None) -> str:
    """One line: spent since the purchase, budget left, and what Nous shows."""
    m = _mark()
    spent = max(0.0, sum(_ledger().values()) - m.get("estimated", 0.0))
    budget = m.get("budget") or m.get("purchased")
    s = f"Money so far: about ${spent:.2f} spent"
    if budget:
        s += f" of the ${budget:.0f} budget (about ${budget - spent:.2f} left)"
    if portal_total is not None:
        s += f". Nous account balance right now: ${portal_total:.2f}"
    return s + "."


def _log_dirs(stage: str, offset: int) -> set[str]:
    """Run folders named in this stage's log after byte offset (where this start of the stage began)."""
    f = AP / f"stage_{stage}.log"
    try:
        with f.open("rb") as fh:
            fh.seek(offset)
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return set()
    named = set(re.findall(r"runs/([A-Za-z0-9_.-]+)", text)) | _command_dirs(text)
    return {m for m in named if (HERE / "runs" / m).is_dir()} - {"autopilot"}


def _command_dirs(text: str) -> set[str]:
    """Run folders the stage's commands write to ("+ python3 batch.py C --repeat R ..."), so a run that prints
    its folder only at the end (learning.py stream) or not yet (a batch in progress) is still counted."""
    out = set()
    runs = HERE / "runs"
    for line in text.splitlines():
        if not line.startswith("+ python3 "):
            continue
        rep = re.search(r"--repeat (\d+)", line)
        if not rep:
            continue
        r = rep.group(1)
        m = re.match(r"\+ python3 learning\.py (train|stream|freeze) --condition (\S+)", line)
        if m:
            kind, c = m.groups()
            out.add({"train": f"{c}-train-r{r}", "stream": f"{c}-stream-r{r}", "freeze": f"{c}-r{r}"}[kind])
            continue
        m = re.match(r"\+ python3 batch\.py (\S+)", line)
        if not m:
            continue
        c = m.group(1)
        root = re.search(r"--data-root (\S+)", line)
        if not root:
            out.add(f"{c}-r{r}")
            continue
        d = root.group(1).rstrip("/")
        for cand in runs.glob(f"{c}-*-r{r}"):  # the dataset part of the name comes from the root's manifest
            try:
                dr = json.loads((cand / "run.json").read_text()).get("data_root") or ""
            except (OSError, ValueError):
                continue
            if dr.rstrip("/").split("/")[-1] == d.split("/")[-1] or dr.rstrip("/") == d:
                out.add(cand.name)
    return out


def begin(st: dict, stage: str) -> None:
    """Remember where the stage starts (kept across autopilot restarts, so a resumed stage is costed from its
    first start)."""
    info = st.setdefault("stage_info", {})
    if stage in info:
        return
    f = AP / f"stage_{stage}.log"
    info[stage] = {"offset": f.stat().st_size if f.exists() else 0, "ledger0": _ledger(),
                   "since": dt.datetime.now(dt.timezone.utc).isoformat()}


def stage_cost(st: dict, stage: str) -> tuple[float, int]:
    """(dollars, windows finished) for this stage so far."""
    info = st.get("stage_info", {}).get(stage)
    if not info:
        return 0.0, 0
    now, before = _ledger(), info["ledger0"]
    dirs = _log_dirs(stage, info["offset"])
    cost = sum(max(0.0, now.get(d, 0.0) - before.get(d, 0.0)) for d in dirs)
    wins = sum(len(list((HERE / "runs" / d / "predictions").glob("*.json"))) for d in dirs)
    return cost, wins


def started(stage: str, windows: int, rate: float, high: float, portal_total: float | None) -> str:
    return (f"STARTED {name(stage)}.\n"
            f"Size: {windows} windows. Expected cost about ${windows * rate:.0f} (at most about ${high:.0f}).\n"
            + money(portal_total))


def finished(st: dict, stage: str, portal_total: float | None) -> str:
    cost, _ = stage_cost(st, stage)
    return f"DONE {name(stage)}.\nThis step cost about ${cost:.2f}.\n" + money(portal_total)


def failed(st: dict, stage: str, rc: int, portal_total: float | None) -> str:
    cost, _ = stage_cost(st, stage)
    return (f"PROBLEM: {name(stage)} stopped with an error (code {rc}). It had cost about ${cost:.2f}. "
            "The other work keeps going; this step can be restarted later and picks up where it stopped.\n"
            + money(portal_total) + "\n" + REPLY_HINT)


def quota(portal_total: float | None) -> str:
    return ("WAITING: Nous refused more requests for now (usage limit), even though there is money in the account. "
            "Nothing extra is charged while waiting. Trying again every 30 minutes.\n" + money(portal_total))


def digest(st: dict, windows_of, portal_total: float | None, paused: bool) -> str:
    """Hourly summary. windows_of(stage) -> planned window count."""
    lines = ["Hourly update."]
    if st["running"]:
        for s in st["running"]:
            cost, wins = stage_cost(st, s)
            lines.append(f"Working on: {name(s)}. About {wins} of {windows_of(s)} windows done, "
                         f"about ${cost:.2f} spent on it so far.")
    elif paused:
        lines.append("Paused: nothing is running and nothing new will start until the pause is lifted.")
    else:
        lines.append("Nothing running right now.")
    if st["done"]:
        lines.append("Finished: " + ", ".join(f"step {s}" for s in st["done"]) + ".")
    if st["failed"]:
        lines.append("Had problems: " + ", ".join(f"step {s}" for s in st["failed"]) + ".")
    lines.append(money(portal_total))
    return "\n".join(lines)


def digest_due(st: dict, t: dt.datetime) -> bool:
    last = st.get("last_digest")
    return not last or t - dt.datetime.fromisoformat(last) >= DIGEST_EVERY
