"""Run the Hermes SOC team on a Hermes kanban board (the plan's main design).

Per window, code first builds micro-clusters and the files the agents read (clusters.py); then three cards in a
chain: analyst (labels rule signatures and address roles) -> correlator (groups clusters) -> lead (reviews; may add
up to `rounds` revision cards). Between the analyst and correlator cards the runner joins the labels onto the
cluster table in code (maybe_annotate, run before every dispatch). Each card is pinned to a model with the per-card override, files move through the
card workspace (`dir:` = runs/<id>/work/<window>), and the board is the delegation log.

    python kanban_runner.py plan   H1_main --repeat 1 --windows test-010   # creates cards, calls no model
    python kanban_runner.py collect H1_main --repeat 1                     # board + files -> predictions
    (executing is done by batch.py with --execute, which dispatches the cards)

Creating cards is free: nothing runs until a dispatcher spawns a worker, and this module never starts
the gateway. `dispatch` below is only reached from batch.py --execute.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import clusters
from common import HERE, apply_models, link_auth, make_fresh_home, read_window, write_json, write_prediction
from hscore import usage_from_obj
from team import clean_groups

FINAL = "final.json"
TERMINAL = {"done", "archived"}
STOPPED = {"blocked", "triage"}


def slug(run_name: str) -> str:
    return "hsoc-" + re.sub(r"[^a-z0-9]+", "-", run_name.lower()).strip("-")


class Board:
    """Thin wrapper over `hermes kanban` for one board under one Hermes home."""

    def __init__(self, home: Path, run_name: str):
        self.slug = slug(run_name)
        self.home = Path(home)
        self.env = dict(os.environ, HERMES_HOME=str(link_auth(Path(home))), HERMES_KANBAN_BOARD=self.slug)

    def cli(self, *args, check=True) -> str:
        r = subprocess.run(["hermes", "kanban", *args], capture_output=True, text=True, env=self.env)
        if check and r.returncode != 0:
            raise RuntimeError(f"hermes kanban {' '.join(args[:2])}: {(r.stderr or r.stdout)[-400:]}")
        return r.stdout

    def init(self) -> None:
        env = dict(self.env)
        env.pop("HERMES_KANBAN_BOARD", None)
        subprocess.run(["hermes", "kanban", "init"], capture_output=True, text=True, env=env)
        r = subprocess.run(["hermes", "kanban", "boards", "create", self.slug],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0 and "exist" not in (r.stderr + r.stdout).lower():
            raise RuntimeError(f"boards create {self.slug}: {(r.stderr or r.stdout)[-300:]}")

    def create(self, title, body, assignee, model, key, parents=(), workspace=None) -> str:
        a = ["create", title, "--body", body, "--assignee", assignee, "--idempotency-key", key, "--json",
             "--max-retries", "2"]
        if model:
            a += ["--model", model, "--provider", "nous"]
        for p in parents:
            a += ["--parent", p]
        if workspace:
            a += ["--workspace", f"dir:{workspace}"]
        out = json.loads(self.cli(*a))
        return out.get("id") or out.get("task_id")

    def tasks(self) -> list[dict]:
        out = json.loads(self.cli("list", "--json"))
        return out if isinstance(out, list) else out.get("tasks", [])

    def show(self, tid: str) -> dict:
        return json.loads(self.cli("show", tid, "--json"))

    def runs(self, tid: str):
        return json.loads(self.cli("runs", tid, "--json"))


def models_for(cfg: dict, cond: dict) -> dict:
    return {**cfg["models"], **cond.get("models_override", {})}


NOROLES_NOTE = ("This run has no address roles: the table shows addresses as src / dst / host, not by role "
                "(attacker / target / infra); ignore any role instructions in your role prompt. ")


FORCED_REVISION = ("This run tests the review loop: before any final answer, send the Correlator at least one "
                   "revision card with your most important feedback, even if the groups look good; the final answer "
                   "must come from a later lead card. ")


def card_bodies(window_id: str, work: Path, rounds: int, roles: bool = True, force_revision: bool = False) -> dict:
    """Card text per stage. roles=False (D_noroles) overrides the role prompts: the Analyst labels signatures only,
    and the Correlator and Lead are told the table has no address roles."""
    files = (f"the annotated cluster table {work}/annotated_table.txt (one line per cluster; never split a cluster), "
             f"cluster membership in {work}/clusters.json, and the raw alerts in {work}/window.jsonl (one JSON alert "
             f"per line with its message; search it for evidence rather than reading it whole)")
    note = "" if roles else NOROLES_NOTE
    if roles:
        analyst = (f"Window {window_id}. Read the distinct alert rules in {work}/signatures.json and the hosts and IPs in "
                   f"{work}/addresses.json. Label them as your role prompt describes. Write the result to "
                   f"{work}/annotations.json as {{\"signatures\":[...],\"addresses\":[...]}} with every sig and every "
                   f"address exactly once. Then call kanban_complete with a one-line summary.")
    else:
        analyst = (f"Window {window_id}. Read the distinct alert rules in {work}/signatures.json. Label signatures only "
                   f"(technique, tactic, noise) as your role prompt describes; do not label addresses or give address "
                   f"roles. Write the result to {work}/annotations.json as {{\"signatures\":[...],\"addresses\":[]}} "
                   f"with every sig exactly once. Then call kanban_complete with a one-line summary.")
    return {
        "analyst": analyst,
        "correlator": (f"Window {window_id}. {note}Read {files}. Group clusters into candidate campaigns. Write "
                       f"{work}/groups0.json as {{\"groups\":[{{\"group_id\",\"clusters\",\"rationale\"}}],\"background\":[...]}} "
                       f"with every cluster exactly once in a group or in background; every rationale cites real "
                       f"event_ids. Then call kanban_complete."),
        "lead": (f"Window {window_id}. {note}{'Repeat that note in any revision card you create. ' if note else ''}Review the Correlator's groups in {work}/groups0.json against {files}. Write the "
                 f"final answer to {work}/{FINAL} as {{\"groups\":[{{\"group_id\",\"clusters\",\"confidence\","
                 f"\"rationale\"}}],\"background\":[...],\"review_rounds\":N}} with every cluster exactly once in a group "
                 f"or in background; every rationale cites real event_ids. "
                 + (FORCED_REVISION if force_revision and rounds else "")
                 + (f"You may request up to {rounds} revision round(s): create a correlator card with specific "
                    f"feedback (it writes groups<k>.json, k = round number) and a new lead card that depends on it and "
                    f"reviews that file, then complete this card without writing {FINAL}. The final answer must come "
                    f"from a lead card that has read the latest groups file. "
                    if rounds else "Do not request revisions; score confidence on what you were given. ")
                 + "Then call kanban_complete."),
    }


def source_alerts(window_id: str, src: tuple[str, Path] | None = None) -> list[dict]:
    """The window's alerts. `src` = (window id in its root, data root) when `window_id` is only a key, as in
    multi-root learning (`excytin.dev-001`); otherwise the default data root."""
    return read_window(src[0], data_dir=Path(src[1])) if src else read_window(window_id)


def plan_window(board: Board, window_id: str, run_dir: Path, cond: dict, cfg: dict, run_name: str,
                src: tuple[str, Path] | None = None) -> dict:
    alerts = source_alerts(window_id, src)
    work = (run_dir / "work" / window_id).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "window.jsonl").write_text("".join(json.dumps(a) + "\n" for a in alerts))
    clusters.prepare(work, alerts, cfg.get("cluster_gap_s", clusters.GAP_S))
    m, bodies = models_for(cfg, cond), card_bodies(window_id, work, cond.get("rounds", 2), cond.get("roles", True),
                                                   cond.get("force_revision", False))
    ids, prev = {}, []
    for stage in ("analyst", "correlator", "lead"):
        tid = board.create(f"{window_id}: {stage}", bodies[stage], stage, m[stage],
                           f"{run_name}:{window_id}:{stage}", parents=prev, workspace=work)
        ids[stage] = tid
        prev = [tid]
    return ids


def window_tasks(board: Board, window_id: str) -> list[dict]:
    return [t for t in board.tasks() if str(t.get("title", "")).startswith(f"{window_id}:")]


def unblock_stuck(board: Board, window_id: str) -> list[str]:
    """A retried window reuses its cards (idempotency keys), including ones a failed attempt left blocked, e.g. after
    a login loss (2026-12-07: exit 78 'provider rejected this profile's credential'). Unblock them, as Hermes' own
    error says, so the window resumes where it stopped; the Lead's review cards are included."""
    stuck = [t["id"] for t in window_tasks(board, window_id) if t.get("status") == "blocked"]
    if stuck:
        board.cli("unblock", *stuck, "--reason", "retry after a provider/login error", check=False)
    return stuck


def maybe_annotate(board: Board, window_id: str, work: Path, roles: bool = True) -> bool:
    """Once the Analyst card is finished, join its labels onto the cluster table (code, not a model). Runs before
    every dispatch, so the Correlator card cannot start before annotated_table.txt exists."""
    if (work / "annotated_table.txt").exists():
        return False
    done = [t for t in window_tasks(board, window_id)
            if t.get("assignee") == "analyst" and t.get("status") in TERMINAL]
    if not done:
        return False
    clusters.annotate(work, roles)
    return True


QUOTA_ATTEMPTS = 2  # consecutive quota-refused attempts on one card before the window gives up


class QuotaExhausted(RuntimeError):
    """The provider refused calls for quota (e.g. Nous Plus daily usage used up, no credits). Retrying is useless."""


def quota_refused(runs) -> bool:
    """True when a card's last QUOTA_ATTEMPTS attempts all ended rate-limited. Hermes requeues such attempts
    without counting a failure, so without this check a window waits for its full timeout."""
    rs = runs if isinstance(runs, list) else []
    tail = rs[-QUOTA_ATTEMPTS:]
    return len(tail) == QUOTA_ATTEMPTS and all((x or {}).get("outcome") == "rate_limited" for x in tail)


NO_ANSWER_POLLS = 3  # polls in a row with every card finished and no final.json before the window counts as unanswered


def wait_window(board: Board, window_id: str, run_dir: Path, poll=15, timeout=1800, roles: bool = True) -> str:
    """Dispatch ready cards and poll until the window's final.json exists, a card blocks, every card has finished
    without a final.json ("no_answer": the Lead completed its card but never wrote the answer), time runs out, or
    the provider's quota refuses a card twice in a row (raises QuotaExhausted)."""
    work = run_dir / "work" / window_id
    final = work / FINAL
    t0, idle = time.time(), 0
    while time.time() - t0 < timeout:
        maybe_annotate(board, window_id, work, roles)
        board.cli("dispatch", "--max", "3", check=False)
        ts = window_tasks(board, window_id)
        finished = bool(ts) and all(t.get("status") in TERMINAL for t in ts)
        if final.exists() and finished:
            return "done"
        idle = idle + 1 if finished and not final.exists() else 0
        if idle >= NO_ANSWER_POLLS:
            return "no_answer"
        if any(t.get("status") in STOPPED for t in ts):
            return "blocked"
        for t in ts:
            if t.get("status") not in TERMINAL and t.get("status") != "todo" and quota_refused(board.runs(t["id"])):
                raise QuotaExhausted(f"{window_id}: card {t['id']} ({t.get('assignee')}) refused twice for quota; "
                                     "usage window or credits are used up")
        time.sleep(poll)
    return "timeout"


def session_cost(home: Path, profile: str, session_id: str) -> float | None:
    """Hermes' own per-session cost record (profiles/<profile>/state.db, table session_model_usage). The kanban
    run records carry no cost, so this is where a card's spend lives. Actual cost wins when the provider gave
    one; otherwise the estimate. None when the session or its cost is missing."""
    db = Path(home) / "profiles" / profile / "state.db"
    if not db.exists() or not session_id:
        return None
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute("select estimated_cost_usd, actual_cost_usd from session_model_usage "
                           "where session_id = ?", (session_id,)).fetchall()
    finally:
        con.close()
    vals = [a if a else e for e, a in rows if (a or e) is not None]
    return sum(vals) if vals else None


def sessions_cost_between(home: Path, profile: str, start, end) -> float | None:
    """Cost of the kanban sessions of one profile that started inside one attempt's [start, end] (epoch s).
    Used for an attempt whose run record has no worker_session_id. None when the times or sessions are
    missing, so an attempt that cannot be costed still stops the cap check."""
    db = Path(home) / "profiles" / profile / "state.db"
    if not db.exists() or not start or not end:
        return None
    import sqlite3
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sids = [r[0] for r in con.execute("select id from sessions where source = 'kanban' and started_at "
                                          "between ? and ?", (float(start) - 2, float(end)))]
    except sqlite3.Error:
        return None
    finally:
        con.close()
    if not sids:
        return None
    costs = [session_cost(home, profile, sid) for sid in sids]
    return None if any(c is None for c in costs) else sum(costs)


def home_cost(home: Path) -> float:
    """Everything Hermes recorded as spent under one home, over all profiles and sessions (cards, API-server
    turns, background reviews, curator). Used as a before/after difference by the native arms, where Hermes
    starts sessions of its own that no card or turn id points to."""
    import sqlite3
    total = 0.0
    for db in sorted(Path(home).glob("profiles/*/state.db")) + [Path(home) / "state.db"]:
        if not db.exists():
            continue
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = con.execute("select estimated_cost_usd, actual_cost_usd from session_model_usage").fetchall()
        except sqlite3.Error:
            rows = []
        finally:
            con.close()
        total += sum((a if a else e) or 0.0 for e, a in rows)
    return total


def runs_cost(home: Path, runs) -> float | None:
    """Cost of every attempt of one card: board cost fields if Hermes ever adds them, else the worker sessions."""
    u = usage_from_obj(runs).get("cost_usd")
    if u is not None:
        return u
    total, seen = 0.0, False
    for r in runs if isinstance(runs, list) else []:
        sid = ((r or {}).get("metadata") or {}).get("worker_session_id")
        if not sid and (r or {}).get("outcome") == "rate_limited":
            continue  # a 402 quota-wall attempt made no billed call and has no session: it cost nothing
        if not sid:  # e.g. a worker that exited without a terminal kanban call: find its session by time
            c = sessions_cost_between(home, r.get("profile", ""), r.get("started_at"), r.get("ended_at"))
            err = str((r or {}).get("error") or "")
            if c is None and ("rejected this profile's credential" in err or "waiting for auth store lock" in err):
                c = 0.0  # login lost (exit 78) or auth-lock timeout at start: no session, nothing billed (2026-12-07)
        else:
            c = session_cost(home, r.get("profile", ""), sid)
        if c is None:
            return None  # one attempt without a cost makes the card's cost unknown
        total, seen = total + c, True
    return total if seen else None


def snapshot(board: Board, window_id: str, run_dir: Path) -> dict:
    """Save the board's record of the window (the delegation log) and return summary counts and cost."""
    out = run_dir / "board" / window_id
    ts = window_tasks(board, window_id)
    log, cost, missing = [], 0.0, False
    for t in ts:
        tid = t.get("id")
        runs = board.runs(tid)
        write_json(out / f"{tid}.json", {"task": board.show(tid), "runs": runs})
        c = runs_cost(board.home, runs)
        if c is None:
            missing = True
        else:
            cost += c
        log.append({"id": tid, "title": t.get("title"), "assignee": t.get("assignee"), "status": t.get("status"),
                    "attempts": len(runs) if isinstance(runs, list) else None})
    write_json(out / "log.json", log)
    n_corr = sum(1 for e in log if e["assignee"] == "correlator")
    n_lead = sum(1 for e in log if e["assignee"] == "lead")
    return {"log": log, "revisions": max(0, n_corr - 1), "lead_cards": n_lead,
            "cost_usd": None if missing or not ts else cost}


def final_review(work: Path, final_groups: list[dict], n_corr: int, n_lead: int, cl: list[dict]) -> dict:
    """Did a Lead read the last Correlator answer, and how much did the Lead change it? (ACE lost a dev window to a
    last revision no review saw; here every Correlator card should be followed by a Lead card.)"""
    files = sorted(work.glob("groups*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    last = json.loads(files[-1].read_text()).get("groups", []) if files else []
    return {"last_correlator_file": files[-1].name if files else None,
            "last_revision_reviewed": n_lead >= n_corr and n_corr > 0,
            "clusters_moved_by_lead": clusters.moved_clusters(clusters.expand(last, cl)[0], final_groups)
            if files else None}


def coverage(ans: dict, cl: list[dict]) -> dict:
    """Every cluster should be in exactly one group or in background. Clusters in neither are left out of the
    prediction (as before) and counted, so a silently dropped cluster shows up as a repair."""
    ids = {c["id"] for c in cl}
    grouped = {k for g in ans.get("groups", []) for k in g.get("clusters", [])}
    bg = set(ans.get("background") or [])
    return {"background_list_missing": int("background" not in ans),
            "unassigned_clusters": len(ids - grouped - bg),
            "grouped_and_background": len(grouped & bg)}


def collect_window(board: Board, window_id: str, run_dir: Path, cond: dict,
                   src: tuple[str, Path] | None = None) -> dict:
    work = run_dir / "work" / window_id
    final = work / FINAL
    if not final.exists():
        raise FileNotFoundError(f"{window_id}: no {FINAL}; the Lead card did not finish")
    ans = json.loads(final.read_text())
    valid = {a["event_id"] for a in source_alerts(window_id, src)}
    cl = json.loads((work / "clusters.json").read_text())
    cover = coverage(ans, cl)
    expanded, crep = clusters.expand(ans.get("groups", []), cl)
    groups, repairs = clean_groups(expanded, valid)
    repairs.update(crep)
    repairs.update(cover)
    ann_rep = work / "annotation_repairs.json"
    if ann_rep.exists():
        repairs.update(json.loads(ann_rep.read_text()))
    snap = snapshot(board, window_id, run_dir)
    n_corr = sum(1 for e in snap["log"] if e["assignee"] == "correlator")
    answer = {"groups": groups, "review_rounds": snap["revisions"], "claimed_rounds": ans.get("review_rounds"),
              "final_review": final_review(work, expanded, n_corr, snap["lead_cards"], cl),
              "delegations": snap["log"], "repairs": repairs, "mode": "kanban"}
    write_json(work / "answer.json", answer)
    # Always written, shaped like a usage file so hscore and batch.py read it unchanged. cost_usd None makes
    # batch.py stop (the cap cannot be enforced), instead of a missing file silently counting as $0.
    write_json(run_dir / "usage" / f"{window_id}.board.json", {"cost_usd": snap["cost_usd"]})
    write_prediction(run_dir / "predictions" / f"{window_id}.json", window_id, "hermes-kanban", groups, valid)
    return answer


def collect_no_answer(board: Board, window_id: str, run_dir: Path, src: tuple[str, Path] | None = None) -> dict:
    """The team finished without a final answer: score the window as a miss (an empty prediction, F1 0 when the
    window holds attacks) instead of a failure that a re-run would retry until it succeeds. The prediction and
    answer.json carry no_answer: true so the rate can be reported."""
    work = run_dir / "work" / window_id
    valid = {a["event_id"] for a in source_alerts(window_id, src)}
    snap = snapshot(board, window_id, run_dir)
    answer = {"groups": [], "review_rounds": snap["revisions"], "claimed_rounds": None, "no_answer": True,
              "delegations": snap["log"], "repairs": {}, "mode": "kanban"}
    write_json(work / "answer.json", answer)
    write_json(run_dir / "usage" / f"{window_id}.board.json", {"cost_usd": snap["cost_usd"]})
    pred = write_prediction(run_dir / "predictions" / f"{window_id}.json", window_id, "hermes-kanban", [], valid)
    write_json(run_dir / "predictions" / f"{window_id}.json", {**pred, "no_answer": True})
    return answer


def run_window(window_id: str, run_dir: Path, cond: dict, cfg: dict, home: Path, run_name: str,
               src: tuple[str, Path] | None = None, miss_on_no_answer: bool = False) -> dict:
    """plan -> dispatch -> collect for one window. Spends credit; only called from batch.py --execute."""
    board = Board(home, run_name)
    board.init()
    plan_window(board, window_id, run_dir, cond, cfg, run_name, src)
    unblock_stuck(board, window_id)
    status = wait_window(board, window_id, run_dir, roles=cond.get("roles", True))
    if status == "no_answer" and miss_on_no_answer:
        return collect_no_answer(board, window_id, run_dir, src)
    if status != "done":
        snapshot(board, window_id, run_dir)
        raise RuntimeError(f"{window_id}: board ended '{status}' (see {run_dir}/board/{window_id})")
    return collect_window(board, window_id, run_dir, cond, src)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("plan", "collect"))
    ap.add_argument("condition")
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "experiments.json")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--windows")
    ap.add_argument("--home", type=Path, help="Hermes home to use (default: the run's own fresh home)")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    cond = cfg["conditions"][a.condition]
    wins = a.windows.split(",") if a.windows else cfg[cond["windows"]]
    run_name = f"{a.condition}-r{a.repeat}"
    run_dir = HERE / "runs" / run_name
    home = a.home or (run_dir / "home")
    if not home.exists():
        make_fresh_home(home)
        apply_models(home, models_for(cfg, cond))
    board = Board(home, run_name)
    if a.action == "plan":
        board.init()
        for w in wins:
            print(w, plan_window(board, w, run_dir, cond, cfg, run_name))
        print(f"board {board.slug}: cards created, nothing dispatched, no model called.")
    else:
        for w in wins:
            try:
                ans = collect_window(board, w, run_dir, cond)
                print(f"{w}: {len(ans['groups'])} groups, revisions={ans['review_rounds']}")
            except FileNotFoundError as e:
                print(e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
