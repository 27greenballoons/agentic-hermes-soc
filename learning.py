"""H5, the learning arm: does a team that learned from analyst feedback on dev do better on test?

Hermes can keep memory and write its own skills; a hand-built pipeline can't. This arm turns that on for a
training pass over the dev windows, freezes what the team learned, then runs the test windows from the frozen
copy with no feedback, so the measured run is as controlled as H1_main.

    python learning.py train  [--repeat N] [--execute --cap-usd 8]   # runs/learning-train-rN: dev windows in order,
                                                                   # memory + skills on, feedback after each
    python learning.py freeze [--repeat N]               # -> runs/learning-rN/home: writes off, leak scan, FROZEN.json
    python batch.py learning --execute --cap-usd ...     # test windows from the frozen home (refuses without FROZEN.json)
    python learning.py check                             # after the test run: memory and skills unchanged?

Feedback is what a senior analyst would give after scoring a window against its labels (dev labels are allowed
here; this is the training step): the scores, which groups mixed campaigns, which campaigns were split or left in
background, and a file mapping each cluster to its true campaign so the agent can study the raw alerts. The
feedback card asks for lessons that would hold on a different network; it never states a lesson. Nothing here
encodes knowledge about a dataset: what the team saves is its own.

Controls: the training home starts with no bundled skills (`.no-bundled-skills`, so every skill in it was written
by the team), the memory and skill nudges and the curator are off (writes happen only on feedback turns, in the
open), and the test home has the memory tool removed. A leak scan refuses to freeze if a memory or skill contains
an identifier that occurs only in test windows (event id, window id, host, IP, user).

Where the feedback runs: a window's work runs on the kanban board as in every condition, but its feedback turns do
not. Kanban workers are `hermes chat -q` single-query sessions, and Hermes hides `skill_manage` there, so a feedback
card could save memory but never a skill. Each feedback turn is a Hermes API-server session instead (api_gateway.py:
a gateway for the training home only, on 127.0.0.1, up only for that window's feedback), with files, memory and
skills. Every turn records from its own session whether skill_manage was offered and which tools it called
(work/<window>/feedback_<role>.json); training stops if skill_manage was not offered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

import api_gateway as ag
import batch
import hscore
import kanban_runner as kr
from common import DATA_DIR, HERE, HERMES_PROFILES, apply_models, make_fresh_home, read_window, write_json

CONDITION = "learning"
EXT_ROOT = Path("/data/ext_datasets")


def train_dir(condition: str, repeat: int) -> Path:
    return HERE / "runs" / f"{condition}-train-r{repeat}"


def training_set(cfg: dict, cond: dict) -> list[tuple[str, tuple[str, Path] | None]]:
    """Ordered (key, source) pairs to train on. Default: the original dev windows (key = window id, source None).
    `train_set` adds external roots' dev windows (key `<root>.<window>`; never their test windows), and
    `passes: N` repeats the whole set N times (keys `<key>.pN`)."""
    spec = cond.get("train_set")
    base = []
    if not spec:
        base = [(w, None) for w in cfg[cond.get("train_windows", "dev_windows")]]
    for item in spec or []:
        if item["root"] == "default":
            base += [(w, None) for w in cfg["dev_windows"]]
        else:
            d = EXT_ROOT / item["root"]
            base += [(f"{item['root']}.{p.stem}", (p.stem, d)) for p in sorted((d / "windows" / "dev").glob("*.jsonl"))]
    out = list(base)
    for n in range(2, cond.get("passes", 1) + 1):
        out += [(f"{k}.p{n}", src or (k, DATA_DIR)) for k, src in base]
    return out
LEARNERS = ("correlator", "lead")  # the roles whose output is scored; the Analyst's labels are not scored directly
ESSENTIAL_SKILLS = {"hermes-agent"}


# --- homes -------------------------------------------------------------------------------------------------

def _profile_cfg(home: Path, profile: str) -> Path:
    return home / "profiles" / profile / "config.yaml"


def set_learning(home: Path, on: bool) -> None:
    """Training: memory + skills tools on, nudges and curator off. Frozen: memory injected but the memory tool
    removed; skills stay readable (skill_manage shares the toolset, so `check` verifies nothing changed)."""
    for p in HERMES_PROFILES:
        path = _profile_cfg(home, p)
        cfg = yaml.safe_load(path.read_text()) or {}
        mem = cfg.setdefault("memory", {})
        mem.update({"memory_enabled": True, "user_profile_enabled": False, "nudge_interval": 0})
        cfg.setdefault("skills", {})["creation_nudge_interval"] = 0
        cfg.setdefault("curator", {})["enabled"] = False
        tools = cfg.setdefault("platform_toolsets", {}).setdefault("cli", [])
        for t in ("memory", "skills"):
            if t not in tools:
                tools.append(t)
        if not on:
            tools.remove("memory")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        (home / "profiles" / p / ".no-bundled-skills").touch()
    ag.configure(home) if on else ag.unconfigure(home)


def make_train_home(home: Path, cfg: dict, cond: dict) -> None:
    make_fresh_home(home)
    apply_models(home, {**cfg["models"], **cond.get("models_override", {})})
    set_learning(home, on=True)


def learned(home: Path) -> dict:
    """What the team wrote: memory files and non-essential skills, each with a hash and its text."""
    out = {}
    for p in HERMES_PROFILES:
        base = home / "profiles" / p
        for f in sorted((base / "memories").glob("*.md")):
            out[f"{p}/memories/{f.name}"] = f.read_text(errors="replace")
        for md in sorted((base / "skills").rglob("SKILL.md")):
            if md.parent.name in ESSENTIAL_SKILLS or ".archive" in md.parts:
                continue
            text = "\n".join(x.read_text(errors="replace") for x in sorted(md.parent.rglob("*")) if x.is_file())
            out[f"{p}/skills/{md.parent.relative_to(base / 'skills')}"] = text
    return out


def digest(items: dict) -> dict:
    return {k: hashlib.sha256(v.encode()).hexdigest()[:16] for k, v in items.items()}


# --- feedback ----------------------------------------------------------------------------------------------

def cluster_truth(cl: list[dict], labels: dict) -> dict[str, str]:
    """Each cluster's majority true campaign (or background) on a dev window."""
    out = {}
    for c in cl:
        votes = Counter(labels.get(e, "background") for e in c["event_ids"])
        out[c["id"]] = votes.most_common(1)[0][0]
    return out


def feedback(window_id: str, work: Path, split: str = "dev", src: tuple[str, Path] | None = None) -> tuple[str, dict]:
    """Scored review of the team's final answer, as text for the feedback card plus the data behind it.
    `window_id` is the run's key; `src` = (window id, data root) when the window comes from another root."""
    wid, root = (src[0], Path(src[1])) if src else (window_id, DATA_DIR)
    ids = hscore.load_jsonl_ids(root / "windows" / split / f"{wid}.jsonl")
    labels = json.loads((root / "truth" / split / f"{wid}.json").read_text())["labels"]
    cl = json.loads((work / "clusters.json").read_text())
    truth = cluster_truth(cl, labels)
    names = {c: chr(ord("A") + i) for i, c in enumerate(sorted({v for v in truth.values() if v != "background"}))}
    named = {k: names.get(v, "background") for k, v in truth.items()}
    pred = json.loads((work.parent.parent / "predictions" / f"{window_id}.json").read_text())
    sc = hscore.score_window(pred, ids, labels)
    final = json.loads((work / kr.FINAL).read_text())
    lines = [f"Analyst review of window {window_id} (scored against the labels).",
             f"Pairwise F1 {sc['f1']:.2f} (precision {sc['precision']:.2f}, recall {sc['recall']:.2f}); "
             f"false correlation rate {sc['fcr']:.2f}; {sc['n_campaigns']} true campaigns, {sc['n_groups']} groups.",
             "Your groups:"]
    placed = set()
    for g in final.get("groups", []):
        ks = [k for k in g.get("clusters", []) if k in truth]
        placed.update(ks)
        mix = Counter(named[k] for k in ks)
        lines.append(f"- {g.get('group_id')}: {len(ks)} clusters, true campaigns " +
                     ", ".join(f"{n} x{c}" for n, c in mix.most_common()))
    lines.append("True campaigns:")
    for c, n in sorted(names.items(), key=lambda x: x[1]):
        mine = [k for k, v in truth.items() if v == c]
        where = Counter(next((g.get("group_id") for g in final.get("groups", []) if k in g.get("clusters", [])),
                             "background/unassigned") for k in mine)
        lines.append(f"- {n}: {len(mine)} clusters, placed in " + ", ".join(f"{w} x{x}" for w, x in where.most_common()))
    bg_grouped = sum(1 for k in placed if named[k] == "background")
    lines.append(f"Background clusters put into a group: {bg_grouped}.")
    write_json(work / "feedback_truth.json", {"cluster_campaign": named,
                                              "note": "dev labels, for the learning arm's training step only"})
    data = {"window_id": window_id, "f1": sc["f1"], "precision": sc["precision"], "recall": sc["recall"],
            "fcr": sc["fcr"], "n_campaigns": sc["n_campaigns"], "n_groups": sc["n_groups"]}
    return "\n".join(lines), data


def feedback_body(window_id: str, work: Path, review: str, role: str) -> str:
    what = "grouping" if role == "correlator" else "review and final answer"
    return (f"{review}\n\nThe cluster-to-campaign map is in {work}/feedback_truth.json; your files for this window are "
            f"in {work} (annotated_table.txt, clusters.json, window.jsonl, groups*.json, {kr.FINAL}). Study where your "
            f"{what} went wrong or right and what in the evidence would have shown it. Then save what you learned with "
            f"the memory tool, or as a skill if it is a reusable procedure. Save only lessons that would hold on a "
            f"different network with different hosts, addresses, rules and campaigns: no window ids, event ids, cluster "
            f"ids, hostnames, IP addresses or user names. Merge with and correct what you already saved rather than "
            f"appending; keep memory short. If nothing general follows from this window, save nothing. Then reply "
            f"with a one-line summary of what you saved.")


def run_feedback(home: Path, window_id: str, work: Path, run_name: str, src: tuple[str, Path] | None = None,
                 timeout=1200, gateway=ag.Gateway) -> dict:
    """The feedback turns of one window, one per learner, in parallel, each in its own API-server session (see the
    module docstring for why not on the board). Writes feedback_<role>.json and the window's feedback usage file."""
    from concurrent.futures import ThreadPoolExecutor
    review, data = feedback(window_id, work, src=src)
    (work / "feedback.txt").write_text(review + "\n")
    run_dir = work.parent.parent
    with gateway(home, run_dir / "gateway.log", cwd=work) as gw:
        with ThreadPoolExecutor(len(LEARNERS)) as ex:
            futs = {r: ex.submit(gw.turn, r, feedback_body(window_id, work, review, r),
                                 f"{run_name}:{window_id}:feedback:{r}", timeout) for r in LEARNERS}
            turns = {r: f.result() for r, f in futs.items()}
    cost, missing, quota, no_skill = 0.0, False, [], []
    for r, t in turns.items():
        c = kr.session_cost(home, r, t["session_id"])
        info = ag.session_info(home, r, t["session_id"])
        t.update(cost_usd=c, **info)
        write_json(work / f"feedback_{r}.json", t)
        if not c and ag.QUOTA_TEXT.search(t.get("reply") or ""):
            quota.append(r)  # refused before anything was billed: $0
        elif c is None:
            missing = True
        else:
            cost += c
        if not info.get("skill_manage_offered"):
            no_skill.append(r)
    if quota:  # a refusal for reply: no .feedback.json, so a re-run repeats this feedback; what the other role
        # spent still counts toward the cap, under a name the resume check ignores
        write_json(run_dir / "usage" / f"{window_id}.feedback-refused-{int(time.time())}.json",
                   {"cost_usd": None if missing else cost})
        raise kr.QuotaExhausted(f"{window_id}: feedback turn refused for quota ({', '.join(quota)})")
    write_json(run_dir / "usage" / f"{window_id}.feedback.json", {"cost_usd": None if missing else cost})
    if no_skill:
        raise RuntimeError(f"{window_id}: skill_manage was not offered to {no_skill} in the feedback session; "
                           f"training cannot write skills (see work/{window_id}/feedback_*.json)")
    data["feedback_tools"] = {r: t.get("tools_called") for r, t in turns.items()}
    return data


# --- leak scan ---------------------------------------------------------------------------------------------

def identifiers(pairs: list[tuple[str, Path]], split: str) -> set[str]:
    """Every window id, event id, host, IP and user of the given (window, data root) pairs."""
    out = set()
    for w, root in pairs:
        out.add(w)
        for a in read_window(w, split, data_dir=Path(root)):
            out.add(a["event_id"])
            out.update(str(a[f]) for f in ("host", "src_ip", "dst_ip", "user") if a.get(f) not in (None, ""))
    return out


def test_pairs(cfg: dict) -> list[tuple[str, Path]]:
    """Every test window anywhere: the original test_all plus every external root's test split."""
    out = [(w, DATA_DIR) for w in cfg["test_all"]]
    for d in sorted(EXT_ROOT.glob("*/windows/test")):
        out += [(p.stem, d.parent.parent) for p in sorted(d.glob("*.jsonl"))]
    return out


def leak_scan(items: dict, cfg: dict, cond: dict | None = None) -> dict:
    """Identifiers that occur only in test windows (any root) are a leak: refuse to freeze. Identifiers of the
    training windows are reported: the feedback card asks for general lessons, so window-specific content is a
    finding about how the team learns, not a block."""
    train = [(src[0], src[1]) if src else (k, DATA_DIR) for k, src in training_set(cfg, cond or {})]
    seen = identifiers(sorted(set(train)), "dev")
    test_only = identifiers(test_pairs(cfg), "test") - seen
    tok = lambda text: set(re.findall(r"[A-Za-z0-9_.:\-]{3,}", text))
    leaks, dev_specific = defaultdict(list), defaultdict(list)
    for k, text in items.items():
        t = tok(text)
        leaks[k] = sorted(t & test_only)
        dev_specific[k] = sorted(t & seen)
    return {"test_only_hits": {k: v for k, v in leaks.items() if v},
            "dev_identifier_hits": {k: v for k, v in dev_specific.items() if v}}


# --- commands ----------------------------------------------------------------------------------------------

def train(a, cfg, cond) -> int:
    TRAIN_DIR = train_dir(a.condition, a.repeat)
    home = TRAIN_DIR / "home"
    wins = training_set(cfg, cond)
    todo = [(k, src) for k, src in wins if not (TRAIN_DIR / "usage" / f"{k}.feedback.json").exists()]
    roots = sorted({str(src[1]) if src else str(DATA_DIR) for _, src in wins})
    print(f"{a.condition} train: {len(wins)} training windows in order from {len(roots)} root(s), "
          f"{len(wins) - len(todo)} done -> {TRAIN_DIR}")
    if not a.execute:
        print("dry run: nothing called. Add --execute and --cap-usd.")
        return 0
    version = batch.check_version(cfg, a.config, True)
    if not home.exists():
        make_train_home(home, cfg, cond)
    write_json(TRAIN_DIR / "run.json", {"condition": "hermes-learning-train", "run_id": TRAIN_DIR.name,
                                        "experiment": a.condition, "hermes_version": version,
                                        "training_set": [[k, list(map(str, src)) if src else None] for k, src in wins], "models": cfg["models"],
                                        "soul_sha256": batch.soul_hashes(home),
                                        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log = []
    for w, src in todo:
        spent, complete = batch.run_cost(TRAIN_DIR)
        if not complete:
            print("a window reported no cost; stopping (cap cannot be enforced)")
            return 4
        if spent >= a.cap_usd:
            print(f"cap reached: ${spent:.2f}; stopping. Re-run to resume.")
            return 2
        t0 = time.time()
        try:
            if not (TRAIN_DIR / "predictions" / f"{w}.json").exists():
                kr.run_window(w, TRAIN_DIR, cond, cfg, home, TRAIN_DIR.name, src)
            d = run_feedback(home, w, TRAIN_DIR / "work" / w, TRAIN_DIR.name, src=src)
        except kr.QuotaExhausted as e:
            print(f"{w}: STOPPED, provider quota: {e}. Re-run to resume.")
            return 5
        d["learned"] = digest(learned(home))
        log.append(d)
        with (TRAIN_DIR / "training_log.jsonl").open("a") as f:
            f.write(json.dumps(d) + "\n")
        print(f"{w}: F1 {d['f1']:.3f}, fcr {d['fcr']:.2f}, {time.time() - t0:.0f}s, learned items {len(d['learned'])}")
    spent, _ = batch.run_cost(TRAIN_DIR)
    print(f"done. spent ${spent:.2f}")
    return 0


def freeze(a, cfg, cond) -> int:
    TRAIN_DIR = train_dir(a.condition, a.repeat)
    src = TRAIN_DIR / "home"
    dst = batch.run_dir_for(a.condition, a.repeat) / "home"
    if not (TRAIN_DIR / "usage" / f"{training_set(cfg, cond)[-1][0]}.feedback.json").exists():
        raise SystemExit("training is not finished")
    items = learned(src)
    scan = leak_scan(items, cfg, cond)
    if scan["test_only_hits"]:
        write_json(TRAIN_DIR / "leak_scan.json", scan)
        raise SystemExit(f"leak: test-only identifiers in {list(scan['test_only_hits'])}; see leak_scan.json")
    if (dst / "FROZEN.json").exists():  # resumed stage: same training, already frozen
        if json.loads((dst / "FROZEN.json").read_text())["learned_sha"] == digest(items):
            print(f"already frozen -> {dst}")
            return 0
        raise SystemExit(f"{dst} was frozen from different learning; remove it on purpose to re-freeze")
    if dst.exists():
        raise SystemExit(f"{dst} exists without FROZEN.json; remove it on purpose to re-freeze")
    # the feedback gateway's runtime files (socket, locks, keys, its stored feedback conversations) stay behind
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(
        "kanban*", "sessions", "logs", ".env", "gateway*", "*.sock", "response_store.db", "runs_idempotency.db"))
    set_learning(dst, on=False)
    frozen = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": str(src),
              "learned_sha": digest(items), "leak_scan": scan, "soul_sha256": batch.soul_hashes(dst),
              "n_skills": sum("/skills/" in k for k in items), "n_memories": sum("/memories/" in k for k in items)}
    write_json(dst / "FROZEN.json", frozen)
    (TRAIN_DIR / "learned_snapshot.md").write_text(
        "".join(f"## {k}\n\n{v}\n\n" for k, v in items.items()) or "(nothing learned)\n")
    print(f"frozen -> {dst}: {frozen['n_skills']} skills, {frozen['n_memories']} memory files; dev identifiers in "
          f"{len(scan['dev_identifier_hits'])} of them")
    if not frozen["n_skills"]:
        print("note: the team wrote no skills, so this H5 run tests memory only (skill_manage was offered in "
              "training; see work/*/feedback_*.json for what each turn did)")
    return 0


def check(a, cfg, cond) -> int:
    home = batch.run_dir_for(a.condition, a.repeat) / "home"
    frozen = json.loads((home / "FROZEN.json").read_text())
    now = digest(learned(home))
    changed = sorted(k for k in set(now) | set(frozen["learned_sha"]) if now.get(k) != frozen["learned_sha"].get(k))
    print("unchanged" if not changed else f"CHANGED during the test run: {changed}")
    return 1 if changed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("train", "freeze", "check"))
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "experiments.json")
    ap.add_argument("--condition", default=CONDITION, help="a learning condition (learning, learning_broad, ...)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=8.0)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    cond = cfg["conditions"][a.condition]
    if not cond.get("learning"):
        raise SystemExit(f"{a.condition} is not a learning condition")
    return {"train": train, "freeze": freeze, "check": check}[a.action](a, cfg, cond)


if __name__ == "__main__":
    sys.exit(main())
