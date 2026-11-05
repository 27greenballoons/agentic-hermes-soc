"""Rule baselines for the Hermes SOC exercise (H1 compares against both).

    python baselines.py --kind time   --param 600 --split dev --run-id b-time-dev
    python baselines.py --kind entity --param 300 --entities src_ip,dst_ip,user --split dev --run-id b-ent-dev
    python baselines.py --kind time|entity --split dev --sweep      # tune on dev only, prints mean F1
    python baselines.py --preset ace_1a --split test --run-id b-ace1a-test   # ACE's rules, ACE's frozen settings
    python baselines.py --preset ace_1b --split test --run-id b-ace1b-test --check-against /data/asoc/runs/1b-test

time    fixed buckets of `param` seconds from the window start; one group per bucket.
gap     ACE's 1a: sorted by time, an alert joins the previous one's group if the gap to it is <= `param`
        (so a steady trickle chains into one long group).
entity  two alerts are linked if they share a value of an entity field and are at most `param` seconds
        apart (chained through the previous alert that carried that value); groups are connected components.
        ACE's 1b is this rule with the host field included and a per-dataset gap.
Groups of one alert are not emitted (those events stay unassigned). Confidence is a constant 0.5.

H1 compares the team against all four (my two, tuned on mixed dev, and ACE's two, with the settings ACE tuned on
the same dev windows). The ACE rules are my own code; --check-against confirms they reproduce ACE's saved
predictions exactly, read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import hscore
from common import DATA_DIR, HERE, read_window, write_json, write_prediction

IGNORED = {None, "", "0.0.0.0", "127.0.0.1", "::1", "-"}
DEFAULT_ENTITIES = ("src_ip", "dst_ip", "user")
GRID = {"time": [600, 1800, 3600, 7200, 14400, 28800], "entity": [1800, 3600, 7200, 14400, 43200, 86400]}
CFG_PATH = HERE / "configs" / "experiments.json"


def epoch(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def time_groups(alerts: list[dict], bucket_s: float) -> list[list[str]]:
    rows = sorted((epoch(a["ts"]), a["event_id"]) for a in alerts)
    if not rows:
        return []
    t0 = rows[0][0]
    buckets: dict[int, list[str]] = {}
    for t, eid in rows:
        buckets.setdefault(int((t - t0) // bucket_s), []).append(eid)
    return list(buckets.values())


NULL_ONLY = {None, ""}


def entity_groups(alerts: list[dict], dt_s: float, entities=DEFAULT_ENTITIES, ignored=IGNORED) -> list[list[str]]:
    parent = {a["event_id"]: a["event_id"] for a in alerts}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    last: dict[tuple, tuple[float, str]] = {}
    for a in sorted(alerts, key=lambda a: epoch(a["ts"])):
        t = epoch(a["ts"])
        for field in entities:
            v = a.get(field)
            if v in ignored:
                continue
            key = (field, v)
            if key in last and t - last[key][0] <= dt_s:
                parent[find(a["event_id"])] = find(last[key][1])
            last[key] = (t, a["event_id"])
    comps: dict[str, list[str]] = {}
    for a in alerts:
        comps.setdefault(find(a["event_id"]), []).append(a["event_id"])
    return list(comps.values())


def gap_groups(alerts: list[dict], gap_s: float) -> list[list[str]]:
    rows = sorted((epoch(a["ts"]), a["event_id"]) for a in alerts)
    out, prev = [], None
    for t, eid in rows:
        if prev is None or t - prev > gap_s:
            out.append([])
        out[-1].append(eid)
        prev = t
    return out


def predict(alerts, kind, param, entities=DEFAULT_ENTITIES, ignored=IGNORED) -> list[dict]:
    if kind == "time":
        raw = time_groups(alerts, param)
    elif kind == "gap":
        raw = gap_groups(alerts, param)
    else:
        raw = entity_groups(alerts, param, entities, ignored)
    return [{"group_id": f"g{i + 1}", "event_ids": g, "confidence": 0.5}
            for i, g in enumerate(g for g in raw if len(g) > 1)]


def windows(split: str) -> list[str]:
    return sorted(p.stem for p in (DATA_DIR / "windows" / split).glob("*.jsonl"))


def run(kind, param, split, run_id, entities=DEFAULT_ENTITIES, param_by_dataset=None, name=None,
        ignored=IGNORED) -> Path:
    """param_by_dataset ({"ait-ads": s, "stealthcup": s}) overrides param per dataset (read from the detectors)."""
    out = HERE / "runs" / run_id
    for w in windows(split):
        alerts = read_window(w)
        p = param_by_dataset[hscore.dataset_of(DATA_DIR / "windows" / split / f"{w}.jsonl")] if param_by_dataset else param
        write_prediction(out / "predictions" / f"{w}.json", w, name or f"baseline-{kind}",
                         predict(alerts, kind, p, entities, ignored), {a["event_id"] for a in alerts})
    write_json(out / "run.json", {"condition": name or f"baseline-{kind}", "run_id": run_id, "split": split,
                                  "params": {"kind": kind, "param_s": param, "param_by_dataset": param_by_dataset,
                                             "entities": list(entities),
                                             "ignored": sorted(map(str, ignored))}, "cost_usd": 0.0})
    return out


def partition(groups: list[dict]) -> set[frozenset]:
    return {frozenset(g["event_ids"]) for g in groups if len(g["event_ids"]) > 1}


def check_against(mine: Path, theirs: Path) -> tuple[int, int, list[str]]:
    """Window by window, is my partition (groups of 2+) identical to the other run's? Read-only on `theirs`."""
    same, total, diff = 0, 0, []
    for p in sorted((mine / "predictions").glob("*.json")):
        q = theirs / "predictions" / p.name
        if not q.exists():
            continue
        total += 1
        if partition(json.loads(p.read_text())["groups"]) == partition(json.loads(q.read_text())["groups"]):
            same += 1
        else:
            diff.append(p.stem)
    return same, total, diff


def sweep(kind, entities=DEFAULT_ENTITIES) -> None:
    rows = []
    for param in GRID[kind]:
        f1s = []
        for w in windows("dev"):
            alerts = read_window(w)
            ids = [a["event_id"] for a in alerts]
            labels = json.loads((DATA_DIR / "truth" / "dev" / f"{w}.json").read_text())["labels"]
            r = hscore.score_window({"window_id": w, "groups": predict(alerts, kind, param, entities)}, ids, labels)
            f1s.append(r["f1"] if r["f1"] is not None else 0.0)
        rows.append((param, sum(f1s) / len(f1s)))
    print(f"{kind} baseline, dev mean F1 by parameter (seconds)")
    for p, f in rows:
        print(f"  {p:>6}  {f:.3f}")
    best = max(rows, key=lambda r: r[1])
    print(f"best: {best[0]}s (F1 {best[1]:.3f}). Fix this value before touching the test split.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", choices=("time", "gap", "entity"))
    ap.add_argument("--preset", help="a named entry under baselines in the config (e.g. ace_1a, ace_1b)")
    ap.add_argument("--check-against", type=Path, help="another run dir to compare partitions with, read-only")
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--param", type=float)
    ap.add_argument("--entities", default=",".join(DEFAULT_ENTITIES))
    ap.add_argument("--run-id")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args(argv)
    ents = tuple(a.entities.split(","))
    if a.preset:
        b = json.loads(CFG_PATH.read_text())["baselines"][a.preset]
        if not a.run_id:
            raise SystemExit("--run-id is required")
        out = run(b["kind"], b.get("param_s"), a.split, a.run_id, tuple(b.get("entities", DEFAULT_ENTITIES)),
                  b.get("param_by_dataset"), f"baseline-{a.preset}",
                  NULL_ONLY if b.get("ignore") == "null_only" else IGNORED)
        print(out)
        if a.check_against:
            same, total, diff = check_against(out, a.check_against)
            print(f"identical partitions: {same}/{total} windows" + (f"; differ: {', '.join(diff)}" if diff else ""))
        return 0
    if not a.kind:
        raise SystemExit("--kind or --preset is required")
    if a.sweep:
        if a.split != "dev":
            raise SystemExit("sweeps use truth labels and are only allowed on the dev split")
        sweep(a.kind, ents)
        return 0
    if a.param is None or not a.run_id:
        raise SystemExit("--param and --run-id are required (or use --sweep)")
    print(run(a.kind, a.param, a.split, a.run_id, ents))
    return 0


if __name__ == "__main__":
    sys.exit(main())
