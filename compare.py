"""Paired comparisons per dataset: H1 (team vs all four rules), H2 (equivalence with the ACE five-role result),
H3 / H4 / H5 (team vs a variant), optionally split by dev/test campaign overlap. Scores with hscore; calls no model.

    # H1: the team (mean over its repeats) against every rule; holds on a dataset if every CI is above 0
    python compare.py --runs runs/H1_main-r1 --split test --windows test_windows \\
        --against runs/b-time-test runs/b-entity-test runs/b-ace1a-test runs/b-ace1b-test

    # H2: equivalence within +-0.05 F1 against ACE condition 4 (3 repeats, read-only), F1 only
    python compare.py --runs runs/H1_main-r1 --split test --windows test_windows --equivalence 0.05 \\
        --against /data/asoc/runs/eval-v1-4-test,/data/asoc/runs/eval-v1-4-test-rep2,/data/asoc/runs/eval-v1-4-test-rep3

    # H5: learned profile vs fresh, split by how many of a window's campaigns were seen in dev
    python compare.py --runs runs/learning-r1 --against runs/H1_main-r1 --split test --by-overlap

A comma inside one --runs / --against entry means repeats of one condition: per window, their mean is used
(as ACE does for its condition 4). A window with no prediction in a run scores F1 0 with a warning, so a crash
can't raise a mean. Datasets are never pooled for a decision; the pooled line is secondary.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import hscore
from common import DATA_DIR, HERE

N_BOOT = 10000
SEED = 20261027
CFG_PATH = HERE / "configs" / "experiments.json"


def load_condition(spec: str, split: str, metric: str, data_dir: Path = DATA_DIR) -> dict:
    """spec = one run dir, or several separated by commas (repeats). Returns name, per-window scores per repeat."""
    dirs = [Path(p) for p in spec.split(",") if p]
    reps = [hscore.score_run(d, split, data_dir)["per_window"] for d in dirs]
    return {"name": dirs[0].name + (f" (mean of {len(dirs)})" if len(dirs) > 1 else ""), "reps": reps,
            "dirs": [str(d) for d in dirs]}


def window_value(cond: dict, w: str, metric: str, warnings: list) -> float | None:
    vals = []
    for d, rep in zip(cond["dirs"], cond["reps"]):
        r = rep.get(w)
        if r is None:
            if metric == "f1":
                warnings.append(f"{Path(d).name}: no prediction for {w}; scored F1 0")
                vals.append(0.0)
            continue
        if r[metric] is not None:
            vals.append(r[metric])
    return sum(vals) / len(vals) if vals else None


def resolve_windows(arg: str | None, cfg: dict, conds: list[dict]) -> list[str]:
    if arg:
        return list(cfg[arg]) if arg in cfg else arg.split(",")
    return sorted(set().union(*(set(r) for c in conds for r in c["reps"])))


def overlap_map(cfg: dict) -> dict[str, str]:
    p = HERE / cfg.get("overlap_file", {}).get("path", "configs/test_dev_overlap.csv")
    return {r["window_id"]: r["overlap"] for r in csv.DictReader(p.open())} if p.exists() else {}


def paired(a: dict, b: dict, wins: list[str], metric: str, warnings: list) -> dict:
    rows = [(w, window_value(a, w, metric, warnings), window_value(b, w, metric, warnings)) for w in wins]
    rows = [(w, x, y) for w, x, y in rows if x is not None and y is not None]
    diffs = [x - y for _, x, y in rows]
    lo, hi = hscore.boot_ci(diffs, N_BOOT, SEED) if len(diffs) > 1 else (None, None)
    return {"n": len(rows), "a": hscore.mean([x for _, x, _ in rows]), "b": hscore.mean([y for _, _, y in rows]),
            "diff": hscore.mean(diffs), "ci": [lo, hi]}


def verdict(cmps: list[dict], equivalence: float | None) -> str:
    if any(c["ci"][0] is None for c in cmps):
        return "too few windows"
    if equivalence is not None:
        ok = all(-equivalence <= c["ci"][0] and c["ci"][1] <= equivalence for c in cmps)
        return f"equivalent within +-{equivalence}" if ok else f"not shown equivalent within +-{equivalence}"
    if all(c["ci"][0] > 0 for c in cmps):
        return "above every comparison"
    return "not above every comparison"


def run(runs: list[str], against: list[str], split: str, windows: str | None, metric: str,
        equivalence: float | None, by_overlap: bool, data_dir: Path = DATA_DIR) -> dict:
    cfg = json.loads(CFG_PATH.read_text())
    a_list = [load_condition(s, split, metric, data_dir) for s in runs]
    b_list = [load_condition(s, split, metric, data_dir) for s in against]
    wins = resolve_windows(windows, cfg, a_list)
    ds_of = {w: hscore.dataset_of(data_dir / "windows" / split / f"{w}.jsonl") for w in wins}
    ov = overlap_map(cfg) if by_overlap else {}
    strata = [("pooled (secondary)", wins)] + [(d, [w for w in wins if ds_of[w] == d]) for d in sorted(set(ds_of.values()))]
    if by_overlap:
        for d in sorted(set(ds_of.values())) + [None]:
            for o in ("none", "some", "all"):
                ws = [w for w in wins if ov.get(w) == o and (d is None or ds_of[w] == d)]
                if ws:
                    strata.append((f"{d or 'pooled'} / overlap {o}", ws))
    warnings: list[str] = []
    out = {"metric": metric, "split": split, "n_windows": len(wins), "rows": []}
    for a in a_list:
        for label, ws in strata:
            cmps = []
            for b in b_list:
                c = paired(a, b, ws, metric, warnings)
                c.update({"stratum": label, "run": a["name"], "against": b["name"]})
                cmps.append(c)
            out["rows"] += cmps
            out.setdefault("verdicts", []).append({"run": a["name"], "stratum": label,
                                                   "verdict": verdict(cmps, equivalence)})
    out["warnings"] = sorted(set(warnings))
    return out


def fmt(x):
    return "-" if x is None else f"{x:+.3f}"


def to_markdown(r: dict) -> str:
    lines = [f"Metric {r['metric']}, split {r['split']}, {r['n_windows']} windows; paired bootstrap {N_BOOT} "
             f"resamples, seed {SEED}. Datasets decide; pooled is secondary.", "",
             "| Run | Stratum | vs. | Windows | Run mean | Other mean | Mean diff | 95% CI |",
             "|---|---|---|---|---|---|---|---|"]
    for c in r["rows"]:
        lines.append(f"| {c['run']} | {c['stratum']} | {c['against']} | {c['n']} | {fmt(c['a'])[1:]} | "
                     f"{fmt(c['b'])[1:]} | {fmt(c['diff'])} | [{fmt(c['ci'][0])}, {fmt(c['ci'][1])}] |")
    lines += ["", "| Run | Stratum | Verdict |", "|---|---|---|"]
    lines += [f"| {v['run']} | {v['stratum']} | {v['verdict']} |" for v in r["verdicts"]]
    if r["warnings"]:
        lines += ["", "Warnings:"] + [f"- {w}" for w in r["warnings"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--against", nargs="+", required=True)
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--windows", help="a window list name from the config (e.g. test_windows) or a comma list")
    ap.add_argument("--metric", default="f1", choices=["precision", "recall", "f1", "purity", "fcr", "recovery"])
    ap.add_argument("--equivalence", type=float, help="margin: verdict is equivalence (H2) instead of superiority")
    ap.add_argument("--by-overlap", action="store_true", help="also split by dev/test campaign overlap (H5)")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    r = run(a.runs, a.against, a.split, a.windows, a.metric, a.equivalence, a.by_overlap)
    md = to_markdown(r)
    print(md)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
