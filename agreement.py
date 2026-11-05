"""Cross-run agreement as a confidence signal (H6 extension). Uses the variance runs (same windows, 3 repeats);
no extra model calls.

    python agreement.py runs/variance-r1 runs/variance-r2 runs/variance-r3 --split test [--md out.md]

For every predicted group of 2+ events in one repeat, agreement = mean over the other repeats of the best
Jaccard overlap between that group and any group of that repeat (1 = the same group appears every time).
Each group is also scored as correct or not (hscore's rule: purity >= 0.8 with a campaign majority). Then, for the
Lead's confidence, for agreement, and for their mean:
    ECE (hscore bins), Brier, AUROC (does a higher value mean more likely correct? 0.5 = no signal),
    and the deferral view: purity of the groups kept when groups below a threshold go to an analyst.
Why: ACE's evidence score didn't discriminate (cohesion 1.0 for every group) and its StealthCup calibration was
no better than a constant; repeat agreement is a candidate that needs no model to judge itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import hscore
from common import DATA_DIR


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """Probability that a random correct group scores above a random wrong one (ties count half)."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def groups_of(run: Path, w: str) -> list[dict]:
    p = run / "predictions" / f"{w}.json"
    return json.loads(p.read_text())["groups"] if p.exists() else []


def collect(runs: list[Path], split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    wins = sorted(set.intersection(*({p.stem for p in (r / "predictions").glob("*.json")} for r in runs)))
    rows = []
    for w in wins:
        ids = hscore.load_jsonl_ids(data_dir / "windows" / split / f"{w}.jsonl")
        labels = json.loads((data_dir / "truth" / split / f"{w}.json").read_text())["labels"]
        ds = hscore.dataset_of(data_dir / "windows" / split / f"{w}.jsonl")
        preds = {r: groups_of(r, w) for r in runs}
        for r in runs:
            pred = {"window_id": w, "groups": preds[r]}
            stats = {g["group_id"]: g for g in hscore.score_window(pred, ids, labels)["groups"]}
            for g in preds[r]:
                if len(g["event_ids"]) < 2:
                    continue
                s = set(g["event_ids"])
                others = [max((jaccard(s, set(h["event_ids"])) for h in preds[o]), default=0.0)
                          for o in runs if o != r]
                agr = sum(others) / len(others)
                st = stats[g["group_id"]]
                rows.append({"run": r.name, "window": w, "dataset": ds, "group_id": g["group_id"], "n": st["n"],
                             "purity": st["purity"], "correct": st["correct"], "confidence": g["confidence"],
                             "agreement": agr, "combined": (agr + g["confidence"]) / 2})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for ds in ["all"] + sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if ds == "all" or r["dataset"] == ds]
        res = {"groups": len(rr), "correct_rate": hscore.mean([r["correct"] for r in rr])}
        for sig in ("confidence", "agreement", "combined"):
            as_groups = [{**r, "confidence": r[sig]} for r in rr]
            cal = hscore.calibration(as_groups)
            res[sig] = {"ece": cal["ece"], "brier": cal["brier"],
                        "auroc": auroc([r[sig] for r in rr], [r["correct"] for r in rr]),
                        "deferral": hscore.deferral(as_groups)}
        out[ds] = res
    return out


def to_markdown(s: dict) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}"
    lines = ["| Dataset | Groups | Correct | Signal | ECE | Brier | AUROC | Purity kept at >=0.7 | Deferred at 0.7 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds, r in s.items():
        for sig in ("confidence", "agreement", "combined"):
            d07 = next(d for d in r[sig]["deferral"] if d["threshold"] == 0.7)
            lines.append(f"| {ds} | {r['groups']} | {f(r['correct_rate'])} | {sig} | {f(r[sig]['ece'])} | "
                         f"{f(r[sig]['brier'])} | {f(r[sig]['auroc'])} | {f(d07['purity_kept'])} | {f(d07['deferred'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if len(a.runs) < 2:
        raise SystemExit("agreement needs at least two repeats of the same condition")
    rows = collect(a.runs, a.split)
    s = summarize(rows)
    md = to_markdown(s)
    print(md)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps({"summary": s, "groups": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
