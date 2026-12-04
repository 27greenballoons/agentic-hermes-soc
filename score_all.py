"""Score every run folder under runs/ that has predictions; writes runs/<id>/scores.json and results.csv.

    python score_all.py [--split dev|test]    (default: the split recorded in run.json, else dev)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import hscore
from common import HERE

METRIC_COLS = ["f1", "precision", "recall", "purity", "fcr", "recovery", "noise_rate", "bcubed_f1", "campaign_f1"]
COLS = ["run", "split", "condition", "n_windows", *METRIC_COLS, "ece", "cost_total_usd", "cost_per_window_usd"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=("dev", "test"))
    a = ap.parse_args(argv)
    rows = []
    for rd in sorted((HERE / "runs").iterdir()):
        if not (rd / "predictions").is_dir():
            continue
        info = json.loads((rd / "run.json").read_text()) if (rd / "run.json").exists() else {}
        split = a.split or info.get("split") or "dev"
        root = Path(info["data_root"]) if info.get("data_root") else hscore.DATA_DIR
        try:
            r = hscore.score_run(rd, split, root)
        except (OSError, ValueError, KeyError) as e:
            print(f"skip {rd.name}: {e}")
            continue
        (rd / "scores.json").write_text(json.dumps(r, indent=1))
        if (rd / "board").is_dir() and (rd / "home").is_dir():  # agent runs: context window and API behaviour
            try:
                import trace_stats
                (rd / "trace_stats.json").write_text(json.dumps(trace_stats.stats(rd), indent=1, default=str))
            except Exception as e:  # never let a stats problem block scoring
                print(f"trace stats skipped for {rd.name}: {e}")
        s = r["summary"]
        rows.append({"run": rd.name, "split": split, "condition": info.get("condition", ""),
                     "n_windows": r["n_windows"], **{m: s[m]["mean"] for m in METRIC_COLS},
                     "ece": r["calibration"]["ece"],
                     "cost_total_usd": r.get("cost", {}).get("total_usd"),
                     "cost_per_window_usd": r.get("cost", {}).get("per_window_usd")})
    with (HERE / "runs" / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"scored {len(rows)} runs -> runs/results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
