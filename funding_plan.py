"""Staged spend plan for the funded runs: window counts from the configs and the external roots, priced per window.

    python funding_plan.py                       # base $0.35/window, high $0.50/window, $500 ceiling
    python funding_plan.py --rate 0.30 --high 0.45 --ceiling 500 --md FUNDING_TABLE.md

Rates: v2.1 measured $0.244/window on the 10 dev windows (runs/pilot_dev-r1, Hermes' own cost estimates).
v3 adds raw-alert searches and real revision rounds, so the base assumes about +40% and the high case doubles it.
Replace both with the v3 dev check's measured rate (stage 0) before buying more than the stage-1 credit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = ["cptc2018", "excytin", "ainception", "guide", "cptc2019"]


def ext_windows(name: str) -> int:
    return len(list((Path("/data/ext_datasets") / name / "windows" / "test").glob("*.jsonl")))


def stages(cfg: dict) -> list[dict]:
    n_all, n_sub, n_rep = len(cfg["test_all"]), len(cfg["test_windows"]), len(cfg["repeat_windows"])
    n_dev = len(cfg["dev_windows"])
    n_ext = sum(ext_windows(x) for x in EXT)
    return [
        {"stage": "0 v3 dev check", "runs": "pilot_dev r3, 10 dev windows", "windows": n_dev, "factor": 1.0,
         "need": "core", "why": "mechanics: raw-alert reads, revision rounds, background list; measures v3 $/window"},
        {"stage": "1 learning train", "runs": "learning.py train, 10 dev + 2 feedback cards each", "windows": n_dev,
         "factor": 1.5, "need": "core", "why": "H5 training pass; then freeze + leak scan (free)"},
        {"stage": "2 H1 main", "runs": f"H1_main r1-r3 on test_all ({n_all})", "windows": 3 * n_all, "factor": 1.0,
         "need": "core", "why": "H1 per dataset vs 4 rules, H2 vs ACE (3 runs each), H6 agreement"},
        {"stage": "3 H5 learning", "runs": f"learning r1 on test_all ({n_all})", "windows": n_all, "factor": 1.0,
         "need": "core", "why": "frozen learned team vs fresh team, by dev/test overlap"},
        {"stage": "4 held-out H1", "runs": f"H1_main r1-r3 on {len(EXT)} external roots ({n_ext})", "windows": 3 * n_ext,
         "factor": 1.0, "need": "core", "why": "does the team generalise to networks never used for prompts?"},
        {"stage": "5 held-out H5", "runs": f"learning r1 on {len(EXT)} external roots ({n_ext})", "windows": n_ext,
         "factor": 1.0, "need": "core", "why": "does what it learned on AIT-ADS/StealthCup carry over?"},
        {"stage": "6 ablations", "runs": f"D_noroles, D_swapmodels, D_samemodel ({n_sub} each), H3_noreview ({n_rep})",
         "windows": 3 * n_sub + n_rep, "factor": 1.0, "need": "beyond", "why": "address roles, model placement, H4, H3"},
        {"stage": "7 learning repeats", "runs": f"learning.py train r2-r3 + learning r2-r3 on test_all + external",
         "windows": 2 * (1.5 * n_dev + n_all + n_ext), "factor": 1.0, "need": "beyond",
         "why": "H5 with run-to-run variance (one training pass can be lucky)"},
        {"stage": "8 controls", "runs": f"fallback_fixed ({n_sub}), no_lead ({n_sub}, cheap)", "windows": n_sub + 0.1 * n_sub,
         "factor": 1.0, "need": "extra", "why": "what the board adds over a fixed order; Lead's value"},
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rate", type=float, default=0.35)
    ap.add_argument("--high", type=float, default=0.50)
    ap.add_argument("--ceiling", type=float, default=500.0)
    ap.add_argument("--contingency", type=float, default=0.15)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads((HERE / "configs" / "experiments.json").read_text())
    rows, cum_b, cum_h = [], 0.0, 0.0
    for s in stages(cfg):
        w = s["windows"] * s["factor"]
        b, h = w * a.rate, w * a.high
        cum_b += b
        cum_h += h
        rows.append({**s, "w": w, "base": b, "high": h, "cum_base": cum_b, "cum_high": cum_h})
    lines = [f"Rates: base ${a.rate:.2f}/window, high ${a.high:.2f}/window; contingency {a.contingency:.0%}; "
             f"ceiling ${a.ceiling:.0f}.", "",
             "| Stage | Runs | Windows | Base $ | High $ | Cum. base | Cum. high | Tier | Why |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['runs']} | {r['w']:.0f} | {r['base']:.0f} | {r['high']:.0f} | "
                     f"{r['cum_base']:.0f} | {r['cum_high']:.0f} | {r['need']} | {r['why']} |")
    for tier in ("core", "beyond", "extra"):
        keep = [r for r in rows if r["need"] == tier or (tier == "beyond" and r["need"] == "core")
                or (tier == "extra")]
        b, h = sum(r["base"] for r in keep), sum(r["high"] for r in keep)
        lines.append("")
        lines.append(f"Through **{tier}**: base ${b:.0f} (+{a.contingency:.0%} = ${b * (1 + a.contingency):.0f}), "
                     f"high ${h:.0f} (+{a.contingency:.0%} = ${h * (1 + a.contingency):.0f}); "
                     f"{'fits' if h * (1 + a.contingency) <= a.ceiling else 'over'} the ${a.ceiling:.0f} ceiling "
                     f"in the high case.")
    out = "\n".join(lines) + "\n"
    print(out)
    if a.md:
        a.md.write_text(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
