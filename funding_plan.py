"""One-time $500 credit purchase: what runs at a given cost per window, in priority order, and what the leftover buys.

    python funding_plan.py --rate 0.35                  # one scenario: main stages, then backups, until $460
    python funding_plan.py --scenarios                  # bands A-G at 0.25 / 0.35 / 0.45 / 0.55 / 0.70 / 0.90 / 1.10
    python funding_plan.py --scenarios --k 1.15 --md FUNDING_TABLE.md   # rates scaled by portal/estimate factor k

Window counts come from the configs and the real roots in /data/ext_datasets. Items are filled in priority order,
first fit: a unit (repeat, fold, condition) that does not fit is skipped and the fill goes on to later, smaller
units, so leftover money is always used. Main stages are ahead of every backup, so a backup can only take money
the main plan could not use. The $40 floor is filled the same way, from 2026-11-18, with the units still unbought. Measured v2.1 rate: $0.244/window (runs/pilot_dev-r1). Stage 0 runs free inside Plus.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = Path("/data/ext_datasets")
BUDGET, FLOOR = 500.0, 40.0
CORE_EXT = ["cptc2018", "excytin", "ainception", "guide", "cptc2019"]
B1_ROOTS = ["guide_t0", "guide_t66", "guide_t24"]
B3_ROOTS = ["cptc2019r"]
FAMILIES = {"cptc2018": ["cptc2018"], "excytin": ["excytin"], "ainception": ["ainception"],
            "guide": ["guide", *B1_ROOTS], "cptc2019": ["cptc2019", *B3_ROOTS]}
FEEDBACK = 1.5  # a training window costs ~1.5 windows (its run plus two feedback cards)


def n_test(root: str) -> int:
    return len(list((EXT / root / "windows" / "test").glob("*.jsonl")))


def n_dev(root: str) -> int:
    return len(list((EXT / root / "windows" / "dev").glob("*.jsonl")))


def items(cfg: dict) -> list[dict]:
    """(name, tier, units) in priority order; each unit = (label, windows)."""
    n_all, n_sub, n_rep, n_d = (len(cfg[k]) for k in ("test_all", "test_windows", "repeat_windows", "dev_windows"))
    core_ext = sum(n_test(r) for r in CORE_EXT)
    b1 = sum(n_test(r) for r in B1_ROOTS)
    b3 = sum(n_test(r) for r in B3_ROOTS)
    all_ext = core_ext + b1 + b3
    broad_train = n_d + sum(n_dev(r) for r in ("cptc2018", "excytin", "ainception"))
    folds = []
    for f, roots in FAMILIES.items():
        train = n_d + sum(n_dev(r) for g, rs in FAMILIES.items() if g != f for r in rs)
        folds.append((f"fold {f}", FEEDBACK * train + sum(n_test(r) for r in roots)))
    return [
        {"name": "S1 learning train + freeze", "tier": "main", "units": [("train", FEEDBACK * n_d)]},
        {"name": "S2 H1 x3 on test_all", "tier": "main", "units": [(f"r{r}", n_all) for r in (1, 2, 3)]},
        {"name": "S3 learning on test_all", "tier": "main", "units": [("r1", n_all)]},
        {"name": "S4 held-out H1 x3 (5 roots)", "tier": "main", "units": [(f"r{r}", core_ext) for r in (1, 2, 3)]},
        {"name": "S5 held-out learning (5 roots)", "tier": "main", "units": [("r1", core_ext)]},
        {"name": "S6 ablations", "tier": "main",
         "units": [("D_noroles", n_sub), ("H3_noreview", n_rep), ("D_swapmodels", n_sub), ("D_samemodel", n_sub)]},
        {"name": "S7 learning passes r2-r3", "tier": "main",
         "units": [(f"r{r}", FEEDBACK * n_d + n_all + core_ext) for r in (2, 3)]},
        {"name": "S8 controls", "tier": "main", "units": [("fallback_fixed", n_sub), ("no_lead", 0.1 * n_sub)]},
        {"name": "B1 3 new GUIDE tenants: H1 x3 + learning", "tier": "backup", "units": [("all", 4 * b1)]},
        {"name": "B2 broad-training learning (GUIDE, CPTC 2019 never trained)", "tier": "backup",
         "units": [("train+test", FEEDBACK * broad_train + n_all + all_ext)]},
        {"name": "B3 CPTC 2019 regionals: H1 x3 + learning", "tier": "backup", "units": [("all", 4 * b3)]},
        {"name": "B4 ablation repeats r2-r3", "tier": "backup",
         "units": [(f"{c} r{r}", n_rep if c == "H3_noreview" else n_sub) for r in (2, 3)
                   for c in ("D_noroles", "D_swapmodels", "D_samemodel", "H3_noreview")]},
        {"name": "B5 mechanism variants", "tier": "backup",
         "units": [("D_forcedrev", n_sub), ("D_rounds1", n_sub), ("D_rounds3", n_sub)]},
        {"name": "B6 leave-one-dataset-out learning", "tier": "backup", "units": folds},
        {"name": "B7 cheap team (all Flash Lite, ~0.3x)", "tier": "backup", "units": [("all", 0.3 * (n_sub + all_ext))]},
        {"name": "B8 two-pass learning", "tier": "backup", "units": [("train+test", FEEDBACK * 2 * n_d + n_all + all_ext)]},
        {"name": "B9 H1 r4-r5 on all held-out", "tier": "backup", "units": [(f"r{r}", all_ext) for r in (4, 5)]},
    ]


def fill(its: list[dict], rate: float, budget: float) -> tuple[list[dict], float, list[dict]]:
    """First fit in priority order. Returns the rows bought, money used, and the items with their unbought units."""
    rows, rest, used = [], [], 0.0
    for it in its:
        got, left = [], []
        for label, w in it["units"]:
            cost = w * rate
            if used + cost <= budget + 1e-9:
                used += cost
                got.append((label, w, cost))
            else:
                left.append((label, w))
        if got:
            rows.append({**it, "bought": got, "partial": bool(left)})
        if left:
            rest.append({**it, "units": left})
    return rows, used, rest


def scenario(cfg: dict, rate: float) -> dict:
    its = items(cfg)
    rows, used, rest = fill(its, rate, BUDGET - FLOOR)
    late, used2, _ = fill(rest, rate, BUDGET - used)
    n_main = sum(1 for x in its if x["tier"] == "main")
    return {"rate": rate, "rows": rows, "late": late, "used": used, "late_used": used2,
            "unspent": BUDGET - used - used2,
            "main_complete": sum(1 for r in rows if r["tier"] == "main" and not r["partial"]) == n_main}


CORE = ("S1", "S2", "S3", "S4", "S5")


def core_by_1118(s: dict) -> bool:
    got = {r["name"].split(" ")[0] for r in s["rows"] if not r["partial"]}
    return all(c in got for c in CORE)


def describe(s: dict) -> str:
    fmt = lambda r: r["name"].split(" ")[0] + ("(part)" if r["partial"] else "")
    main = [fmt(r) for r in s["rows"] if r["tier"] == "main"]
    back = [fmt(r) for r in s["rows"] if r["tier"] == "backup"]
    late = [fmt(r) for r in s["late"]]
    return (f"| ${s['rate']:.2f} | {' '.join(main) or '-'} | {' '.join(back) or '-'} | {' '.join(late) or '-'} | "
            f"{s['used']:.0f} | {s['late_used']:.0f} | {s['unspent']:.0f} | "
            f"{'yes' if core_by_1118(s) else 'NO: apply cost levers, re-run stage 0, then buy'} |")


def band(rate: float) -> str:
    for lim, b in ((0.30, "A"), (0.40, "B"), (0.50, "C"), (0.60, "D"), (0.75, "E"), (1.00, "F")):
        if rate <= lim:
            return b
    return "G"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rate", type=float, default=0.35, help="Hermes-estimated $/window measured in stage 0")
    ap.add_argument("--k", type=float, default=1.0, help="portal charge / Hermes estimate (spend.py)")
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads((HERE / "configs" / "experiments.json").read_text())
    lines = [f"$500 once; $40 floor kept until 2026-11-18; rates x k = {a.k:.2f}. Windows per item:", "",
             "| Item | Units (windows) | Total windows |", "|---|---|---|"]
    for it in items(cfg):
        lines.append(f"| {it['name']} | {', '.join(f'{l} {w:.0f}' for l, w in it['units'])} | "
                     f"{sum(w for _, w in it['units']):.0f} |")
    rates = [0.25, 0.35, 0.45, 0.55, 0.70, 0.90, 1.10] if a.scenarios else [a.rate]
    lines += ["", "| Band | $/window | Main stages bought | Backups bought (by 11-18) | Bought with the floor (from 11-18) | "
              "$ by 11-18 | $ floor | $ unspent | Core (S1-S5) by 11-18? |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rates:
        s = scenario(cfg, r * a.k)
        lines.append(f"| {band(r * a.k)} " + describe(s))
    out = "\n".join(lines) + "\n"
    print(out)
    if a.md:
        a.md.write_text(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
