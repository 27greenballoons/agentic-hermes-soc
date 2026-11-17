"""One-time credit purchase (up to $500; --budget = the credit actually bought): what runs at a given cost per window, in priority order, and what the leftover buys.

    python funding_plan.py --rate 0.35                  # one scenario: main stages, then backups, until budget - $40
    python funding_plan.py --rate 0.60 --budget 450     # the same for the credit actually bought
    python funding_plan.py --scenarios                  # bands A-G at 0.25 ... 0.85 / 1.00
    python funding_plan.py --scenarios --k 1.15 --md FUNDING_TABLE.md   # rates scaled by portal/estimate factor k

Window counts come from the configs and the real roots in /data/ext_datasets. Items are filled in priority order,
first fit: a unit (repeat, fold, condition) that does not fit is skipped and the fill goes on to later, smaller
units, so leftover money is always used. Main stages are ahead of every backup, so a backup can only take money
the main plan could not use. The $40 floor is filled the same way, from 2026-11-18, with the units still unbought. Measured v3 rate in stage 0:
$0.514/window on dev (runs/pilot_dev-r3); test windows are larger, so plan on about $0.60.

v4 order (2026-11-12): the Hermes-specific arms come first. The reference team (H1) stays because every Hermes arm
is measured against it; held-out reference runs drop from 3 passes to 2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = Path("/data/ext_datasets")
BUDGET, FLOOR = 500.0, 40.0   # BUDGET = the most there is; the real purchase is passed as --budget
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
    stream_x = 1.3  # a stream window also pays two reflection turns and Hermes' own reviews
    return [
        {"name": "S1 learning_native train + curate + freeze", "tier": "main", "units": [("train", FEEDBACK * n_d + 3)]},
        {"name": "S2 reference H1 x3 on test_all", "tier": "main", "units": [(f"r{r}", n_all) for r in (1, 2, 3)]},
        {"name": "S3 learning_native on test_all + held-out (5 roots)", "tier": "main",
         "units": [("test_all", n_all), ("held-out", core_ext)]},
        {"name": "S4 reference H1 x2 on held-out (5 roots)", "tier": "main",
         "units": [(f"r{r}", core_ext) for r in (1, 2)]},
        {"name": "S5 native_stream (test_all + 5 roots, one home, no labels)", "tier": "main",
         "units": [("stream", stream_x * (n_all + core_ext))]},
        {"name": "S6 Hermes variants", "tier": "main", "units": [("D_tools", n_sub), ("D_selfdirected", n_sub)]},
        {"name": "S7 learning_native pass 2", "tier": "main",
         "units": [("r2", FEEDBACK * n_d + 3 + n_all + core_ext)]},
        {"name": "S8 model placement + review check", "tier": "main",
         "units": [("D_samemodel", n_sub), ("D_swapmodels", n_sub), ("H3_noreview", n_rep)]},
        {"name": "B2 broad-training learning (GUIDE, CPTC 2019 never trained)", "tier": "backup",
         "units": [("train+test", FEEDBACK * broad_train + n_all + all_ext)]},
        {"name": "B6 leave-one-dataset-out learning", "tier": "backup", "units": folds},
        {"name": "B10 reference H1 r3 on held-out", "tier": "backup", "units": [("r3", core_ext)]},
        {"name": "B11 learning_native pass 3", "tier": "backup",
         "units": [("r3", FEEDBACK * n_d + 3 + n_all + core_ext)]},
        {"name": "B1 3 new GUIDE tenants: H1 x2 + learning_native", "tier": "backup", "units": [("all", 3 * b1)]},
        {"name": "B3 CPTC 2019 regionals: H1 x2 + learning_native", "tier": "backup", "units": [("all", 3 * b3)]},
        {"name": "B12 older ablations and controls", "tier": "backup",
         "units": [("D_noroles", n_sub), ("fallback_fixed", n_sub), ("no_lead", 0.1 * n_sub)]},
        {"name": "B4 ablation repeats r2-r3", "tier": "backup",
         "units": [(f"{c} r{r}", n_rep if c == "H3_noreview" else n_sub) for r in (2, 3)
                   for c in ("D_tools", "D_swapmodels", "D_samemodel", "H3_noreview")]},
        {"name": "B5 mechanism variants", "tier": "backup",
         "units": [("D_forcedrev", n_sub), ("D_rounds1", n_sub), ("D_rounds3", n_sub)]},
        {"name": "B7 cheap team (all Flash Lite, ~0.3x)", "tier": "backup", "units": [("all", 0.3 * (n_sub + all_ext))]},
        {"name": "B8 two-pass learning", "tier": "backup", "units": [("train+test", FEEDBACK * 2 * n_d + n_all + all_ext)]},
        {"name": "B9 reference H1 r4-r5 on all held-out", "tier": "backup", "units": [(f"r{r}", all_ext) for r in (4, 5)]},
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


def scenario(cfg: dict, rate: float, budget: float = BUDGET) -> dict:
    its = items(cfg)
    rows, used, rest = fill(its, rate, budget - FLOOR)
    late, used2, _ = fill(rest, rate, budget - used)
    n_main = sum(1 for x in its if x["tier"] == "main")
    return {"rate": rate, "rows": rows, "late": late, "used": used, "late_used": used2,
            "unspent": budget - used - used2,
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
    for lim, b in ((0.30, "A"), (0.40, "B"), (0.50, "C"), (0.60, "D"), (0.75, "E"), (0.85, "F")):
        if rate <= lim:
            return b
    return "G"


def recorded_purchase() -> float:
    """The purchase spend.py recorded after buying (spend.MARK), else the $500 maximum."""
    try:
        import spend
        return float(json.loads(spend.MARK.read_text())["purchased"])
    except Exception:
        return BUDGET


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rate", type=float, default=0.35, help="Hermes-estimated $/window measured in stage 0")
    ap.add_argument("--k", type=float, default=1.0, help="portal charge / Hermes estimate (spend.py)")
    ap.add_argument("--budget", type=float, default=None,
                    help="credit bought, $ (default: the recorded purchase if spend.py has one, else $500)")
    ap.add_argument("--scenarios", action="store_true")
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads((HERE / "configs" / "experiments.json").read_text())
    budget = a.budget if a.budget is not None else recorded_purchase()
    lines = [f"${budget:.0f} once; $40 floor kept until 2026-11-18; rates x k = {a.k:.2f}. Windows per item:", "",
             "| Item | Units (windows) | Total windows |", "|---|---|---|"]
    for it in items(cfg):
        lines.append(f"| {it['name']} | {', '.join(f'{l} {w:.0f}' for l, w in it['units'])} | "
                     f"{sum(w for _, w in it['units']):.0f} |")
    rates = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00] if a.scenarios else [a.rate]
    lines += ["", "| Band | $/window | Main stages bought | Backups bought (by 11-18) | Bought with the floor (from 11-18) | "
              "$ by 11-18 | $ floor | $ unspent | Core (S1-S5) by 11-18? |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rates:
        s = scenario(cfg, r * a.k, budget)
        lines.append(f"| {band(r * a.k)} " + describe(s))
    out = "\n".join(lines) + "\n"
    print(out)
    if a.md:
        a.md.write_text(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
