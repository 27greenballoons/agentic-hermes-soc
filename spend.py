"""Spend ledger for the one-time credit purchase: what every run has cost (Hermes' own estimates), what is left,
and how the estimates compare with what the Nous Portal actually charged.

    python spend.py                          # per-run and total estimated spend
    python spend.py --portal                 # + read the portal balance (read-only account call, no inference)
    python spend.py --mark-purchase 500      # once, right after buying: records the balance and the estimate so far
    python spend.py --portal --next 30       # + say whether a stage with a $30 high estimate may start

k = (portal balance at purchase - balance now) / (estimated spend now - estimated spend at purchase). Multiply
the planned per-window rate by k before re-cutting the band (FUNDING_PLAN.md, section 4). The $40 floor is never
committed before 2026-11-18.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from batch import run_cost
from common import HERE

RUNS = HERE / "runs"
MARK = RUNS / "spend_purchase.json"
FLOOR = 40.0
HERMES_PY = Path.home() / ".hermes/tools/python-3.14.7+20260901-linux-x64/bin/python3"
PORTAL = HERE / "tools" / "portal_balance.py"


def ledger(runs: Path = RUNS) -> dict[str, float]:
    out = {}
    for d in sorted(p for p in runs.iterdir() if (p / "usage").is_dir()):
        total, complete = run_cost(d)
        if total or not complete:
            out[d.name] = round(total, 4) if complete else float("nan")
    return out


def portal_balance() -> float | None:
    """Total usable credit from the portal, via Hermes' own read-only account call (tools/portal_balance.py)."""
    if not HERMES_PY.exists():
        return None
    r = subprocess.run([str(HERMES_PY), "-I", str(PORTAL)], capture_output=True, text=True, timeout=60)
    try:
        return float(json.loads(r.stdout.strip().splitlines()[-1])["total_usable_credits"])
    except (ValueError, KeyError, IndexError):
        print(f"portal check failed: {(r.stderr or r.stdout)[-300:]}", file=sys.stderr)
        return None


def k_factor(mark: dict, balance_now: float, est_now: float) -> float | None:
    charged, est = mark["balance"] - balance_now, est_now - mark["estimated"]
    return charged / est if est > 0.5 else None  # too little spent since purchase to say


def may_start(high: float, balance: float, floor_released: bool) -> bool:
    return high * 1.4 <= balance - (0.0 if floor_released else FLOOR)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--portal", action="store_true")
    ap.add_argument("--mark-purchase", type=float, metavar="USD")
    ap.add_argument("--next", type=float, metavar="HIGH_USD", help="high estimate of the next stage")
    ap.add_argument("--floor-released", action="store_true", help="from 2026-11-18: the $40 floor may be spent")
    a = ap.parse_args(argv)
    rows = ledger()
    est = sum(v for v in rows.values() if v == v)
    for k, v in rows.items():
        print(f"{k:<45} ${v:8.2f}" if v == v else f"{k:<45}  no cost (cap unenforceable)")
    print(f"{'TOTAL (Hermes estimates)':<45} ${est:8.2f}")
    if a.mark_purchase is not None:
        bal = portal_balance() if a.portal else a.mark_purchase
        MARK.write_text(json.dumps({"balance": bal, "estimated": est, "purchased": a.mark_purchase}, indent=1))
        print(f"purchase marked: balance ${bal:.2f}, estimated spend so far ${est:.2f} -> {MARK.name}")
        return 0
    bal = portal_balance() if a.portal else None
    if bal is not None:
        print(f"portal balance: ${bal:.2f}")
        if MARK.exists():
            k = k_factor(json.loads(MARK.read_text()), bal, est)
            print("k (portal / estimate): " + (f"{k:.2f}" if k else "not enough spend since purchase yet"))
    if a.next is not None:
        if bal is None and MARK.exists():
            m = json.loads(MARK.read_text())
            bal = m["balance"] - (est - m["estimated"])  # plan-side balance when the portal is not asked
        if bal is None:
            print("no balance known: run with --portal or --mark-purchase first")
            return 2
        ok = may_start(a.next, bal, a.floor_released)
        print(f"next stage (high ${a.next:.2f} x1.4) {'MAY START' if ok else 'MUST WAIT'}: balance ${bal:.2f}, "
              f"floor {'released' if a.floor_released else f'${FLOOR:.0f} kept'}")
        return 0 if ok else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
