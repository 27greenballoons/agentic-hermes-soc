"""Run the Hermes SOC team on one window (single trial; use batch.py for experiments).

    python run_window.py dev-001 --run-id trial1 --mode lead --dry-run
    python run_window.py dev-001 --run-id trial1 --mode lead          # calls models: spends credit
"""
import argparse
import sys
from pathlib import Path

from common import HERE, HermesCaller, make_fresh_home, read_window
from team import MODES, run_team


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("window_id")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", default="lead", choices=MODES)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true", help="print the size and stop; no model call")
    a = ap.parse_args()
    n = len(read_window(a.window_id))
    out = HERE / "runs" / a.run_id
    if a.dry_run:
        print(f"{a.window_id}: {n} alerts, mode {a.mode}, run folder {out}. Nothing called.")
        return 0
    home = out / "home"
    if not home.exists():
        make_fresh_home(home)
    ans = run_team(a.window_id, out, a.mode, HermesCaller(home, a.timeout), a.rounds)
    print(f"{a.window_id}: {len(ans['groups'])} groups, rounds={ans['review_rounds']}, repairs={ans['repairs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
