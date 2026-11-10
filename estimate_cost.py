"""Token and dollar estimate for the Hermes SOC runs, from the real window sizes. No model calls.

    python estimate_cost.py [--refresh-prices] [--json out.json]

Agents read code-built files, not raw alerts: the Analyst reads the signature and address lists, the Correlator
and Lead read the cluster table (clusters.py). Tokens are estimated as characters / 4 of those files and the
output sizes below are assumptions, not measurements. Replace them with measured values after the first paid window (usage files).
Three scenarios (low / base / high) vary the fixed per-call overhead (Hermes system prompt and tool
schema), the number of agent turns, and how many alerts end up grouped.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import clusters
from common import HERE, read_window

# $ per 1M tokens (in, out) from the Nous Portal /v1/models listing, 2026-10-27.
PRICES = {"anthropic/claude-sonnet-5.5": (2.00, 10.00),
          "google/gemini-3.1-flash-lite": (0.25, 1.50),
          "x-ai/grok-4.3": (1.25, 2.50)}
SCENARIOS = {  # overhead = tokens of system prompt + tool schemas per agent call; turns = model calls per agent task
    "low":  {"overhead": 2000, "lead_turns": 3, "lead_deleg_turns": 6,  "grouped": 0.5, "rev_prob": 0.3, "ann_out": 0.8},
    "base": {"overhead": 4000, "lead_turns": 4, "lead_deleg_turns": 9,  "grouped": 0.6, "rev_prob": 0.6, "ann_out": 1.0},
    "high": {"overhead": 7000, "lead_turns": 6, "lead_deleg_turns": 14, "grouped": 0.8, "rev_prob": 1.0, "ann_out": 1.5},
}
SIG_OUT = 25        # output tokens per labelled signature
ADDR_OUT = 12       # output tokens per labelled address
CLUSTER_OUT = 5     # output tokens per grouped cluster id
RATIONALE = 70      # output tokens per group rationale
GROUPS_PER_WIN = 6
SOUL = 450
ANNOTATED = 1.3     # the annotated table is about this much longer than the plain one
# ACE's measured cost on the same dev windows (whitepaper 7.2, 4-dev-frozen), printed for scale only.
ACE_REFERENCE = ("ACE five-role team, measured on dev (frozen config): $0.268/window; Correlator (grok-4.3 on a "
                 "cluster table) $0.079, Reviewer (GPT-6.1 Terra) $0.105. Its Reviewer on Claude Sonnet 5.5 cost "
                 "about $0.35/window on its own.")


def refresh_prices() -> None:
    d = json.load(urllib.request.urlopen("https://inference-api.nousresearch.com/v1/models", timeout=20))["data"]
    for m in d:
        if m["id"] in PRICES:
            p = m["pricing"]
            PRICES[m["id"]] = (float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6)


def usd(model: str, tin: float, tout: float) -> float:
    pi, po = PRICES[model]
    return (tin * pi + tout * po) / 1e6


def tok(chars: float) -> float:
    return chars / 4


KANBAN_EXTRA = 2500   # tokens per turn for the kanban tool schema and lifecycle text, on every card


def sizes(window_id: str) -> dict:
    """Token sizes of what each agent reads, from the files clusters.py would write (built in memory)."""
    alerts = read_window(window_id)
    sigs = clusters.signatures(alerts)
    cl = clusters.build_clusters(alerts)
    return {"n_sigs": len(sigs), "n_addr": len(clusters.addresses(alerts, sigs)), "n_clusters": len(cl),
            "labels_in": tok(len(json.dumps(sigs)) + len(json.dumps(clusters.addresses(alerts, sigs)))),
            "table": tok(len(clusters.table(cl)) * ANNOTATED)}


_SIZES: dict = {}


def per_window(window_id: str, mode: str, models: dict, s: dict, rounds: int) -> dict:
    if mode == "kanban":  # same work as the fixed order, plus kanban overhead on each of the three cards
        base = per_window(window_id, "fixed" if rounds > 0 else "fixed-noreview", models, s, rounds)
        extra = sum(usd(models[r], KANBAN_EXTRA * s["lead_turns"], 400) for r in ("analyst", "correlator", "lead"))
        base["lead"] += extra
        base["total"] += extra
        return base
    z = _SIZES.setdefault(window_id, sizes(window_id))
    grp = z["n_clusters"] * s["grouped"] * CLUSTER_OUT + GROUPS_PER_WIN * RATIONALE
    c = {"analyst": 0.0, "correlator": 0.0, "lead": 0.0}
    c["analyst"] = usd(models["analyst"], z["labels_in"] + s["overhead"] + SOUL,
                       (z["n_sigs"] * SIG_OUT + z["n_addr"] * ADDR_OUT) * s["ann_out"])
    c["correlator"] = usd(models["correlator"], z["table"] + s["overhead"] + SOUL, grp)

    def lead_review(extra_read):
        # each turn re-sends the overhead and everything read so far; reads happen in the first turns
        turns = s["lead_turns"]
        tin = sum(s["overhead"] + SOUL + min(extra_read, extra_read * (t + 1) / max(turns - 1, 1)) for t in range(turns))
        return usd(models["lead"], tin, grp * 1.2 + 120)

    if mode == "nolead":
        c["lead"] = 0.0
    elif mode in ("fixed", "fixed-noreview"):
        n_rev = 1 + (rounds * s["rev_prob"] if mode == "fixed" else 0)
        c["lead"] = n_rev * lead_review(z["table"] + grp)
        if mode == "fixed":  # each revision is another Correlator call
            c["correlator"] += rounds * s["rev_prob"] * usd(models["correlator"], z["table"] + grp + s["overhead"], grp)
    elif mode == "lead":
        turns = s["lead_deleg_turns"]
        read = z["table"] + grp
        tin = sum(s["overhead"] + SOUL + 400 + read * min(1.0, (t + 1) / (turns / 2)) for t in range(turns))
        c["lead"] = usd(models["lead"], tin, grp * 1.2 + 200 * turns)
        c["correlator"] *= 1 + rounds * s["rev_prob"] * 0.5
    c["total"] = sum(c.values())
    return c


def estimate(cfg: dict) -> dict:
    out = {}
    for sname, s in SCENARIOS.items():
        rows, grand = {}, 0.0
        for cname, cond in cfg["conditions"].items():
            wins = cfg[cond["windows"]]
            reps = cond.get("repeats", 1)
            models = {**cfg["models"], **cond.get("models_override", {})}
            rounds = cond.get("rounds", cfg["review_rounds"])
            per = [per_window(w, cond["mode"], models, s, rounds)["total"] for w in wins]
            rows[cname] = {"mode": cond["mode"], "windows": len(wins), "repeats": reps,
                           "per_window": sum(per) / len(per), "total": sum(per) * reps}
            grand += rows[cname]["total"]
        out[sname] = {"conditions": rows, "grand_total": grand}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "experiments.json")
    ap.add_argument("--refresh-prices", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    if a.refresh_prices:
        refresh_prices()
    cfg = json.loads(a.config.read_text())
    est = estimate(cfg)
    print("Estimated Nous Portal cost (USD). Assumption-based; re-run after the first measured window.\n")
    names = list(cfg["conditions"])
    print(f"{'condition':<16}{'mode':<8}{'runs':>5}  " + "".join(f"{s:>9}" for s in SCENARIOS) + "   per-window (base)")
    for n in names:
        r = est["base"]["conditions"][n]
        print(f"{n:<16}{r['mode']:<8}{r['windows'] * r['repeats']:>5}  "
              + "".join(f"{est[s]['conditions'][n]['total']:>9.2f}" for s in SCENARIOS) + f"   {r['per_window']:.2f}")
    print(f"{'TOTAL':<35}" + "".join(f"{est[s]['grand_total']:>9.2f}" for s in SCENARIOS))
    core = [n for n in ("H1_main", "H3_noreview") if n in names]  # H1/H2/H3 (H1_main has 3 repeats); D_samemodel (H4) is extra
    if core:
        print(f"{'core (' + '+'.join(core) + ')':<35}" + "".join(
            f"{sum(est[s]['conditions'][n]['total'] for n in core):>9.2f}" for s in SCENARIOS))
    print("\nOne Plus month is about $22 of credit.")
    print(ACE_REFERENCE)
    if a.json:
        a.json.write_text(json.dumps(est, indent=1))


if __name__ == "__main__":
    main()
