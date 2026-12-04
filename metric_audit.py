"""metric_audit: do the limits of pairwise F1 change any conclusion? Free (reads saved predictions only).

    python metric_audit.py [--md docs/METRIC_AUDIT.md] [--json out.json]

For every condition with saved predictions (Hermes rule baselines and pilots, ACE's saved runs read-only, the
external roots' rule baselines) it scores each window with hscore and reports, per dataset:
  1. campaign shape from truth: campaigns per window, background share, dominance (largest campaign's share of
     the true pairs), smallest campaign;
  2. each condition under pairwise F1 (primary) and the secondary metrics (B-cubed F1, campaign F1, FCR, noise);
     whether the ranking of conditions, and the H1 bar (best rule), changes with the metric;
  3. how far pairwise F1 and campaign F1 come apart, by dominance;
  4. power: the half-width of a paired 95% CI between two conditions with the windows we have, i.e. roughly the
     smallest difference a comparison can call;
  5. citation check (invalid and misplaced ids) for runs that saved the Lead's answer.
Windows with no prediction score 0 on the F1-type metrics, as in compare.py. Repeats are averaged per window.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import hscore
from common import HERE

RUNS = HERE / "runs"
ACE = Path("/data/asoc/runs")
EXT = Path("/data/ext_datasets")
METRICS = ["f1", "bcubed_f1", "campaign_f1", "fcr", "noise_rate", "recovery"]
F1S = ["f1", "bcubed_f1", "campaign_f1"]
N_BOOT = 5000


def ace_reps(stem: str) -> list[Path]:
    return [p for p in [ACE / stem] + [ACE / f"{stem}-rep{i}" for i in range(2, 10)] if (p / "predictions").is_dir()]


def conditions() -> list[dict]:
    """(name, kind, split, data root, run dirs). kind: rule | agent."""
    out = []
    main = hscore.DATA_DIR
    for split in ("dev", "test"):
        for r in ("time", "entity", "ace1a", "ace1b"):
            out.append({"name": f"rule {r}", "kind": "rule", "split": split, "root": main,
                        "dirs": [RUNS / f"b-{r}-{split}"]})
    out.append({"name": "Hermes v2.1 pilot", "kind": "agent", "split": "dev", "root": main,
                "dirs": [RUNS / "pilot_dev-r1"]})
    out.append({"name": "Hermes v3 pilot (stage 0)", "kind": "agent", "split": "dev", "root": main,
                "dirs": [RUNS / "pilot_dev-r3"]})
    out.append({"name": "ACE cond 4 (frozen)", "kind": "agent", "split": "dev", "root": main,
                "dirs": [ACE / "4-dev-frozen"]})
    for c in ("2", "3", "4"):
        out.append({"name": f"ACE v2 cond {c}", "kind": "agent", "split": "test", "root": main,
                    "dirs": ace_reps(f"eval-v2-{c}-test")})
    out.append({"name": "ACE v1 cond 4", "kind": "agent", "split": "test", "root": main,
                "dirs": ace_reps("eval-v1-4-test")})
    for root in sorted(p for p in EXT.iterdir() if (p / "windows").is_dir()):
        for r in ("time", "entity", "ace1a", "ace1b"):
            d = RUNS / f"ext-{root.name}-{r}-test"
            out.append({"name": f"rule {r}", "kind": "rule", "split": "test", "root": root, "dirs": [d]})
    return [c for c in out if c["dirs"] and all((d / "predictions").is_dir() for d in c["dirs"])]


def windows_of(root: Path, split: str) -> list[str]:
    return sorted(p.stem for p in (root / "windows" / split).glob("*.jsonl"))


def score_condition(c: dict) -> dict:
    """window -> metric -> mean over repeats (missing prediction: 0 for F1-type metrics)."""
    reps = []
    cites = Counter()
    for d in c["dirs"]:
        r = hscore.score_run(d, c["split"], c["root"])
        reps.append(r["per_window"])
        if "citations" in r:
            cites.update({k: r["citations"][k] for k in ("cited", "invalid", "misplaced")})
    wins = windows_of(c["root"], c["split"]) if c["split"] == "test" or c["kind"] == "rule" else \
        sorted(set().union(*reps))
    out = {}
    for w in wins:
        row = {}
        for m in METRICS:
            vals = []
            for rep in reps:
                if w in rep:
                    if rep[w][m] is not None:
                        vals.append(rep[w][m])
                elif m in hscore.ZERO_IF_MISSING:
                    vals.append(0.0)
            row[m] = sum(vals) / len(vals) if vals else None
        row["missing"] = sum(w not in rep for rep in reps)
        out[w] = row
    return {"per_window": out, "citations": dict(cites) if cites else None, "n_reps": len(reps)}


def truth_shape(root: Path, split: str) -> dict:
    out = {}
    for w in windows_of(root, split):
        lab = json.loads((root / "truth" / split / f"{w}.json").read_text())["labels"]
        camp = Counter(v for v in lab.values() if v != hscore.BACKGROUND)
        tp = sum(hscore.comb2(k) for k in camp.values())
        out[w] = {"n": len(lab), "campaigns": len(camp), "background": 1 - sum(camp.values()) / len(lab),
                  "dominance": hscore.comb2(max(camp.values())) / tp if tp else None,
                  "smallest": min(camp.values()) if camp else None}
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def audit() -> dict:
    conds = conditions()
    for c in conds:
        c.update(score_condition(c))
        c["dataset_of"] = {w: hscore.dataset_of(c["root"] / "windows" / c["split"] / f"{w}.jsonl")
                           for w in c["per_window"]}
    groups: dict[tuple, list[dict]] = {}
    for c in conds:
        for ds in sorted(set(c["dataset_of"].values())):
            groups.setdefault((ds, c["split"]), []).append(c)
    shapes = {}
    report = []
    for (ds, split), cs in sorted(groups.items()):
        root = cs[0]["root"]
        wins = sorted(w for w, d in cs[0]["dataset_of"].items() if d == ds)
        key = (str(root), split)
        if key not in shapes:
            shapes[key] = truth_shape(root, split)
        sh = [shapes[key][w] for w in wins]
        dom = [s["dominance"] for s in sh if s["dominance"] is not None]
        block = {"dataset": ds, "split": split, "root": root.name if root != hscore.DATA_DIR else "main",
                 "n_windows": len(wins),
                 "shape": {"events_median": st.median(s["n"] for s in sh),
                           "campaigns_median": st.median(s["campaigns"] for s in sh),
                           "campaigns_range": [min(s["campaigns"] for s in sh), max(s["campaigns"] for s in sh)],
                           "background_median": st.median(s["background"] for s in sh),
                           "dominance_median": st.median(dom) if dom else None,
                           "dominated_windows": sum(d >= 0.9 for d in dom),
                           "smallest_median": st.median(s["smallest"] for s in sh if s["smallest"])},
                 "conditions": []}
        for c in cs:
            pw = [c["per_window"][w] for w in wins if w in c["per_window"]]
            row = {"name": c["name"], "kind": c["kind"], "reps": c["n_reps"],
                   "missing": sum(r["missing"] for r in pw)}
            for m in METRICS:
                row[m] = hscore.mean([r[m] for r in pw])
            if c["citations"]:
                row["citations"] = c["citations"]
            block["conditions"].append(row)
        # rankings and the H1 bar under each F1-type metric
        block["ranking"] = {m: [r["name"] for r in sorted(block["conditions"], key=lambda r: -(r[m] or 0))]
                            for m in F1S}
        rules = [r for r in block["conditions"] if r["kind"] == "rule"]
        block["best_rule"] = {m: max(rules, key=lambda r: r[m] or 0)["name"] for m in F1S} if rules else {}
        # per-window agreement between pairwise F1 and campaign F1, and the gap by dominance
        xs, ys, gaps_dom, gaps_rest = [], [], [], []
        for c in cs:
            for w in wins:
                r = c["per_window"].get(w)
                if r and r["f1"] is not None and r["campaign_f1"] is not None:
                    xs.append(r["f1"]); ys.append(r["campaign_f1"])
                    d = shapes[key][w]["dominance"]
                    (gaps_dom if d is not None and d >= 0.9 else gaps_rest).append(r["f1"] - r["campaign_f1"])
        block["f1_vs_campaign_f1"] = {"spearman": spearman(xs, ys),
                                      "mean_gap_dominated": hscore.mean(gaps_dom), "n_dominated": len(gaps_dom),
                                      "mean_gap_other": hscore.mean(gaps_rest), "n_other": len(gaps_rest)}
        # power: paired CI half-width between every two conditions on these windows (pairwise F1)
        hw = []
        for a, b in combinations(cs, 2):
            diffs = [a["per_window"][w]["f1"] - b["per_window"][w]["f1"] for w in wins
                     if w in a["per_window"] and w in b["per_window"]
                     and a["per_window"][w]["f1"] is not None and b["per_window"][w]["f1"] is not None]
            lo, hi = hscore.boot_ci(diffs, N_BOOT, 0)
            if lo is not None:
                hw.append({"a": a["name"], "b": b["name"], "n": len(diffs), "diff": st.mean(diffs),
                           "half_width": (hi - lo) / 2, "called": lo > 0 or hi < 0})
        block["power"] = {"pairs": hw, "half_width_median": st.median(h["half_width"] for h in hw) if hw else None}
        report.append(block)
    # repeat-to-repeat noise for agents with repeats (ACE): per-window SD of F1 over repeats, by dataset
    noise = []
    for c in conds:
        if c["n_reps"] < 2:
            continue
        reps = [hscore.score_run(d, c["split"], c["root"])["per_window"] for d in c["dirs"]]
        for ds in sorted(set(c["dataset_of"].values())):
            sds = []
            for w, d in c["dataset_of"].items():
                if d != ds:
                    continue
                vals = [rep[w]["f1"] if w in rep else 0.0 for rep in reps]
                vals = [v for v in vals if v is not None]
                if len(vals) > 1:
                    sds.append(st.stdev(vals))
            noise.append({"name": c["name"], "dataset": ds, "reps": len(reps),
                          "window_sd_median": st.median(sds), "window_sd_max": max(sds)})
    return {"blocks": report, "repeat_noise": noise}


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def to_markdown(a: dict) -> str:
    L = ["# Metric audit (generated by `metric_audit.py`; do not edit by hand)", ""]
    L += ["## 1. Campaign shape per dataset (truth only)", "",
          "| Dataset | Split | Windows | Events (median) | Campaigns (median, range) | Background (median) | "
          "Dominance (median) | Windows with dominance >= 0.9 | Smallest campaign (median events) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b in a["blocks"]:
        s = b["shape"]
        L.append(f"| {b['dataset']} | {b['split']} | {b['n_windows']} | {s['events_median']:.0f} | "
                 f"{s['campaigns_median']} ({s['campaigns_range'][0]}-{s['campaigns_range'][1]}) | "
                 f"{100 * s['background_median']:.0f}% | {f(s['dominance_median'], 2)} | {s['dominated_windows']} | "
                 f"{s['smallest_median']} |")
    L += ["", "## 2. Conditions under each metric", "",
          "Pairwise F1 is primary. B3 = B-cubed F1, Camp = campaign F1. Rank columns: the condition's place "
          "under that metric (1 = best). Missing = window-runs with no prediction (scored 0).", ""]
    for b in a["blocks"]:
        L += [f"### {b['dataset']} ({b['split']}, {b['n_windows']} windows)", "",
              "| Condition | Reps | Missing | F1 | B3 | Camp | FCR | Noise | Recovery | Rank F1 / B3 / Camp |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(b["conditions"], key=lambda r: -(r["f1"] or 0)):
            rk = " / ".join(str(b["ranking"][m].index(r["name"]) + 1) for m in F1S)
            L.append(f"| {r['name']} | {r['reps']} | {r['missing']} | {f(r['f1'])} | {f(r['bcubed_f1'])} | "
                     f"{f(r['campaign_f1'])} | {f(r['fcr'])} | {f(r['noise_rate'])} | {f(r['recovery'])} | {rk} |")
        if b["best_rule"]:
            br = b["best_rule"]
            same = len(set(br.values())) == 1
            L.append("")
            L.append(f"Best rule (H1 bar): F1 {br['f1']}, B3 {br['bcubed_f1']}, Camp {br['campaign_f1']}"
                     f"{' (same under all three)' if same else ' (CHANGES with the metric)'}.")
        g = b["f1_vs_campaign_f1"]
        L.append(f"Per-window Spearman(F1, campaign F1) = {f(g['spearman'], 2)}; mean F1 minus campaign F1: "
                 f"{f(g['mean_gap_dominated'])} on dominated windows (n={g['n_dominated']}), "
                 f"{f(g['mean_gap_other'])} on the rest (n={g['n_other']}).")
        L.append("")
    L += ["## 3. Power: smallest difference a paired comparison can call", "",
          "Median half-width of the paired 95% CI on pairwise F1 over all condition pairs on the same windows. "
          "A true difference smaller than about this is unlikely to come out as a win.", "",
          "| Dataset | Split | Windows | Condition pairs | Median CI half-width | Pairs called |", "|---|---|---|---|---|---|"]
    for b in a["blocks"]:
        p = b["power"]
        if p["pairs"]:
            L.append(f"| {b['dataset']} | {b['split']} | {b['n_windows']} | {len(p['pairs'])} | "
                     f"{f(p['half_width_median'])} | {sum(x['called'] for x in p['pairs'])} |")
    L += ["", "## 4. Repeat-to-repeat noise (same condition, same window, different run)", "",
          "| Condition | Dataset | Repeats | Median per-window SD of F1 | Max |", "|---|---|---|---|---|"]
    for n in a["repeat_noise"]:
        L.append(f"| {n['name']} | {n['dataset']} | {n['reps']} | {f(n['window_sd_median'])} | {f(n['window_sd_max'])} |")
    cites = [(b["dataset"], r) for b in a["blocks"] for r in b["conditions"] if r.get("citations")]
    if cites:
        L += ["", "## 5. Citation check (Lead rationales)", "",
              "| Condition | Dataset | Cited ids | Invalid | Cited from another group |", "|---|---|---|---|---|"]
        seen = set()
        for ds, r in cites:
            if r["name"] in seen:
                continue
            seen.add(r["name"])
            c = r["citations"]
            L.append(f"| {r['name']} | all | {c['cited']} | {c['invalid']} | {c['misplaced']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    r = audit()
    md = to_markdown(r)
    if a.md:
        a.md.write_text(md)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1, default=str))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
