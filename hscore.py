"""hscore: scorer for the Hermes SOC exercise. Standalone; imports nothing from /data/asoc.

    python hscore.py runs/<run_id> --split dev [--compare runs/<other_run>] [--json out.json]

Inputs
    runs/<run_id>/predictions/<window>.json   {"window_id", "groups":[{"group_id","event_ids","confidence"}]}
    <data>/windows/<split>/<window>.jsonl     the alerts the agents saw (event_id per line)
    <data>/truth/<split>/<window>.json        {"labels": {event_id: "c1" | "background"}}
    runs/<run_id>/work/<window>/answer.json   optional: the Lead's rationales, for the citation check
    runs/<run_id>/usage/<window>.json         optional: Hermes usage file, for cost

Conventions (all mine, stated so the numbers can be defended)
    * An event left out of every group is an unassigned singleton.
    * A "true pair" is two events with the same campaign label. Background is not a campaign, so two
      background events never form a true pair.
    * Pairwise P/R/F1 count over all unordered pairs in the window, computed from a contingency table
      (no O(n^2) loop).
    * Group purity: share of a group held by its most common campaign label. Background counts against
      the group, so a group of pure background has purity 0, not 1. Run-level purity is weighted by group size.
    * False correlation rate (FCR): of the pairs the system linked, the share joining two events from
      two different campaigns. Linking an attack event to background is a precision error but not an FCR error.
    * Campaign recovery: a true campaign is recovered if some group holds at least half of its events
      and at least half of that group is the campaign.
    * Calibration: a group is "correct" if purity >= 0.8 and it has a majority campaign. ECE uses 5 equal-width
      confidence bins and the Brier score is computed over groups.
    * Run-level numbers are the mean over windows; CIs are percentile bootstrap over windows.

Secondary metrics (added 2026-12-03, before any agent run on test; pairwise F1 stays the primary metric).
They answer known limits of pairwise F1 and use the same conventions (background is never a correct link;
an unassigned event and a singleton group are the same thing).
    * noise_rate: of the pairs the system linked, the share that touch a background event. Together with FCR
      it splits every precision error: precision = 1 - fcr - noise_rate.
    * bcubed_precision / bcubed_recall / bcubed_f1 (event-level linking, B-cubed style with the event itself
      left out). Precision: for each event in a group of 2+, the share of its group-mates from its own campaign
      (a background event scores 0). Recall: for each attack event whose campaign has 2+ events, the share of its
      campaign-mates in its group. Each is a mean over events, so a campaign weighs in proportion to its size,
      not its size squared as in pairwise F1.
    * campaign_f1: for each true campaign, the best F1 between it and any one group (2k / (|group| + |campaign|)),
      averaged over campaigns. Every campaign weighs the same, so missing a small attack costs as much as missing
      a big one. It is the graded form of recovery.
    * dominance: the largest campaign's share of the true pairs (truth only, no prediction). Near 1, pairwise F1
      mostly measures that one campaign.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

DATA_DIR = Path(os.environ.get("HERMES_DATA_DIR", "/data/asoc/data"))  # an external-dataset root also works
BACKGROUND = "background"
CORRECT_PURITY = 0.8
N_BINS = 5
N_BOOT = 5000
ID_RE = re.compile(r"\b[0-9a-f]{16}\b")
METRICS = ["precision", "recall", "f1", "purity", "fcr", "recovery", "n_groups",
           "noise_rate", "bcubed_precision", "bcubed_recall", "bcubed_f1", "campaign_f1", "dominance"]
# metrics a comparison may use; for these a window with no prediction scores 0 (nothing found)
COMPARE_METRICS = ["precision", "recall", "f1", "purity", "fcr", "recovery",
                   "noise_rate", "bcubed_precision", "bcubed_recall", "bcubed_f1", "campaign_f1"]
ZERO_IF_MISSING = ("f1", "bcubed_f1", "campaign_f1")


def comb2(n: int) -> int:
    return n * (n - 1) // 2


def load_jsonl_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text().splitlines():
        if line.strip():
            ids.append(json.loads(line)["event_id"])
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: repeated event_id")
    return ids


def check_prediction(pred: dict, ids: set[str]) -> None:
    seen = {}
    for g in pred.get("groups", []):
        c = g["confidence"]
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"{pred.get('window_id')}: confidence {c} outside [0,1]")
        for e in g["event_ids"]:
            if e not in ids:
                raise ValueError(f"{pred.get('window_id')}: event_id {e} not in the window")
            if e in seen:
                raise ValueError(f"{pred.get('window_id')}: event_id {e} in two groups")
            seen[e] = g["group_id"]


def score_window(pred: dict, ids: list[str], labels: dict[str, str]) -> dict:
    """Metrics for one window. `labels` must cover every id."""
    groups = [g["event_ids"] for g in pred.get("groups", []) if len(g["event_ids"]) > 0]
    missing = [e for e in ids if e not in labels]
    if missing:
        raise ValueError(f"{pred.get('window_id')}: {len(missing)} events have no truth label")

    camp_total = Counter(l for l in (labels[e] for e in ids) if l != BACKGROUND)
    true_pairs = sum(comb2(n) for n in camp_total.values())

    tp = pred_pairs = cross = 0
    pur_num = pur_den = 0
    group_stats = []
    best_cover = {c: (0.0, 0.0) for c in camp_total}  # campaign -> (coverage, group share), best group
    for g, ev in zip([g for g in pred.get("groups", []) if g["event_ids"]], groups):
        counts = Counter(labels[e] for e in ev)
        n = len(ev)
        camp_counts = {l: k for l, k in counts.items() if l != BACKGROUND}
        pred_pairs += comb2(n)
        tp += sum(comb2(k) for k in camp_counts.values())
        # cross-campaign pairs: pairs of events from two different campaigns
        tot_attack = sum(camp_counts.values())
        cross += comb2(tot_attack) - sum(comb2(k) for k in camp_counts.values())
        maj_label, maj = max(camp_counts.items(), key=lambda kv: kv[1], default=(None, 0))
        purity = maj / n
        pur_num += maj
        pur_den += n
        group_stats.append({"group_id": g["group_id"], "n": n, "purity": purity,
                            "majority": maj_label, "confidence": g["confidence"],
                            "correct": maj_label is not None and purity >= CORRECT_PURITY})
        for c, k in camp_counts.items():
            cov, share = k / camp_total[c], k / n
            if cov > best_cover[c][0]:
                best_cover[c] = (cov, share)

    precision = tp / pred_pairs if pred_pairs else None
    recall = tp / true_pairs if true_pairs else None
    if precision is None:
        f1 = 0.0 if true_pairs else None  # nothing linked: zero if there was something to find
    elif recall is None:
        f1 = None
    else:
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    recovered = sum(1 for cov, share in best_cover.values() if cov >= 0.5 and share >= 0.5)
    noise = pred_pairs - tp - cross  # linked pairs that touch at least one background event
    bc = bcubed(groups, labels, camp_total)
    return {
        "n_events": len(ids), "n_campaigns": len(camp_total), "n_groups": len(group_stats),
        "precision": precision, "recall": recall, "f1": f1,
        "purity": pur_num / pur_den if pur_den else None,
        "fcr": cross / pred_pairs if pred_pairs else None,
        "recovery": recovered / len(camp_total) if camp_total else None,
        "noise_rate": noise / pred_pairs if pred_pairs else None,
        **bc,
        "campaign_f1": campaign_f1(groups, labels, camp_total),
        "dominance": comb2(max(camp_total.values())) / true_pairs if true_pairs else None,
        "groups": group_stats,
    }


def bcubed(groups: list[list[str]], labels: dict[str, str], camp_total: Counter) -> dict:
    """Event-level linking P/R/F1 (B-cubed style, the event itself left out; see the module docstring)."""
    p_sum = p_n = r_sum = 0.0
    for ev in groups:
        n = len(ev)
        counts = Counter(labels[e] for e in ev)
        for lab, k in counts.items():
            attack = lab != BACKGROUND
            if n > 1:
                p_sum += k * ((k - 1) / (n - 1) if attack else 0.0)
                p_n += k
            if attack and camp_total[lab] > 1:
                r_sum += k * (k - 1) / (camp_total[lab] - 1)
    r_n = sum(k for k in camp_total.values() if k > 1)
    precision = p_sum / p_n if p_n else None
    recall = r_sum / r_n if r_n else None
    if recall is None:
        f1 = None
    elif precision is None:
        f1 = 0.0  # nothing linked although there was something to link
    else:
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"bcubed_precision": precision, "bcubed_recall": recall, "bcubed_f1": f1}


def campaign_f1(groups: list[list[str]], labels: dict[str, str], camp_total: Counter) -> float | None:
    """Mean over true campaigns of the best set-F1 with any one group; an unfound campaign scores 0."""
    if not camp_total:
        return None
    best = {c: 0.0 for c in camp_total}
    for ev in groups:
        for lab, k in Counter(labels[e] for e in ev).items():
            if lab != BACKGROUND:
                best[lab] = max(best[lab], 2 * k / (len(ev) + camp_total[lab]))
    return sum(best.values()) / len(best)


def calibration(groups: list[dict]) -> dict:
    """ECE and Brier over predicted groups pooled across windows."""
    if not groups:
        return {"ece": None, "brier": None, "bins": []}
    bins = [[] for _ in range(N_BINS)]
    for g in groups:
        bins[min(int(g["confidence"] * N_BINS), N_BINS - 1)].append(g)
    ece, out = 0.0, []
    for i, b in enumerate(bins):
        if not b:
            continue
        conf = sum(g["confidence"] for g in b) / len(b)
        acc = sum(g["correct"] for g in b) / len(b)
        ece += len(b) / len(groups) * abs(conf - acc)
        out.append({"bin": f"{i / N_BINS:.1f}-{(i + 1) / N_BINS:.1f}", "n": len(b),
                    "mean_confidence": conf, "accuracy": acc})
    brier = sum((g["confidence"] - g["correct"]) ** 2 for g in groups) / len(groups)
    return {"ece": ece, "brier": brier, "bins": out}


def citation_check(answer: dict, ids: set[str]) -> dict:
    """Every 16-hex id cited in a rationale must be a real event of the window (`invalid`). A real id cited in one
    group's rationale but placed in another group is `misplaced`: the explanation does not match the grouping."""
    cited = bad = misplaced = 0
    owner = {e: g.get("group_id") for g in answer.get("groups", []) for e in g.get("event_ids", [])}
    for g in answer.get("groups", []):
        for e in ID_RE.findall(g.get("rationale", "") or ""):
            cited += 1
            if e not in ids:
                bad += 1
            elif e in owner and owner[e] != g.get("group_id"):
                misplaced += 1
    return {"cited": cited, "invalid": bad, "misplaced": misplaced}


def read_usage(path: Path) -> dict:
    """Hermes usage-file layout is not fixed, so sum whatever numeric cost/token fields exist."""
    try:
        return usage_from_obj(json.loads(path.read_text()))
    except (OSError, ValueError):
        return {}


def usage_from_obj(d) -> dict:
    flat = {}

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k.lower())
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            flat[key] = flat.get(key, 0) + x

    walk(d)
    cost = next((flat[k] for k in ("cost_usd", "total_cost", "cost", "estimated_cost") if k in flat), None)
    if cost is None and isinstance(d, dict):  # Hermes' own session usage file (lead mode, 2026-12-05): the
        tot = d.get("total_including_auxiliary")  # flat walk would add the nested auxiliary copies twice
        v = tot.get("estimated_cost_usd") if isinstance(tot, dict) else None
        v = d.get("estimated_cost_usd") if v is None else v
        cost = v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    toks = {k: int(v) for k, v in flat.items() if "token" in k}
    return {"cost_usd": cost, "tokens": toks}


def dataset_of(path: Path) -> str:
    """The `dataset` field of the window manifest when it has one (the external datasets in
    /data/ext_datasets/<name>). Otherwise from the window file, not the ground truth: AIT-ADS windows
    hold only wazuh and aminer alerts; StealthCup windows add network/OT/endpoint detectors."""
    man = path.parent.parent / "manifest.json"
    if man.exists():
        ds = json.loads(man.read_text()).get("dataset")
        if ds:
            return ds
    dets = {json.loads(l)["detector"] for l in path.read_text().splitlines() if l.strip()}
    return "ait-ads" if dets <= {"wazuh", "aminer"} else "stealthcup"


def deferral(groups: list[dict], thresholds=(0.0, 0.3, 0.5, 0.7, 0.8, 0.9)) -> list[dict]:
    """Human-on-the-loop view: if groups below a confidence threshold go to an analyst, how much is handled
    automatically, and how pure is what is accepted? `deferred` is the share of groups sent to a human."""
    out = []
    for t in thresholds:
        kept = [g for g in groups if g["confidence"] >= t]
        n_ev = sum(g["n"] for g in kept)
        out.append({"threshold": t, "deferred": 1 - len(kept) / len(groups) if groups else None,
                    "groups_kept": len(kept),
                    "purity_kept": sum(g["purity"] * g["n"] for g in kept) / n_ev if n_ev else None,
                    "correct_kept": sum(g["correct"] for g in kept) / len(kept) if kept else None})
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def boot_ci(values: list[float], n_boot=N_BOOT, seed=0):
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    n = len(values)
    ms = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1]


def score_run(run_dir: Path, split: str, data_dir: Path = DATA_DIR) -> dict:
    pred_files = sorted((run_dir / "predictions").glob("*.json"))
    if not pred_files:
        raise SystemExit(f"no predictions in {run_dir}/predictions")
    per_window, all_groups = {}, []
    cites = Counter()
    cost = 0.0
    cost_seen = False
    for pf in pred_files:
        pred = json.loads(pf.read_text())
        w = pred["window_id"]
        ids = load_jsonl_ids(data_dir / "windows" / split / f"{w}.jsonl")
        labels = json.loads((data_dir / "truth" / split / f"{w}.json").read_text())["labels"]
        check_prediction(pred, set(ids))
        res = score_window(pred, ids, labels)
        res["dataset"] = dataset_of(data_dir / "windows" / split / f"{w}.jsonl")
        all_groups += res["groups"]
        ans = run_dir / "work" / w / "answer.json"
        if ans.exists():
            c = citation_check(json.loads(ans.read_text()), set(ids))
            res["citations"] = c
            cites.update(c)
        u = read_usage(run_dir / "usage" / f"{w}.json")
        if u.get("cost_usd") is None:  # kanban runs write one board-level file per window
            u = read_usage(run_dir / "usage" / f"{w}.board.json")
        if u.get("cost_usd") is not None:
            res["cost_usd"] = u["cost_usd"]
            cost += u["cost_usd"]
            cost_seen = True
        per_window[w] = res

    summary = {}
    for m in METRICS:
        vals = [r[m] for r in per_window.values() if r[m] is not None]
        lo, hi = boot_ci(vals)
        summary[m] = {"mean": mean(vals), "ci95": [lo, hi], "n_windows": len(vals)}
    by_dataset = {}
    for ds in sorted({r["dataset"] for r in per_window.values()}):
        rows = [r for r in per_window.values() if r["dataset"] == ds]
        by_dataset[ds] = {"n_windows": len(rows), **{m: mean([r[m] for r in rows]) for m in
                                                     ("f1", "precision", "recall", "purity", "fcr", "recovery", "noise_rate",
                                                      "bcubed_f1", "campaign_f1", "dominance")}}
    out = {"run": run_dir.name, "split": split, "n_windows": len(per_window), "summary": summary,
           "by_dataset": by_dataset, "calibration": calibration(all_groups), "deferral": deferral(all_groups),
           "per_window": per_window}
    if cites:
        out["citations"] = {"cited": cites["cited"], "invalid": cites["invalid"], "misplaced": cites["misplaced"],
                            "invalid_rate": cites["invalid"] / cites["cited"] if cites["cited"] else None,
                            "misplaced_rate": cites["misplaced"] / cites["cited"] if cites["cited"] else None}
    if cost_seen:
        out["cost"] = {"total_usd": cost, "per_window_usd": cost / len(per_window)}
    info = run_dir / "run.json"
    if info.exists():
        out["run_info"] = json.loads(info.read_text())
    return out


def compare(a: dict, b: dict, metric="f1", n_boot=N_BOOT, seed=0) -> dict:
    """Paired bootstrap over windows scored in both runs: mean(a - b) with a 95% CI."""
    common = sorted(w for w in a["per_window"] if w in b["per_window"]
                    and a["per_window"][w][metric] is not None and b["per_window"][w][metric] is not None)
    diffs = [a["per_window"][w][metric] - b["per_window"][w][metric] for w in common]
    lo, hi = boot_ci(diffs, n_boot, seed)
    return {"metric": metric, "a": a["run"], "b": b["run"], "n_windows": len(common),
            "mean_diff": mean(diffs), "ci95": [lo, hi],
            "a_beats_b": lo is not None and lo > 0}


def fmt(x, nd=3):
    return "    -" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def print_report(r: dict) -> None:
    print(f"run {r['run']}  split {r['split']}  windows {r['n_windows']}")
    print(f"{'metric':<17}{'mean':>8}   95% CI")
    for m, s in r["summary"].items():
        lo, hi = s["ci95"]
        print(f"{m:<17}{fmt(s['mean']):>8}   [{fmt(lo)}, {fmt(hi)}]  (n={s['n_windows']})")
    c = r["calibration"]
    print(f"calibration  ECE {fmt(c['ece'])}  Brier {fmt(c['brier'])}")
    for b in c["bins"]:
        print(f"  conf {b['bin']}  n={b['n']:<3} mean_conf {b['mean_confidence']:.2f}  correct {b['accuracy']:.2f}")
    for ds, v in r["by_dataset"].items():
        print(f"  {ds:<11} n={v['n_windows']:<3} F1 {fmt(v['f1'])}  P {fmt(v['precision'])}  R {fmt(v['recall'])}  "
              f"FCR {fmt(v['fcr'])}  noise {fmt(v['noise_rate'])}  B3-F1 {fmt(v['bcubed_f1'])}  "
              f"campaign-F1 {fmt(v['campaign_f1'])}  dominance {fmt(v['dominance'])}")
    print("deferral     threshold  deferred  purity_kept")
    for d in r["deferral"]:
        print(f"             {d['threshold']:<9}  {fmt(d['deferred'])}     {fmt(d['purity_kept'])}")
    if "citations" in r:
        k = r["citations"]
        print(f"citations    {k['cited']} cited, {k['invalid']} invalid, {k['misplaced']} in another group")
    if "cost" in r:
        print(f"cost         ${r['cost']['total_usd']:.2f} total, ${r['cost']['per_window_usd']:.2f}/window")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--compare", type=Path, help="another run dir: paired bootstrap of this run minus that one")
    ap.add_argument("--metric", default="f1", choices=COMPARE_METRICS)
    ap.add_argument("--json", type=Path, help="write the full result here")
    a = ap.parse_args(argv)

    r = score_run(a.run_dir, a.split, a.data_dir)
    print_report(r)
    if a.compare:
        o = score_run(a.compare, a.split, a.data_dir)
        cmp = compare(r, o, a.metric)
        r["compare"] = cmp
        lo, hi = cmp["ci95"]
        print(f"\n{cmp['a']} minus {cmp['b']} on {cmp['metric']}: {fmt(cmp['mean_diff'])} "
              f"[{fmt(lo)}, {fmt(hi)}] over {cmp['n_windows']} windows"
              f" -> {'CI above 0' if cmp['a_beats_b'] else 'CI includes 0 or below'}")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
