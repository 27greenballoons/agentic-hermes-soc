"""Micro-clusters and the files the agents read. Plain code, no model calls.

Before any agent sees a window, code links alerts that share a host, source IP, destination IP or user
within GAP_S seconds (the shared-entity rule at a very short gap). The agents then work on clusters, never on
single alerts, and never split a cluster. Why: placing 300-500 alerts one by one is where single-call designs
lose recall and fail validation (ACE condition 2 failed test-029 and test-042 twice); the 30 s gap is the one
ACE fixed after its own 15/30/60 s check (EXP-3). This file is my own implementation.

Files written to a window's work folder by `prepare`:
    clusters.json       [{"id":"k1","event_ids":[...],...}]   membership, used to expand answers
    signatures.json     distinct (detector, rule) pairs with an example: what the Analyst labels
    addresses.json      every host and IP, with how often it is a source / destination / host
    cluster_table.txt   one line per cluster, without the Analyst's labels
After the Analyst card, `annotate` reads annotations.json and writes annotated_table.txt (what the
Correlator and Lead read). The ATT&CK label is per rule signature, not per alert.

    python clusters.py --ceiling --split dev      # best F1 any grouping of the clusters could reach (dev only)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from common import DATA_DIR, read_window, write_json

GAP_S = 30
CLUSTER_FIELDS = ("host", "src_ip", "dst_ip", "user")
IGNORED = {None, "", "0.0.0.0", "127.0.0.1", "::1", "-"}
ROLES = ("attacker", "target", "infrastructure", "unknown")
MAX_LIST = 4      # values shown per field in a table line
EXAMPLE_CHARS = 200


def epoch(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def link_groups(alerts: list[dict], gap_s: float, fields=CLUSTER_FIELDS) -> list[list[str]]:
    """Union-find: an alert joins the previous alert that carried the same value in the same field, if that
    alert is at most gap_s seconds earlier. Groups are the connected components (singletons included)."""
    parent = {a["event_id"]: a["event_id"] for a in alerts}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    last: dict[tuple, tuple[float, str]] = {}
    for a in sorted(alerts, key=lambda a: (epoch(a["ts"]), a["event_id"])):
        t = epoch(a["ts"])
        for f in fields:
            v = a.get(f)
            if v in IGNORED:
                continue
            if (f, v) in last and t - last[(f, v)][0] <= gap_s:
                parent[find(a["event_id"])] = find(last[(f, v)][1])
            last[(f, v)] = (t, a["event_id"])
    comps: dict[str, list[str]] = {}
    for a in alerts:
        comps.setdefault(find(a["event_id"]), []).append(a["event_id"])
    return list(comps.values())


def sig_key(a: dict) -> tuple:
    return (a["detector"], str(a["rule_id"]))


def signatures(alerts: list[dict]) -> list[dict]:
    """Distinct (detector, rule_id) pairs in order of first appearance, numbered s1..sN."""
    out, index = [], {}
    for a in sorted(alerts, key=lambda a: (epoch(a["ts"]), a["event_id"])):
        k = sig_key(a)
        if k not in index:
            index[k] = len(out)
            out.append({"sig": f"s{len(out) + 1}", "detector": a["detector"], "rule_id": str(a["rule_id"]),
                        "rule_desc": a.get("rule_desc"), "level": a.get("level"), "alerts": 0,
                        "example_event_id": a["event_id"],
                        "example_message": (a.get("message") or "")[:EXAMPLE_CHARS]})
        out[index[k]]["alerts"] += 1
    return out


def addresses(alerts: list[dict], sigs: list[dict]) -> list[dict]:
    """Every host / IP value with counts by field and the signatures it appears in as a source or destination."""
    sid = {(s["detector"], s["rule_id"]): s["sig"] for s in sigs}
    rows: dict[str, dict] = {}
    for a in alerts:
        for f, col in (("src_ip", "as_source"), ("dst_ip", "as_destination"), ("host", "as_host")):
            v = a.get(f)
            if v in IGNORED:
                continue
            r = rows.setdefault(v, {"value": v, "as_source": 0, "as_destination": 0, "as_host": 0,
                                    "source_sigs": Counter(), "destination_sigs": Counter(),
                                    "host_sigs": Counter(), "peers": set()})
            r[col] += 1
            key = {"src_ip": "source_sigs", "dst_ip": "destination_sigs", "host": "host_sigs"}[f]
            r[key][sid[sig_key(a)]] += 1
            r["peers"].update(a.get(g) for g in ("src_ip", "dst_ip", "host") if a.get(g) not in IGNORED and a.get(g) != v)
    out = []
    for r in sorted(rows.values(), key=lambda r: -(r["as_source"] + r["as_destination"] + r["as_host"])):
        for k in ("source_sigs", "destination_sigs", "host_sigs"):
            r[k] = [s for s, _ in r[k].most_common(3)]
        r["distinct_peers"] = len(r.pop("peers"))
        out.append(r)
    return out


def build_clusters(alerts: list[dict], gap_s: float = GAP_S) -> list[dict]:
    by_id = {a["event_id"]: a for a in alerts}
    sigs = signatures(alerts)
    sid = {(s["detector"], s["rule_id"]): s["sig"] for s in sigs}
    groups = [sorted(g, key=lambda e: (epoch(by_id[e]["ts"]), e)) for g in link_groups(alerts, gap_s)]
    groups.sort(key=lambda g: (epoch(by_id[g[0]]["ts"]), g[0]))
    out = []
    for i, g in enumerate(groups):
        rows = [by_id[e] for e in g]

        def vals(field):
            c = Counter(r.get(field) for r in rows if r.get(field) not in IGNORED)
            return [v for v, _ in c.most_common()]
        out.append({"id": f"k{i + 1}", "event_ids": g, "n": len(g), "start": rows[0]["ts"], "end": rows[-1]["ts"],
                    "detectors": sorted({r["detector"] for r in rows}),
                    "hosts": vals("host"), "src_ips": vals("src_ip"), "dst_ips": vals("dst_ip"),
                    "users": vals("user"), "processes": vals("process"),
                    "sigs": Counter(sid[sig_key(r)] for r in rows).most_common()})
    return out


# ATT&CK tactic order (Enterprise, then ICS-only tactics at their usual place). Unknown tactics get no stage.
TACTIC_ORDER = ["reconnaissance", "resource-development", "initial-access", "execution", "persistence",
                "privilege-escalation", "defense-evasion", "evasion", "credential-access", "discovery",
                "lateral-movement", "collection", "command-and-control", "inhibit-response-function",
                "impair-process-control", "exfiltration", "impact"]
EARLY = {"reconnaissance", "resource-development", "initial-access"}


def _stage(tactic) -> int | None:
    t = str(tactic or "").strip().lower().replace(" ", "-").replace("_", "-")
    return TACTIC_ORDER.index(t) if t in TACTIC_ORDER else None


def restarts(clusters: list[dict], ann: dict, roles: bool = True) -> dict[str, list[str]]:
    """Code hint for the agents: clusters where a source returns to reconnaissance / initial access after it was
    already seen in later-stage activity (execution or later). Sources are attacker-role addresses when roles are
    used, else source IPs. Noise-labelled rules are ignored. Pure kill-chain order; no dataset knowledge."""
    sig_ann = (ann or {}).get("signatures", {})
    by_addr = (ann or {}).get("addresses", {})
    exec_stage = TACTIC_ORDER.index("execution")
    latest: dict[str, int] = {}
    out: dict[str, list[str]] = {}
    for c in sorted(clusters, key=lambda c: (epoch(c["start"]), c["id"])):
        tactics = [sig_ann[s].get("tactic") for s, _ in c["sigs"]
                   if s in sig_ann and not sig_ann[s].get("noise")]
        stages = [x for x in (_stage(t) for t in tactics) if x is not None]
        if not stages:
            continue
        early = any(TACTIC_ORDER[x] in EARLY for x in stages)
        if roles:
            addrs = list(dict.fromkeys(c["src_ips"] + c["dst_ips"] + c["hosts"]))
            sources = [a for a in addrs if by_addr.get(a) == "attacker"]
        else:
            sources = c["src_ips"]
        for src in sources:
            if early and latest.get(src, -1) >= exec_stage:
                out.setdefault(c["id"], []).append(src)
            latest[src] = max(latest.get(src, -1), max(stages))
    return out


def _short(ts: str) -> str:
    return datetime.fromtimestamp(epoch(ts), tz=timezone.utc).strftime("%m-%d %H:%M:%S")


def _lst(xs) -> str:
    xs = list(xs)
    return ",".join(map(str, xs[:MAX_LIST])) + (f",+{len(xs) - MAX_LIST}" if len(xs) > MAX_LIST else "")


def table(clusters: list[dict], ann: dict | None = None, roles: bool = True) -> str:
    """One line per cluster. With annotations, addresses are split by role and rules carry technique/noise.
    roles=False (the D_noroles ablation) keeps the signature labels but shows addresses as src / dst / host."""
    sig_ann = (ann or {}).get("signatures", {})
    by_addr = (ann or {}).get("addresses", {})
    split_roles = bool(ann) and roles
    flags = restarts(clusters, ann, roles) if ann else {}
    lines = [f"# {len(clusters)} clusters. Columns: id | time span (UTC) | alerts | detectors | addresses"
             + (" by role (attacker / target / infra / other)" if split_roles else " (src / dst / host)" if ann else "")
             + " | users | rules (sig x count" + (", technique, tactic, noise" if ann else "") + ") | example event_id"]
    for c in clusters:
        addrs = list(dict.fromkeys(c["src_ips"] + c["dst_ips"] + c["hosts"]))
        if split_roles:
            by_role = {r: [a for a in addrs if by_addr.get(a, "unknown") == r] for r in ROLES}
            addr_txt = (f"attacker: {_lst(by_role['attacker']) or '-'} / target: {_lst(by_role['target']) or '-'}"
                        f" / infra: {_lst(by_role['infrastructure']) or '-'} / other: {_lst(by_role['unknown']) or '-'}")
        else:
            addr_txt = f"src: {_lst(c['src_ips']) or '-'} / dst: {_lst(c['dst_ips']) or '-'} / host: {_lst(c['hosts']) or '-'}"
        rules = []
        noise = 0
        for s, k in c["sigs"][:MAX_LIST]:
            a = sig_ann.get(s)
            if a:
                tag = ",".join(x for x in (a.get("technique"), a.get("tactic"), "noise" if a.get("noise") else None) if x)
                rules.append(f"{s} x{k}" + (f" ({tag})" if tag else ""))
            else:
                rules.append(f"{s} x{k}")
        if ann:
            noise = sum(k for s, k in c["sigs"] if sig_ann.get(s, {}).get("noise"))
        more = f" +{len(c['sigs']) - MAX_LIST} more" if len(c["sigs"]) > MAX_LIST else ""
        span = _short(c["start"]) + ("" if c["start"] == c["end"] else "-" + _short(c["end"])[6:])
        lines.append(f"{c['id']} | {span} | {c['n']} | {_lst(c['detectors'])} | {addr_txt} | "
                     f"users: {_lst(c['users']) or '-'} | {'; '.join(rules)}{more}"
                     + (f" | noise {noise}/{c['n']}" if ann else "")
                     + (f" | restart: {_lst(flags[c['id']])}" if c["id"] in flags else "")
                     + f" | e.g. {c['event_ids'][0]}")
    return "\n".join(lines) + "\n"


def prepare(work: Path, alerts: list[dict], gap_s: float = GAP_S) -> dict:
    """Write the code-built files for one window. Returns counts."""
    work.mkdir(parents=True, exist_ok=True)
    sigs = signatures(alerts)
    cl = build_clusters(alerts, gap_s)
    write_json(work / "clusters.json", cl)
    write_json(work / "signatures.json", sigs)
    write_json(work / "addresses.json", addresses(alerts, sigs))
    (work / "cluster_table.txt").write_text(table(cl))
    return {"clusters": len(cl), "signatures": len(sigs)}


def clean_annotations(raw: dict, work: Path, roles: bool = True) -> tuple[dict, dict]:
    """Keep only known signatures and addresses with valid values; count every repair. roles=False ignores any
    address roles (D_noroles) and counts no address repairs."""
    sigs = {s["sig"] for s in json.loads((work / "signatures.json").read_text())}
    addrs = {a["value"] for a in json.loads((work / "addresses.json").read_text())}
    rep = {"unknown_sigs": 0, "unknown_addresses": 0, "bad_roles": 0, "unlabelled_sigs": 0, "unlabelled_addresses": 0}
    s_out, a_out = {}, {}
    for s in raw.get("signatures", []) or []:
        k = s.get("sig")
        if k not in sigs:
            rep["unknown_sigs"] += 1
            continue
        s_out[k] = {"technique": s.get("technique") or None, "tactic": s.get("tactic") or None,
                    "noise": bool(s.get("noise"))}
    for a in (raw.get("addresses", []) or []) if roles else []:
        v = a.get("value")
        if v not in addrs:
            rep["unknown_addresses"] += 1
            continue
        role = a.get("role")
        if role not in ROLES:
            rep["bad_roles"] += 1
            role = "unknown"
        a_out[v] = role
    rep["unlabelled_sigs"] = len(sigs - set(s_out))
    rep["unlabelled_addresses"] = len(addrs - set(a_out)) if roles else 0
    return {"signatures": s_out, "addresses": a_out}, rep


def annotate(work: Path, roles: bool = True) -> dict:
    """Join the Analyst's annotations.json onto the cluster table -> annotated_table.txt. If the Analyst's file is
    missing or unreadable, the table is written without labels and the repair says so (the window still runs)."""
    cl = json.loads((work / "clusters.json").read_text())
    try:
        raw = json.loads((work / "annotations.json").read_text())
        ann, rep = clean_annotations(raw, work, roles)
        rep["annotations_missing"] = 0
    except (OSError, ValueError):
        ann, rep = {"signatures": {}, "addresses": {}}, {"annotations_missing": 1}
    write_json(work / "annotations_clean.json", ann)
    (work / "annotated_table.txt").write_text(table(cl, ann, roles))
    write_json(work / "annotation_repairs.json", rep)
    return rep


def expand(groups: list[dict], clusters: list[dict]) -> tuple[list[dict], dict]:
    """Turn groups of cluster ids into groups of event ids. A cluster goes to the first group that names it.
    A group given as event_ids (no "clusters" key) passes through for clean_groups to check."""
    members = {c["id"]: c["event_ids"] for c in clusters}
    rep = {"unknown_clusters": 0, "duplicate_clusters": 0}
    seen, out = set(), []
    for g in groups:
        if "clusters" not in g:
            out.append(g)
            continue
        ev, kept = [], []
        for k in g.get("clusters") or []:
            k = str(k)
            if k not in members:
                rep["unknown_clusters"] += 1
            elif k in seen:
                rep["duplicate_clusters"] += 1
            else:
                seen.add(k)
                kept.append(k)
                ev += members[k]
        out.append({**{x: y for x, y in g.items() if x != "clusters"}, "event_ids": ev, "clusters": kept})
    return out, rep


def assignment(groups: list[dict]) -> dict[str, str]:
    """cluster id -> group id, for comparing two answers (e.g. the last Correlator file vs the Lead's final)."""
    out = {}
    for g in groups:
        for k in g.get("clusters") or []:
            out.setdefault(str(k), str(g.get("group_id")))
    return out


def moved_clusters(a: list[dict], b: list[dict]) -> int:
    """How many clusters are grouped differently in b than in a (partition comparison, ignores group names)."""
    pa, pb = assignment(a), assignment(b)
    sets_a = {}
    for k, g in pa.items():
        sets_a.setdefault(g, set()).add(k)
    sets_b = {}
    for k, g in pb.items():
        sets_b.setdefault(g, set()).add(k)
    key_a = {k: frozenset(sets_a[g]) for k, g in pa.items()}
    key_b = {k: frozenset(sets_b[g]) for k, g in pb.items()}
    return sum(1 for k in set(key_a) | set(key_b) if key_a.get(k) != key_b.get(k))


def ceiling(split: str = "dev") -> dict:
    """Best grouping the clusters allow: each cluster goes to its majority label, background clusters stay out."""
    import hscore
    if split != "dev":
        raise SystemExit("the ceiling reads truth labels; dev only")
    rows = {}
    for p in sorted((DATA_DIR / "windows" / split).glob("*.jsonl")):
        w = p.stem
        alerts = read_window(w)
        labels = json.loads((DATA_DIR / "truth" / split / f"{w}.json").read_text())["labels"]
        cl = build_clusters(alerts)
        by_camp: dict[str, list[str]] = {}
        pure = 0
        for c in cl:
            lab = Counter(labels[e] for e in c["event_ids"])
            maj, k = lab.most_common(1)[0]
            pure += k
            if maj != hscore.BACKGROUND:
                by_camp.setdefault(maj, []).extend(c["event_ids"])
        pred = {"window_id": w, "groups": [{"group_id": c, "event_ids": ev, "confidence": 1.0}
                                           for c, ev in by_camp.items()]}
        r = hscore.score_window(pred, [a["event_id"] for a in alerts], labels)
        rows[w] = {"dataset": hscore.dataset_of(p), "clusters": len(cl), "cluster_purity": pure / len(alerts),
                   "ceiling_f1": r["f1"]}
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ceiling", action="store_true")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--window", help="print one window's cluster table (no labels)")
    ap.add_argument("--annotate", type=Path, help="work folder: join annotations.json onto the cluster table")
    ap.add_argument("--no-roles", action="store_true", help="with --annotate: ignore address roles (D_noroles)")
    a = ap.parse_args(argv)
    if a.annotate:
        print(json.dumps(annotate(a.annotate, roles=not a.no_roles)))
        return 0
    if a.window:
        print(table(build_clusters(read_window(a.window))))
        return 0
    if a.ceiling:
        rows = ceiling(a.split)
        for ds in sorted({r["dataset"] for r in rows.values()}):
            rr = [r for r in rows.values() if r["dataset"] == ds]
            m = lambda k: sum(r[k] for r in rr) / len(rr)
            print(f"{ds:<11} windows {len(rr)}  clusters/window {m('clusters'):.0f}  "
                  f"alert-weighted cluster purity {m('cluster_purity'):.3f}  ceiling F1 {m('ceiling_f1'):.3f}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
