"""The three-agent team as code, in four modes. All call agents through a Caller, so they can be replayed offline.
Every mode works on code-built micro-clusters (clusters.py): the Analyst labels rule signatures and address roles,
the Correlator and Lead group cluster ids, and code expands clusters back to event ids.

    lead          the Lead delegates to the Analyst and Correlator itself (the plan's design)
    fixed         code calls Analyst -> Correlator, then the Lead reviews (up to --rounds) and scores confidence
    fixed-noreview  same, but the Lead only scores confidence: no feedback to the Correlator (H3 control)
    nolead        Analyst -> Correlator only, constant confidence 0.5 (no Lead at all)
"""
from __future__ import annotations

import json
from pathlib import Path

import clusters
from common import HERE, Caller, extract_json, read_window, write_json, write_prediction

MODES = ("lead", "fixed", "fixed-noreview", "nolead")
CONST_CONF = 0.5


def ask_json(caller: Caller, profile: str, prompt: str, usage: Path | None, raw_log: Path,
             retries: int = 1) -> dict:
    """Call an agent and parse its JSON. On a parse failure, ask once more for JSON only."""
    last = None
    for attempt in range(retries + 1):
        text = caller(profile, prompt if attempt == 0 else
                      prompt + "\n\nYour last reply was not valid JSON. Reply with the JSON object only.",
                      usage if attempt == 0 else (usage.with_suffix(f".retry{attempt}.json") if usage else None))
        with raw_log.open("a") as f:
            f.write(f"--- {profile} attempt {attempt}\n{text}\n")
        try:
            return extract_json(text)
        except ValueError as e:
            last = e
    raise ValueError(f"{profile}: {last}")


def clean_groups(groups: list[dict], valid: set[str], noise: set[str] = frozenset()) -> tuple[list[dict], dict]:
    """Drop unknown ids, keep the first group an event appears in, clamp confidence; count every repair."""
    rep = {"unknown_ids": 0, "duplicate_ids": 0, "empty_groups": 0, "bad_confidence": 0}
    seen, out = set(), []
    for i, g in enumerate(groups):
        ids = []
        for e in g.get("event_ids", []):
            if e not in valid:
                rep["unknown_ids"] += 1
            elif e in seen:
                rep["duplicate_ids"] += 1
            else:
                seen.add(e)
                ids.append(e)
        if not ids:
            rep["empty_groups"] += 1
            continue
        c = g.get("confidence", CONST_CONF)
        if not isinstance(c, (int, float)) or isinstance(c, bool) or not 0 <= c <= 1:
            rep["bad_confidence"] += 1
            c = min(1.0, max(0.0, c)) if isinstance(c, (int, float)) and not isinstance(c, bool) else CONST_CONF
        out.append({"group_id": str(g.get("group_id") or f"g{i + 1}"), "event_ids": ids,
                    "confidence": float(c), "rationale": g.get("rationale", "")})
    gids = [g["group_id"] for g in out]
    if len(set(gids)) != len(gids):  # duplicate labels from the model: renumber
        for i, g in enumerate(out):
            g["group_id"] = f"g{i + 1}"
    return out, rep


def run_team(window_id: str, run_dir: Path, mode: str, caller: Caller, rounds: int = 2,
             gap_s: float = clusters.GAP_S) -> dict:
    """Run one window. Writes runs/<id>/predictions/<w>.json and work/<w>/answer.json; returns the answer."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    alerts = read_window(window_id)
    valid = {a["event_id"] for a in alerts}
    work = run_dir / "work" / window_id
    work.mkdir(parents=True, exist_ok=True)
    src = work / "window.jsonl"
    src.write_text("".join(json.dumps(a) + "\n" for a in alerts))
    clusters.prepare(work, alerts, gap_s)
    cl = json.loads((work / "clusters.json").read_text())
    usage_dir = run_dir / "usage"
    raw = work / "raw.txt"
    delegations = []
    ann_rep = {}
    last_corr = None

    def u(stage):
        return usage_dir / f"{window_id}.{stage}.json"

    if mode == "lead":
        prompt = (f"Investigate window {window_id} ({len(alerts)} alerts, {len(cl)} clusters). Code has prepared, in "
                  f"{work}/: signatures.json and addresses.json (for the analyst to label into annotations.json), "
                  f"clusters.json and cluster_table.txt. After the analyst writes annotations.json, run "
                  f"`python3 {HERE / 'clusters.py'} --annotate {work}` to build annotated_table.txt, then have the "
                  f"correlator group clusters from it. Follow your procedure and return only the final JSON.")
        ans = ask_json(caller, "lead", prompt, u("lead"), raw)
        delegations = ans.get("delegations", [])
        rounds_used = ans.get("review_rounds")
        final = ans.get("groups", [])
    else:
        labels = ask_json(caller, "analyst",
                          f"Label the alert rules in {work}/signatures.json and the addresses in {work}/addresses.json "
                          f"as instructed. Return only the JSON.", u("analyst"), raw)
        write_json(work / "annotations.json", labels)
        ann_rep = clusters.annotate(work)
        delegations.append({"to": "analyst", "signatures": len(labels.get("signatures", []) or []),
                            "addresses": len(labels.get("addresses", []) or [])})
        table = f"{work}/annotated_table.txt (cluster membership: {work}/clusters.json)"

        def correlate(extra=""):
            return ask_json(caller, "correlator",
                            f"Read the cluster table in {table}. {extra}Return only the JSON.",
                            u(f"correlator{len(delegations)}"), raw)

        groups = correlate().get("groups", [])
        last_corr = groups
        delegations.append({"to": "correlator", "groups": len(groups)})
        rounds_used = 0
        if mode == "nolead":
            for g in groups:
                g["confidence"] = CONST_CONF
            final = groups
        else:
            max_rounds = 0 if mode == "fixed-noreview" else rounds
            while True:
                write_json(work / f"groups{rounds_used}.json", {"groups": groups})
                can_revise = rounds_used < max_rounds
                lead_prompt = (
                    f"Review these candidate campaigns for window {window_id}. Cluster table: {table}. "
                    f"Groups: {work}/groups{rounds_used}.json. "
                    + ("If a group is weak or unsupported, set verdict to \"revise\" and list it in feedback. "
                       if can_revise else "Do not request revisions; set verdict to \"accept\". ")
                    + "Score each group's confidence in [0,1]. Return only JSON: "
                      '{"verdict":"accept|revise","feedback":[{"group_id":"g1","issue":"..."}],'
                      '"groups":[{"group_id":"g1","clusters":["k1"],"confidence":0.8,"rationale":"..."}]}')
                review = ask_json(caller, "lead", lead_prompt, u(f"lead{rounds_used}"), raw)
                delegations.append({"to": "lead", "verdict": review.get("verdict")})
                groups = review.get("groups", groups)
                if review.get("verdict") != "revise" or not can_revise:
                    break
                rounds_used += 1
                fb = json.dumps(review.get("feedback", []))
                groups = correlate(f"The Lead sent feedback; revise only the groups it names: {fb}. ") \
                    .get("groups", groups)
                last_corr = groups
                delegations.append({"to": "correlator", "revision": rounds_used, "groups": len(groups)})
            final = groups

    expanded, crep = clusters.expand(final, cl)
    final_groups, repairs = clean_groups(expanded, valid)
    repairs.update(crep)
    repairs.update(ann_rep)
    review = None
    if mode in ("fixed", "fixed-noreview"):  # the Lead always reads the last Correlator answer in fixed order
        review = {"last_revision_reviewed": True,
                  "clusters_moved_by_lead": clusters.moved_clusters(clusters.expand(last_corr or [], cl)[0], expanded)}
    answer = {"groups": final_groups, "review_rounds": rounds_used, "delegations": delegations,
              "final_review": review, "repairs": repairs, "mode": mode}
    write_json(work / "answer.json", answer)
    write_prediction(run_dir / "predictions" / f"{window_id}.json", window_id, f"hermes-{mode}", final_groups, valid)
    return answer
