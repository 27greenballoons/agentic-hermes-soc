"""Offline replay tests: canned agent replies go through the real team code, parser, repairs and scorer.
No model is called. Run: python3 test_replay.py"""
import json
import tempfile
import unittest
from pathlib import Path

import batch
import clusters
import hscore
from common import extract_json, read_window
from team import run_team

W = "dev-001"
ALERTS = read_window(W)
IDS = [a["event_id"] for a in ALERTS]
CL = clusters.build_clusters(ALERTS)
KS = [c["id"] for c in CL]
SIZE = {c["id"]: c["n"] for c in CL}


class Fake:
    """Replies per profile in order; the last reply repeats. Records every call."""
    def __init__(self, **replies):
        self.replies = {k: list(v) if isinstance(v, list) else [v] for k, v in replies.items()}
        self.calls = []

    def __call__(self, profile, prompt, usage=None):
        self.calls.append(profile)
        q = self.replies[profile]
        return q.pop(0) if len(q) > 1 else q[0]


def tagged():
    """The Analyst's labels: every signature and address once."""
    sigs = clusters.signatures(ALERTS)
    return json.dumps({"signatures": [{"sig": x["sig"], "technique": "T1110", "tactic": "credential-access",
                                       "noise": False} for x in sigs],
                       "addresses": [{"value": a["value"], "role": "unknown"}
                                     for a in clusters.addresses(ALERTS, sigs)]})


def groups(*sets, conf=0.7):
    """Groups of cluster ids, as the Correlator and Lead return them."""
    return json.dumps({"groups": [{"group_id": f"g{i+1}", "clusters": s, "confidence": conf,
                                   "rationale": f"events {IDS[0]}"} for i, s in enumerate(sets)]})


def n_events(ks):
    return sum(SIZE[k] for k in ks)


class Replay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def pred(self):
        return json.loads((self.run / "predictions" / f"{W}.json").read_text())

    def test_fixed_happy_path_and_scorable(self):
        f = Fake(analyst="```json\n" + tagged() + "\n```", correlator=groups(KS[:10], KS[10:20]),
                 lead=json.dumps({"verdict": "accept", "groups": json.loads(groups(KS[:10], KS[10:20]))["groups"]}))
        ans = run_team(W, self.run, "fixed", f)
        self.assertEqual(f.calls, ["analyst", "correlator", "lead"])
        self.assertEqual(len(self.pred()["groups"]), 2)
        self.assertEqual(len(self.pred()["groups"][0]["event_ids"]), n_events(KS[:10]))
        self.assertEqual(ans["review_rounds"], 0)
        self.assertTrue((self.run / "work" / W / "annotated_table.txt").exists())
        self.assertEqual(ans["final_review"], {"last_revision_reviewed": True, "clusters_moved_by_lead": 0})
        res = hscore.score_run(self.run, "dev")
        self.assertEqual(res["n_windows"], 1)
        self.assertEqual(res["summary"]["n_groups"]["mean"], 2)

    def test_retry_after_malformed_json(self):
        f = Fake(analyst=["I think the alerts are mostly benign.", tagged()],
                 correlator=groups(KS[:5]), lead=json.dumps({"verdict": "accept", "groups": json.loads(groups(KS[:5]))["groups"]}))
        run_team(W, self.run, "fixed", f)
        self.assertEqual(f.calls.count("analyst"), 2)

    def test_garbage_forever_raises(self):
        f = Fake(analyst="no json here")
        with self.assertRaises(ValueError):
            run_team(W, self.run, "fixed", f)
        self.assertFalse((self.run / "predictions" / f"{W}.json").exists())

    def test_revision_loop(self):
        revise = json.dumps({"verdict": "revise", "feedback": [{"group_id": "g1", "issue": "weak"}],
                             "groups": json.loads(groups(KS[:5]))["groups"]})
        accept = json.dumps({"verdict": "accept", "groups": json.loads(groups(KS[:4]))["groups"]})
        f = Fake(analyst=tagged(), correlator=[groups(KS[:5]), groups(KS[:4])], lead=[revise, accept])
        ans = run_team(W, self.run, "fixed", f, rounds=2)
        self.assertEqual(f.calls, ["analyst", "correlator", "lead", "correlator", "lead"])
        self.assertEqual(ans["review_rounds"], 1)
        self.assertEqual(ans["final_review"]["clusters_moved_by_lead"], 0)  # Lead accepted the last revision as is

    def test_round_cap(self):
        revise = json.dumps({"verdict": "revise", "feedback": [], "groups": json.loads(groups(KS[:5]))["groups"]})
        f = Fake(analyst=tagged(), correlator=groups(KS[:5]), lead=revise)
        ans = run_team(W, self.run, "fixed", f, rounds=2)
        self.assertEqual(ans["review_rounds"], 2)
        self.assertEqual(f.calls.count("lead"), 3)  # initial review + 2 revisions, last one forced to accept
        self.assertEqual(f.calls.count("correlator"), 3)

    def test_noreview_never_revises(self):
        revise = json.dumps({"verdict": "revise", "feedback": [], "groups": json.loads(groups(KS[:5]))["groups"]})
        f = Fake(analyst=tagged(), correlator=groups(KS[:5]), lead=revise)
        ans = run_team(W, self.run, "fixed-noreview", f)
        self.assertEqual(ans["review_rounds"], 0)
        self.assertEqual(f.calls, ["analyst", "correlator", "lead"])

    def test_nolead_constant_confidence(self):
        f = Fake(analyst=tagged(), correlator=groups(KS[:5], conf=0.99))
        run_team(W, self.run, "nolead", f)
        self.assertNotIn("lead", f.calls)
        self.assertEqual({g["confidence"] for g in self.pred()["groups"]}, {0.5})

    def test_dirty_groups_are_repaired_and_counted(self):
        dirty = json.dumps({"groups": [
            {"group_id": "g1", "event_ids": IDS[:3] + ["deadbeefdeadbeef"], "confidence": 1.7},
            {"group_id": "g1", "event_ids": [IDS[0], IDS[3]], "confidence": 0.4},
            {"group_id": "g3", "event_ids": ["ffffffffffffffff"], "confidence": 0.4}]})
        f = Fake(lead=dirty)
        ans = run_team(W, self.run, "lead", f)
        r = ans["repairs"]
        self.assertEqual((r["unknown_ids"], r["duplicate_ids"], r["empty_groups"], r["bad_confidence"]), (2, 1, 1, 1))
        p = self.pred()
        self.assertEqual(len(p["groups"]), 2)
        self.assertEqual(len({g["group_id"] for g in p["groups"]}), 2)
        self.assertTrue(all(0 <= g["confidence"] <= 1 for g in p["groups"]))

    def test_cluster_repairs(self):
        bad = json.dumps({"verdict": "accept", "groups": [
            {"group_id": "g1", "clusters": [KS[0], KS[1], "k9999"], "confidence": 0.6},
            {"group_id": "g2", "clusters": [KS[1], KS[2]], "confidence": 0.6}]})
        f = Fake(analyst=tagged(), correlator=groups(KS[:3]), lead=bad)
        ans = run_team(W, self.run, "fixed", f)
        self.assertEqual((ans["repairs"]["unknown_clusters"], ans["repairs"]["duplicate_clusters"]), (1, 1))
        got = [set(g["event_ids"]) for g in self.pred()["groups"]]
        members = {c["id"]: set(c["event_ids"]) for c in CL}
        self.assertEqual(got, [members[KS[0]] | members[KS[1]], members[KS[2]]])
        self.assertEqual(ans["final_review"]["clusters_moved_by_lead"], 3)

    def test_bad_analyst_labels_are_counted(self):
        labels = json.loads(tagged())
        labels["signatures"] = labels["signatures"][:-1] + [{"sig": "s999", "noise": True}]
        labels["addresses"][0]["role"] = "villain"
        f = Fake(analyst=json.dumps(labels), correlator=groups(KS[:2]),
                 lead=json.dumps({"verdict": "accept", "groups": json.loads(groups(KS[:2]))["groups"]}))
        ans = run_team(W, self.run, "fixed", f)
        r = ans["repairs"]
        self.assertEqual((r["unknown_sigs"], r["unlabelled_sigs"], r["bad_roles"]), (1, 1, 1))

    def test_lead_mode_prose_wrapped(self):
        body = json.dumps({"groups": json.loads(groups(KS[:6]))["groups"], "review_rounds": 1,
                           "delegations": [{"to": "analyst", "note": "x"}]})
        f = Fake(lead=f"Here is my final answer:\n```json\n{body}\n```\nLet me know.")
        ans = run_team(W, self.run, "lead", f)
        self.assertEqual(ans["review_rounds"], 1)
        self.assertEqual(f.calls, ["lead"])

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            run_team(W, self.run, "bogus", Fake())


class Parsing(unittest.TestCase):
    def test_extract_json_cases(self):
        self.assertEqual(extract_json('x {"a": {"b": 1}} y'), {"a": {"b": 1}})
        self.assertEqual(extract_json('{"s": "a } brace"} tail'), {"s": "a } brace"})
        self.assertEqual(extract_json('```json\n{"k": [1,2]}\n```'), {"k": [1, 2]})
        self.assertEqual(extract_json('{bad} then {"ok": 1}'), {"ok": 1})
        with self.assertRaises(ValueError):
            extract_json("nothing")


class Guards(unittest.TestCase):
    def test_window_with_label_field_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "windows" / "dev").mkdir(parents=True)
            row = dict(ALERTS[0], campaign="c1")
            (Path(d) / "windows" / "dev" / "dev-001.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                read_window("dev-001", data_dir=Path(d))

    def test_run_cost_flags_missing_cost(self):
        with tempfile.TemporaryDirectory() as d:
            u = Path(d) / "usage"
            u.mkdir()
            (u / "a.json").write_text(json.dumps({"cost_usd": 0.25}))
            self.assertEqual(batch.run_cost(Path(d)), (0.25, True))
            (u / "b.json").write_text(json.dumps({"input_tokens": 5}))
            self.assertEqual(batch.run_cost(Path(d)), (0.25, False))


if __name__ == "__main__":
    unittest.main()
