"""Kanban board tests on a throwaway Hermes home: cards are created and read back, nothing is dispatched,
no model is called. The first run builds .testhome (a few seconds). Run: python3 test_kanban.py"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import clusters
import common
import kanban_runner as kr
from common import HERE, apply_models, make_fresh_home, read_window

HOME = HERE / ".testhome"
CFG = json.loads((HERE / "configs" / "experiments.json").read_text())
W = "dev-001"


@unittest.skipUnless(shutil.which("hermes"), "hermes not installed")
class Kanban(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HOME.exists():
            make_fresh_home(HOME)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.name = f"t{self.id().split('.')[-1]}{id(self) % 9999}"
        self.board = kr.Board(HOME, self.name)
        self.board.init()

    def tearDown(self):
        self.tmp.cleanup()

    def tasks(self):
        return {t["assignee"]: t for t in kr.window_tasks(self.board, W)}

    def test_plan_makes_chain_with_pinned_models(self):
        cond = CFG["conditions"]["H1_main"]
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        t = self.tasks()
        self.assertEqual(set(t), {"analyst", "correlator", "lead"})
        self.assertEqual(t["analyst"]["model_override"], CFG["models"]["analyst"])
        self.assertEqual(t["lead"]["model_override"], CFG["models"]["lead"])
        self.assertEqual(t["analyst"]["status"], "ready")
        self.assertEqual({t["correlator"]["status"], t["lead"]["status"]}, {"todo"})  # gated by parents

    def test_samemodel_override(self):
        cond = CFG["conditions"]["D_samemodel"]
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        self.assertEqual({t["model_override"] for t in self.tasks().values()}, {"x-ai/grok-4.3"})

    def test_plan_is_idempotent(self):
        cond = CFG["conditions"]["H1_main"]
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        self.assertEqual(len(kr.window_tasks(self.board, W)), 3)

    def test_noreview_body_forbids_revisions(self):
        b = kr.card_bodies(W, Path("/x"), 0)["lead"]
        self.assertIn("Do not request revisions", b)
        self.assertIn("up to 2 revision", kr.card_bodies(W, Path("/x"), 2)["lead"])
        bodies = kr.card_bodies(W, Path("/x"), 2)
        self.assertIn("signatures.json", bodies["analyst"])
        self.assertIn("annotated_table.txt", bodies["correlator"])
        self.assertIn("annotated_table.txt", bodies["lead"])

    def test_noroles_bodies(self):
        b = kr.card_bodies(W, Path("/x"), 2, roles=False)
        self.assertIn("signatures only", b["analyst"])
        self.assertIn('"addresses":[]', b["analyst"])
        self.assertNotIn("addresses.json", b["analyst"])
        for k in ("correlator", "lead"):
            self.assertIn("no address roles", b[k])
        self.assertIn("revision card", b["lead"])
        self.assertNotIn("no address roles", kr.card_bodies(W, Path("/x"), 2)["correlator"])

    def test_noroles_plan_and_annotate(self):
        cond = CFG["conditions"]["D_noroles"]
        self.assertIs(cond["roles"], False)
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        work = self.run / "work" / W
        for f in ("clusters.json", "signatures.json", "cluster_table.txt"):
            self.assertTrue((work / f).exists(), f)
        self.assertIn("signatures only", self.tasks()["analyst"].get("body", "") or
                      self.board.show(self.tasks()["analyst"]["id"]).__repr__())
        (work / "annotations.json").write_text(json.dumps({"signatures": [], "addresses": []}))
        self.board.cli("complete", self.tasks()["analyst"]["id"], "--result", "test")
        self.assertTrue(kr.maybe_annotate(self.board, W, work, roles=False))
        txt = (work / "annotated_table.txt").read_text()
        self.assertIn("src:", txt)
        self.assertNotIn("attacker:", txt)

    def test_plan_writes_cluster_files(self):
        kr.plan_window(self.board, W, self.run, CFG["conditions"]["H1_main"], CFG, self.name)
        work = self.run / "work" / W
        for f in ("clusters.json", "signatures.json", "addresses.json", "cluster_table.txt"):
            self.assertTrue((work / f).exists(), f)
        self.assertFalse((work / "annotated_table.txt").exists())

    def test_annotation_waits_for_analyst_card(self):
        kr.plan_window(self.board, W, self.run, CFG["conditions"]["H1_main"], CFG, self.name)
        work = self.run / "work" / W
        self.assertFalse(kr.maybe_annotate(self.board, W, work))  # analyst card not done yet
        sig = json.loads((work / "signatures.json").read_text())[0]["sig"]
        (work / "annotations.json").write_text(json.dumps({"signatures": [{"sig": sig, "technique": "T1046",
                                                                           "tactic": "discovery", "noise": False}],
                                                           "addresses": []}))
        self.board.cli("complete", self.tasks()["analyst"]["id"], "--result", "test")
        self.assertTrue(kr.maybe_annotate(self.board, W, work))
        self.assertIn("T1046", (work / "annotated_table.txt").read_text())
        self.assertFalse(kr.maybe_annotate(self.board, W, work))  # built once

    def test_collect_repairs_and_writes_prediction(self):
        cond = CFG["conditions"]["H1_main"]
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        work = self.run / "work" / W
        cl = json.loads((work / "clusters.json").read_text())
        ks = [c["id"] for c in cl[:3]]
        (work / "groups0.json").write_text(json.dumps({"groups": [{"group_id": "g1", "clusters": ks}]}))
        (work / kr.FINAL).write_text(json.dumps({"groups": [{"group_id": "g1", "clusters": ks + ["k9999"],
                                                             "confidence": 0.7, "rationale": cl[0]["event_ids"][0]}]}))
        ans = kr.collect_window(self.board, W, self.run, cond)
        self.assertEqual(ans["repairs"]["unknown_clusters"], 1)
        pred = json.loads((self.run / "predictions" / f"{W}.json").read_text())
        self.assertEqual(len(pred["groups"][0]["event_ids"]), sum(c["n"] for c in cl[:3]))
        self.assertTrue((self.run / "board" / W / "log.json").exists())
        fr = ans["final_review"]
        self.assertEqual((fr["last_correlator_file"], fr["last_revision_reviewed"], fr["clusters_moved_by_lead"]),
                         ("groups0.json", True, 0))

    def test_collect_without_final_raises(self):
        cond = CFG["conditions"]["H1_main"]
        kr.plan_window(self.board, W, self.run, cond, CFG, self.name)
        with self.assertRaises(FileNotFoundError):
            kr.collect_window(self.board, W, self.run, cond)

    def test_no_answer_is_scored_as_a_miss(self):
        kr.plan_window(self.board, W, self.run, CFG["conditions"]["D_samemodel"], CFG, self.name)
        ans = kr.collect_no_answer(self.board, W, self.run)
        self.assertTrue(ans["no_answer"])
        self.assertEqual(ans["groups"], [])
        pred = json.loads((self.run / "predictions" / f"{W}.json").read_text())
        self.assertEqual((pred["groups"], pred["no_answer"]), ([], True))
        self.assertTrue((self.run / "usage" / f"{W}.board.json").exists())
        self.assertTrue((self.run / "board" / W / "log.json").exists())


class Wait(unittest.TestCase):
    """wait_window against a stub board: no Hermes needed."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        (self.run / "work" / W).mkdir(parents=True)
        self.saved = (kr.window_tasks, kr.maybe_annotate)
        kr.maybe_annotate = lambda *a, **k: False
        self.board = type("B", (), {"cli": lambda self, *a, **k: None, "runs": lambda self, t: []})()

    def tearDown(self):
        kr.window_tasks, kr.maybe_annotate = self.saved
        self.tmp.cleanup()

    def cards(self, *statuses):
        kr.window_tasks = lambda b, w: [{"id": f"t{i}", "status": s} for i, s in enumerate(statuses)]

    def test_all_cards_done_without_final_is_no_answer(self):
        self.cards("done", "done", "done")
        self.assertEqual(kr.wait_window(self.board, W, self.run, poll=0, timeout=5), "no_answer")

    def test_final_written_is_done(self):
        self.cards("done", "done")
        (self.run / "work" / W / kr.FINAL).write_text("{}")
        self.assertEqual(kr.wait_window(self.board, W, self.run, poll=0, timeout=5), "done")

    def test_retry_unblocks_the_failed_attempts_cards(self):
        self.cards("done", "blocked", "todo", "blocked")  # analyst done, correlator + a Lead review card blocked
        calls = []
        self.board.cli = lambda *a, **k: calls.append(a)
        self.assertEqual(kr.unblock_stuck(self.board, W), ["t1", "t3"])
        self.assertEqual(calls[0][:3], ("unblock", "t1", "t3"))
        self.cards("done", "done")
        calls.clear()
        self.assertEqual(kr.unblock_stuck(self.board, W), [])
        self.assertEqual(calls, [])

    def test_unfinished_card_waits_for_timeout(self):
        self.cards("done", "running")
        self.assertEqual(kr.wait_window(self.board, W, self.run, poll=0, timeout=0.05), "timeout")


class Cost(unittest.TestCase):
    """The kanban run records carry no cost; it comes from each worker session in the profile's state.db."""

    def setUp(self):
        import sqlite3
        self.home = Path(tempfile.mkdtemp())
        db = self.home / "profiles" / "lead" / "state.db"
        db.parent.mkdir(parents=True)
        con = sqlite3.connect(db)
        con.execute("create table session_model_usage (session_id text, estimated_cost_usd real, actual_cost_usd real)")
        con.executemany("insert into session_model_usage values (?,?,?)",
                        [("s1", 0.10, 0.0), ("s1", 0.05, None), ("s2", 0.20, 0.25)])
        con.commit(); con.close()

    def tearDown(self):
        shutil.rmtree(self.home)

    def run_(self, sid, profile="lead"):
        return {"id": 1, "profile": profile, "started_at": 1, "ended_at": 2, "worker_pid": 9,
                "metadata": {"review_rounds": 0, "worker_session_id": sid}}

    def test_sums_attempts_and_prefers_actual(self):
        self.assertAlmostEqual(kr.runs_cost(self.home, [self.run_("s1"), self.run_("s2")]), 0.40)

    def test_unknown_session_makes_cost_unknown(self):
        self.assertIsNone(kr.runs_cost(self.home, [self.run_("s1"), self.run_("nope")]))
        self.assertIsNone(kr.runs_cost(self.home, [self.run_("s1", profile="analyst")]))
        self.assertIsNone(kr.runs_cost(self.home, []))

    def test_quota_wall_attempt_costs_nothing(self):
        wall = {"id": 2, "profile": "lead", "outcome": "rate_limited", "metadata": None}
        self.assertAlmostEqual(kr.runs_cost(self.home, [wall, self.run_("s1"), wall]), 0.15)
        self.assertIsNone(kr.runs_cost(self.home, [wall]))  # nothing billed at all is still unknown

    def test_login_lost_attempt_costs_nothing(self):
        lost = {"id": 3, "profile": "lead", "outcome": "crashed", "metadata": None, "started_at": 1, "ended_at": 2,
                "error": "pid 9 exited on a terminal provider error (exit 78): the provider rejected this profile's "
                         "credential or model"}
        self.assertAlmostEqual(kr.runs_cost(self.home, [lost, self.run_("s1")]), 0.15)
        other = {**lost, "error": "worker died"}
        self.assertIsNone(kr.runs_cost(self.home, [other, self.run_("s1")]))

    def test_attempt_without_session_id_is_costed_by_time(self):
        import sqlite3
        con = sqlite3.connect(self.home / "profiles" / "lead" / "state.db")
        con.execute("create table sessions (id text, source text, started_at real)")
        con.executemany("insert into sessions values (?,?,?)",
                        [("s2", "kanban", 100.5), ("s1", "kanban", 50.0), ("s3", "cli", 101.0)])
        con.commit(); con.close()
        crashed = {"id": 3, "profile": "lead", "outcome": "crashed", "started_at": 100, "ended_at": 200,
                   "metadata": {"exit_code": 0, "protocol_violation": True}}
        self.assertAlmostEqual(kr.runs_cost(self.home, [crashed, self.run_("s1")]), 0.40)
        crashed_early = dict(crashed, started_at=10, ended_at=20)  # no session in its time span: still unknown
        self.assertIsNone(kr.runs_cost(self.home, [crashed_early, self.run_("s1")]))

    def test_attempt_without_session_id_and_no_sessions_table_is_unknown(self):
        crashed = {"id": 3, "profile": "lead", "outcome": "crashed", "started_at": 100, "ended_at": 200,
                   "metadata": {}}
        self.assertIsNone(kr.runs_cost(self.home, [crashed]))

    def test_missing_cost_stops_the_batch(self):
        import batch
        run = self.home / "run"
        common.write_json(run / "usage" / "w.board.json", {"cost_usd": None})
        self.assertEqual(batch.run_cost(run), (0.0, False))


if __name__ == "__main__":
    unittest.main()
