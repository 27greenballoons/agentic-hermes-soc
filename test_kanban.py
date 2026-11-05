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


if __name__ == "__main__":
    unittest.main()
