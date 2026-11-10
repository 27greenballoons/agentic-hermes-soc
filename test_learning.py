"""Offline tests for the v3 changes: learning arm (H5), restart hints, address evidence, background coverage.
No model is called. Run: python3 test_learning.py"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

import clusters
import kanban_runner as kr
import learning
from common import HERE, make_fresh_home, read_window, write_json

CFG = json.loads((HERE / "configs" / "experiments.json").read_text())


def cl(cid, start, src, sigs):
    return {"id": cid, "start": start, "end": start, "src_ips": [src], "dst_ips": [], "hosts": [],
            "sigs": [(s, 1) for s in sigs], "event_ids": [cid + "e"], "n": 1, "detectors": ["d"], "users": []}


class Restarts(unittest.TestCase):
    ANN = {"signatures": {"recon": {"tactic": "reconnaissance"}, "exec": {"tactic": "execution"},
                          "ia": {"tactic": "Initial Access"}, "noise": {"tactic": "reconnaissance", "noise": True}},
           "addresses": {"1.1.1.1": "attacker", "2.2.2.2": "target"}}

    def test_flags_return_to_early_stage_after_execution(self):
        c = [cl("k1", "2026-01-01T00:00:00Z", "1.1.1.1", ["recon"]),
             cl("k2", "2026-01-01T01:00:00Z", "1.1.1.1", ["exec"]),
             cl("k3", "2026-01-01T02:00:00Z", "1.1.1.1", ["ia"]),
             cl("k4", "2026-01-01T03:00:00Z", "2.2.2.2", ["recon"])]  # a target, not a source of attack
        self.assertEqual(clusters.restarts(c, self.ANN), {"k3": ["1.1.1.1"]})
        self.assertEqual(clusters.restarts(c, self.ANN, roles=False), {"k3": ["1.1.1.1"]})  # src_ips

    def test_noise_and_order(self):
        c = [cl("k1", "2026-01-01T00:00:00Z", "1.1.1.1", ["exec"]),
             cl("k2", "2026-01-01T01:00:00Z", "1.1.1.1", ["noise"])]
        self.assertEqual(clusters.restarts(c, self.ANN), {})
        c = [cl("k1", "2026-01-01T00:00:00Z", "1.1.1.1", ["recon"]),
             cl("k2", "2026-01-01T01:00:00Z", "1.1.1.1", ["ia"])]  # still early: no restart
        self.assertEqual(clusters.restarts(c, self.ANN), {})

    def test_table_shows_flag(self):
        c = [cl("k1", "2026-01-01T01:00:00Z", "1.1.1.1", ["exec"]),
             cl("k2", "2026-01-01T02:00:00Z", "1.1.1.1", ["recon"])]
        t = clusters.table(c, self.ANN)
        self.assertIn("restart: 1.1.1.1", t.splitlines()[2])
        self.assertNotIn("restart", clusters.table(c))  # unannotated table has no hint


class Addresses(unittest.TestCase):
    def test_host_sigs_and_peers(self):
        a = read_window("dev-001")
        rows = clusters.addresses(a, clusters.signatures(a))
        self.assertTrue(all({"host_sigs", "distinct_peers"} <= set(r) for r in rows))
        self.assertTrue(any(r["as_host"] and r["host_sigs"] for r in rows))


class Coverage(unittest.TestCase):
    def test_counts(self):
        c = [{"id": f"k{i}"} for i in range(1, 6)]
        ans = {"groups": [{"clusters": ["k1", "k2"]}, {"clusters": ["k3"]}], "background": ["k3", "k4"]}
        self.assertEqual(kr.coverage(ans, c), {"background_list_missing": 0, "unassigned_clusters": 1,
                                               "grouped_and_background": 1})
        self.assertEqual(kr.coverage({"groups": []}, c)["background_list_missing"], 1)

    def test_cards_point_at_raw_alerts_and_background(self):
        b = kr.card_bodies("dev-001", Path("/w"), 2)
        for k in ("correlator", "lead"):
            self.assertIn("/w/window.jsonl", b[k])
            self.assertIn('"background"', b[k])


class SplunkJournal(unittest.TestCase):
    def test_reads_state_and_events(self):
        import gzip
        from ext_adapters.splunk_journal import events
        def s(op, txt):
            b = txt.encode()
            return bytes([op, len(b)]) + b
        def ev(raw):
            body = b"\x00" * 8 + b"\x01\x01\x00\x01" + b"\x01" + b"\x18\x0e" + raw.encode()
            return bytes([0x2B, len(body)]) + body
        j = (b"\x0a\x01\x05abcd" + s(3, "host::h1") + s(4, "source::a") + s(5, "sourcetype::st1")
             + bytes([0x1F, 1, 1, 1]) + b"tttt" + ev('{"x":1}')
             + s(3, "host::h2") + bytes([0x19, 2]) + b"tttt" + ev('{"x":2}'))
        p = Path(tempfile.mkdtemp()) / "journal.gz"
        p.write_bytes(gzip.compress(j))
        out = list(events(p))
        self.assertEqual(out, [("h1", "a", "st1", b'{"x":1}'), ("h2", "a", "st1", b'{"x":2}')])
        p.write_bytes(gzip.compress(b"\x0a\x01\x05abcd\x77"))
        with self.assertRaises(ValueError):  # unknown opcode: stop, never guess
            list(events(p))


class HeldOut(unittest.TestCase):
    def test_run_dirs_and_roots(self):
        import batch
        self.assertEqual(batch.run_dir_for("H1_main", 2, "guide").name, "H1_main-guide-r2")
        self.assertEqual(batch.run_dir_for("H1_main", 2).name, "H1_main-r2")
        self.assertEqual(batch.resolve_root("cptc2019"), Path("/data/ext_datasets/cptc2019"))
        for d in ("guide", "cptc2019"):
            self.assertEqual(json.loads((Path("/data/ext_datasets") / d / "windows" / "manifest.json")
                                        .read_text())["dataset"], d)


class Quota(unittest.TestCase):
    def test_quota_refused(self):
        rl = {"outcome": "rate_limited"}
        self.assertTrue(kr.quota_refused([{"outcome": "completed"}, rl, rl]))
        self.assertFalse(kr.quota_refused([rl, {"outcome": "completed"}]))
        self.assertFalse(kr.quota_refused([rl]))
        self.assertFalse(kr.quota_refused(None))


class Learning(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    @unittest.skipUnless(shutil.which("hermes"), "hermes not installed")
    def test_set_learning_on_and_frozen(self):
        home = make_fresh_home(self.tmp / "home")
        learning.set_learning(home, on=True)
        for p in ("lead", "analyst", "correlator"):
            c = yaml.safe_load((home / "profiles" / p / "config.yaml").read_text())
            self.assertTrue(c["memory"]["memory_enabled"])
            self.assertEqual(c["memory"]["nudge_interval"], 0)
            self.assertEqual(c["skills"]["creation_nudge_interval"], 0)
            self.assertFalse(c["curator"]["enabled"])
            self.assertTrue({"memory", "skills"} <= set(c["platform_toolsets"]["cli"]))
            self.assertTrue((home / "profiles" / p / ".no-bundled-skills").exists())
        learning.set_learning(home, on=False)
        c = yaml.safe_load((home / "profiles" / "lead" / "config.yaml").read_text())
        self.assertNotIn("memory", c["platform_toolsets"]["cli"])
        self.assertIn("skills", c["platform_toolsets"]["cli"])
        self.assertTrue(c["memory"]["memory_enabled"])

    def test_learned_skips_essential_and_digest_changes(self):
        base = self.tmp / "profiles" / "lead"
        (base / "memories").mkdir(parents=True)
        (base / "memories" / "MEMORY.md").write_text("lesson one")
        for name in ("hermes-agent", "my-skill"):
            (base / "skills" / name).mkdir(parents=True)
            (base / "skills" / name / "SKILL.md").write_text(name)
        items = learning.learned(self.tmp)
        self.assertEqual(sorted(items), ["lead/memories/MEMORY.md", "lead/skills/my-skill"])
        d1 = learning.digest(items)
        (base / "memories" / "MEMORY.md").write_text("lesson two")
        self.assertNotEqual(d1, learning.digest(learning.learned(self.tmp)))

    def test_leak_scan(self):
        test_ev = read_window("test-001", "test")[0]["event_id"]
        dev_ev = read_window("dev-001", "dev")[0]["event_id"]
        r = learning.leak_scan({"a": f"general lesson about {test_ev}", "b": f"saw {dev_ev}", "c": "no ids"}, CFG)
        self.assertEqual(list(r["test_only_hits"]), ["a"])
        self.assertIn("b", r["dev_identifier_hits"])
        self.assertNotIn("c", r["test_only_hits"])

    def test_feedback_from_a_saved_dev_answer(self):
        run = self.tmp / "run"
        work = run / "work" / "dev-001"
        work.mkdir(parents=True)
        a = read_window("dev-001")
        cls = clusters.build_clusters(a)
        write_json(work / "clusters.json", cls)
        ks = [c["id"] for c in cls]
        final = {"groups": [{"group_id": "g1", "clusters": ks[: len(ks) // 2]},
                            {"group_id": "g2", "clusters": ks[len(ks) // 2:]}], "background": []}
        write_json(work / kr.FINAL, final)
        groups = [{"group_id": g["group_id"], "confidence": 0.5,
                   "event_ids": [e for c in cls if c["id"] in g["clusters"] for e in c["event_ids"]]}
                  for g in final["groups"]]
        write_json(run / "predictions" / "dev-001.json", {"window_id": "dev-001", "condition": "t", "groups": groups})
        text, data = learning.feedback("dev-001", work)
        self.assertIn("Pairwise F1", text)
        self.assertIn("True campaigns:", text)
        self.assertTrue((work / "feedback_truth.json").exists())
        body = learning.feedback_body("dev-001", work, text, "correlator")
        self.assertIn("different network", body)
        for leak in (ks[0] + " ", a[0]["event_id"]):  # the review names no cluster or event ids
            self.assertNotIn(leak, text)


if __name__ == "__main__":
    unittest.main()
