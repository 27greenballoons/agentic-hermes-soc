"""Offline tests for the v3 changes: learning arm (H5), restart hints, address evidence, background coverage.
No model is called. Run: python3 test_learning.py"""
import json
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import yaml

import clusters
import kanban_runner as kr
import learning
from common import HERE, make_fresh_home, read_window, write_json

CFG = json.loads((HERE / "configs" / "experiments.json").read_text())
# the skills section Hermes puts in a single-query (`chat -q`) session prompt (agent/oneshot_footprint.py)
ONESHOT_PROMPT = ("## Skills\nScan the skills below ... and do not create or edit skills: this is a one-shot run "
                  "with no later session to reuse them.\n")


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
        import inspect
        self.assertEqual(batch.run_dir_for("H1_main", 2, "guide").name, "H1_main-guide-r2")
        self.assertEqual(batch.run_dir_for("H1_main", 2).name, "H1_main-r2")
        self.assertEqual(batch.resolve_root("cptc2019"), Path("/data/ext_datasets/cptc2019"))
        for d in ("guide", "cptc2019"):
            self.assertEqual(json.loads((Path("/data/ext_datasets") / d / "windows" / "manifest.json")
                                        .read_text())["dataset"], d)


class MultiRoot(unittest.TestCase):
    def test_training_sets(self):
        c = CFG["conditions"]
        base = learning.training_set(CFG, c["learning"])
        self.assertEqual([k for k, _ in base], CFG["dev_windows"])
        self.assertTrue(all(src is None for _, src in base))
        broad = learning.training_set(CFG, c["learning_broad"])
        roots = {str(src[1]).split("/")[-1] for _, src in broad if src}
        self.assertEqual(roots, {"cptc2018", "excytin", "ainception"})  # GUIDE and CPTC 2019 never trained on
        self.assertTrue(all(src[0].startswith("dev-") for _, src in broad if src))  # dev windows only
        lodo = learning.training_set(CFG, c["learning_lodo_guide"])
        self.assertFalse(any("guide" in str(src[1]) for _, src in lodo if src))
        two = learning.training_set(CFG, c["learning_2pass"])
        self.assertEqual(len(two), 2 * len(CFG["dev_windows"]))
        self.assertEqual(two[len(CFG["dev_windows"])][0], CFG["dev_windows"][0] + ".p2")

    def test_source_alerts_and_feedback_from_another_root(self):
        root = Path("/data/ext_datasets/excytin")
        alerts = kr.source_alerts("excytin.dev-001", ("dev-001", root))
        self.assertEqual({a["event_id"] for a in alerts}, {a["event_id"] for a in read_window("dev-001", data_dir=root)})
        run = Path(tempfile.mkdtemp()) / "run"
        work = run / "work" / "excytin.dev-001"
        work.mkdir(parents=True)
        cls = clusters.build_clusters(alerts)
        write_json(work / "clusters.json", cls)
        write_json(work / kr.FINAL, {"groups": [{"group_id": "g1", "clusters": [c["id"] for c in cls]}]})
        write_json(run / "predictions" / "excytin.dev-001.json", {"window_id": "excytin.dev-001", "condition": "t",
                   "groups": [{"group_id": "g1", "confidence": 0.5, "event_ids": [a["event_id"] for a in alerts]}]})
        text, data = learning.feedback("excytin.dev-001", work, src=("dev-001", root))
        self.assertIn("true campaigns", text)
        shutil.rmtree(run.parent)

    def test_leak_scan_covers_external_test_roots(self):
        ext_test = read_window("test-001", data_dir=Path("/data/ext_datasets/guide"))[0]["event_id"]
        r = learning.leak_scan({"x": f"lesson {ext_test}"}, CFG, CFG["conditions"]["learning_broad"])
        self.assertIn("x", r["test_only_hits"])

    def test_forced_revision_text(self):
        on = kr.card_bodies("w", Path("/w"), 2, force_revision=True)["lead"]
        self.assertIn("at least one revision card", on)
        self.assertNotIn("at least one revision card", kr.card_bodies("w", Path("/w"), 2)["lead"])
        self.assertNotIn("at least one revision card", kr.card_bodies("w", Path("/w"), 0, force_revision=True)["lead"])


class Money(unittest.TestCase):
    def test_fill_is_priority_first_fit(self):
        import funding_plan as fp
        its = [{"name": "S1 a", "tier": "main", "units": [("u", 10)]},
               {"name": "B1 big", "tier": "backup", "units": [("u", 100)]},
               {"name": "B2 small", "tier": "backup", "units": [("u1", 5), ("u2", 5)]}]
        rows, used, rest = fp.fill(its, 1.0, 20)
        self.assertEqual([r["name"] for r in rows], ["S1 a", "B2 small"])
        self.assertEqual(used, 20)
        self.assertEqual([r["name"] for r in rest], ["B1 big"])

    def test_scenarios_never_overspend_and_core_first(self):
        import funding_plan as fp
        for rate in (0.25, 0.35, 0.45, 0.55, 0.70, 0.85):
            sc = fp.scenario(CFG, rate)
            self.assertLessEqual(sc["used"], fp.BUDGET - fp.FLOOR + 1e-6)
            self.assertLessEqual(sc["used"] + sc["late_used"], fp.BUDGET + 1e-6)
            self.assertTrue(fp.core_by_1118(sc), rate)
        self.assertFalse(fp.core_by_1118(fp.scenario(CFG, 0.90)))  # v4 core is 532 windows: band G starts above 0.85
        self.assertEqual(fp.band(0.90), "G")
        names = [i["name"].split(" ")[0] for i in fp.items(CFG)]
        self.assertEqual(names[:8], [f"S{i}" for i in range(1, 9)])   # Hermes arms and their reference first

    def test_ledger_and_k(self):
        import spend
        d = Path(tempfile.mkdtemp())
        write_json(d / "a" / "usage" / "w1.board.json", {"cost_usd": 1.5})
        write_json(d / "a" / "usage" / "w1.feedback.json", {"cost_usd": 0.5})
        write_json(d / "b" / "usage" / "w1.board.json", {"cost_usd": None})
        led = spend.ledger(d)
        self.assertEqual(led["a"], 2.0)
        self.assertNotEqual(led["b"], led["b"])  # NaN: cost unknown
        self.assertAlmostEqual(spend.k_factor({"balance": 500, "estimated": 3}, 480, 23), 1.0)
        self.assertIsNone(spend.k_factor({"balance": 500, "estimated": 3}, 500, 3.2))
        self.assertTrue(spend.may_start(10, 100, False))
        self.assertFalse(spend.may_start(50, 100, False))  # 70 > 100 - 40
        self.assertTrue(spend.may_start(50, 100, True))
        shutil.rmtree(d)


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

    def test_leak_scan_tokens(self):
        test_ev = read_window("test-001", "test")[0]["event_id"]
        r = learning.leak_scan({"contraction": "don't leave them, won't merge, it's fine",
                                "end_of_sentence": f"saw {test_ev}.", "possessive": f"{test_ev}'s parent"}, CFG)
        self.assertNotIn("contraction", r["test_only_hits"])
        self.assertIn("end_of_sentence", r["test_only_hits"])
        self.assertIn("possessive", r["test_only_hits"])

    def test_leak_scan_plain_words_report_but_do_not_block(self):
        # a test-only user/host named like an English word ("mark") must not block a lesson written in English;
        # structured identifiers (digits or separators) still block
        test_ev = read_window("test-001", "test")[0]["event_id"]
        with mock.patch.object(learning, "identifiers",
                               side_effect=lambda pairs, split: {"mark", "count", test_ev} if split == "test" else set()):
            r = learning.leak_scan({"word": "source change mark boundaries; count retries",
                                    "id": f"saw {test_ev}"}, CFG)
        self.assertEqual(list(r["test_only_hits"]), ["id"])
        self.assertEqual(r["test_only_word_hits"]["word"], ["count", "mark"])
        for t, want in (("mark", False), ("10.0.0.5", True), ("host-01", True), ("evt_12", True), ("a.b", True)):
            self.assertEqual(learning.structured(t), want, t)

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
        self.assertNotIn("kanban_complete", body)  # feedback turns run in API-server sessions, not on the board

    def test_feedback_when_the_team_predicts_no_pairs(self):
        # every group a single event: no predicted pairs, so precision is None; the card must still be written
        run = self.tmp / "run"
        work = run / "work" / "dev-001"
        work.mkdir(parents=True)
        a = read_window("dev-001")
        cls = clusters.build_clusters(a)
        write_json(work / "clusters.json", cls)
        write_json(work / kr.FINAL, {"groups": [], "background": [c["id"] for c in cls]})
        write_json(run / "predictions" / "dev-001.json", {"window_id": "dev-001", "condition": "t", "groups": []})
        text, data = learning.feedback("dev-001", work)
        self.assertIn("precision n/a", text)
        self.assertIsNone(data["precision"])

    def test_freeze_leaves_the_dependency_setup_behind(self):
        # Hermes' installs/ holds absolute paths into the training home; the frozen copy must build its own
        import inspect
        self.assertIn('"installs"', inspect.getsource(learning.freeze))

    def test_held_out_copy_of_a_frozen_home_skips_installs(self):
        import batch
        import inspect
        self.assertIn('"installs"', inspect.getsource(batch.main))

    def test_progress_line_survives_a_window_without_f1(self):
        self.assertEqual((learning.fmt(None, 3), learning.fmt(0.5, 3)), ("n/a", "0.500"))


class FeedbackGateway(unittest.TestCase):
    """Feedback turns run in Hermes API-server sessions, where skill_manage exists (kanban -q workers hide it)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def state_db(self, home, profile, sessions):
        """sessions: {sid: (system_prompt, cost, [tool names])}"""
        import sqlite3
        db = home / "profiles" / profile / "state.db"
        db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db)
        con.execute("create table if not exists sessions (id text, source text, system_prompt text)")
        con.execute("create table if not exists messages (session_id text, tool_calls text)")
        con.execute("create table if not exists session_model_usage (session_id text, estimated_cost_usd real, "
                    "actual_cost_usd real)")
        for sid, (prompt, cost, tools) in sessions.items():
            con.execute("insert into sessions values (?, 'api_server', ?)", (sid, prompt))
            if cost is not None:
                con.execute("insert into session_model_usage values (?, ?, 0)", (sid, cost))
            for t in tools:
                con.execute("insert into messages values (?, ?)", (sid, json.dumps([{"function": {"name": t}}])))
        con.commit()
        con.close()

    @unittest.skipUnless(shutil.which("hermes"), "hermes not installed")
    def test_config_and_keys(self):
        import api_gateway as ag
        home = make_fresh_home(self.tmp / "home")
        learning.set_learning(home, on=True)
        self.assertFalse(yaml.safe_load((home / "config.yaml").read_text())["kanban"]["dispatch_in_gateway"])
        for p in ("lead", "analyst", "correlator"):
            c = yaml.safe_load((home / "profiles" / p / "config.yaml").read_text())
            self.assertEqual(c["platform_toolsets"]["api_server"], ["file", "memory", "skills"])
        (home / "profiles" / "lead" / ".env").write_text("OTHER=1\n")
        keys = ag.write_keys(home, 12345)
        self.assertEqual(len({*keys.values()}), 3)
        env = (home / ".env").read_text()
        self.assertIn("API_SERVER_HOST=127.0.0.1", env)
        self.assertIn("API_SERVER_PORT=12345", env)
        self.assertEqual((home / ".env").stat().st_mode & 0o777, 0o600)
        self.assertIn(f"API_SERVER_KEY={keys['lead']}", (home / "profiles" / "lead" / ".env").read_text())
        ag.remove_keys(home)
        self.assertFalse((home / ".env").exists())
        self.assertEqual((home / "profiles" / "lead" / ".env").read_text(), "OTHER=1\n")
        learning.set_learning(home, on=False)
        c = yaml.safe_load((home / "profiles" / "lead" / "config.yaml").read_text())
        self.assertNotIn("api_server", c["platform_toolsets"])

    def test_parse_response_and_session_info(self):
        import api_gateway as ag
        text, tools = ag.parse_response({"output": [
            {"type": "function_call", "name": "skill_manage"},
            {"type": "message", "content": [{"type": "output_text", "text": "saved one skill"}]}]})
        self.assertEqual((text, tools), ("saved one skill", ["skill_manage"]))
        self.state_db(self.tmp, "lead", {"a": ("## Skills\n...", 0.1, ["read_file", "skill_manage"]),
                                         "b": (ONESHOT_PROMPT, 0.1, [])})
        a = ag.session_info(self.tmp, "lead", "a")
        self.assertTrue(a["skill_manage_offered"])
        self.assertEqual(a["tools_called"], ["read_file", "skill_manage"])
        self.assertFalse(ag.session_info(self.tmp, "lead", "b")["skill_manage_offered"])
        self.assertEqual(ag.session_info(self.tmp, "lead", "nope"), {})

    def saved_window(self):
        run = self.tmp / "run"
        work = run / "work" / "dev-001"
        work.mkdir(parents=True)
        cls = clusters.build_clusters(read_window("dev-001"))
        write_json(work / "clusters.json", cls)
        write_json(work / kr.FINAL, {"groups": [{"group_id": "g1", "clusters": [c["id"] for c in cls]}],
                                     "background": []})
        write_json(run / "predictions" / "dev-001.json", {"window_id": "dev-001", "condition": "t", "groups": [
            {"group_id": "g1", "confidence": 0.5, "event_ids": [e for c in cls for e in c["event_ids"]]}]})
        return run, work

    def fake_gateway(self, replies):
        test = self

        class Fake:
            def __init__(self, home, log, cwd=None):
                test.assertEqual(cwd, test.work)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def turn(self, profile, text, conversation, timeout=1200):
                test.assertIn("different network", text)
                test.assertTrue(conversation.endswith(f"dev-001:feedback:{profile}"))
                return {"profile": profile, "reply": replies[profile], "session_id": f"s-{profile}", "tools": []}
        return Fake

    def test_run_feedback_records_cost_tools_and_skill_access(self):
        run, self.work = self.saved_window()
        self.state_db(run, "correlator", {"s-correlator": ("## Skills", 0.05, ["memory"])})
        self.state_db(run, "lead", {"s-lead": ("## Skills", 0.07, ["skill_manage"])})
        d = learning.run_feedback(run, "dev-001", self.work, "learning-train-r1",
                                  gateway=self.fake_gateway({"correlator": "saved memory", "lead": "saved a skill"}))
        self.assertAlmostEqual(json.loads((run / "usage" / "dev-001.feedback.json").read_text())["cost_usd"], 0.12)
        self.assertEqual(d["feedback_tools"], {"correlator": ["memory"], "lead": ["skill_manage"]})
        rec = json.loads((self.work / "feedback_lead.json").read_text())
        self.assertTrue(rec["skill_manage_offered"])
        self.assertAlmostEqual(rec["cost_usd"], 0.07)

    def test_run_feedback_stops_when_skill_manage_is_hidden(self):
        import api_gateway as ag
        run, self.work = self.saved_window()
        self.state_db(run, "correlator", {"s-correlator": (ONESHOT_PROMPT, 0.05, [])})
        self.state_db(run, "lead", {"s-lead": ("## Skills", 0.07, [])})
        with self.assertRaisesRegex(RuntimeError, "skill_manage was not offered"):
            learning.run_feedback(run, "dev-001", self.work, "r", gateway=self.fake_gateway(
                {"correlator": "ok", "lead": "ok"}))
        self.assertTrue((run / "usage" / "dev-001.feedback.json").exists())  # the spend is still on the ledger

    def test_run_feedback_quota_refusal_is_free_and_resumable(self):
        import batch
        import inspect
        run, self.work = self.saved_window()
        self.state_db(run, "correlator", {"s-correlator": ("## Skills", None, [])})
        self.state_db(run, "lead", {"s-lead": ("## Skills", 0.07, [])})
        with self.assertRaises(kr.QuotaExhausted):
            learning.run_feedback(run, "dev-001", self.work, "r", gateway=self.fake_gateway(
                {"correlator": "Provider rate-limited: usage_window_and_credits_exhausted", "lead": "saved"}))
        self.assertFalse((run / "usage" / "dev-001.feedback.json").exists())  # train() repeats this feedback
        spent, complete = batch.run_cost(run)
        self.assertAlmostEqual(spent, 0.07)
        self.assertTrue(complete)

    @unittest.skipUnless(shutil.which("hermes"), "hermes not installed")
    def test_live_gateway_offers_skill_manage_without_a_model_call(self):
        import api_gateway as ag
        import urllib.error
        import urllib.request
        home = make_fresh_home(self.tmp / "h")
        learning.set_learning(home, on=True)
        with ag.Gateway(home, self.tmp / "gateway.log", cwd=self.tmp) as gw:
            for p in learning.LEARNERS:
                data, _ = gw._request(p, "toolsets")
                on = [t for s in data["data"] if s.get("enabled") for t in s["tools"]]
                self.assertIn("skill_manage", on)
                self.assertIn("memory", on)
                self.assertNotIn("terminal", on)
                self.assertNotIn("kanban_complete", on)
            req = urllib.request.Request(gw.url("lead", "models"),
                                         headers={"Authorization": f"Bearer {gw.keys['correlator']}"})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(e.exception.code, 401)  # one profile's key does not open another's
        self.assertEqual(list(home.rglob(".env")), [])  # keys removed when the gateway stops


if __name__ == "__main__":
    unittest.main()
