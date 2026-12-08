"""Offline tests for autopilot.py's decisions (no model calls, no portal, no processes). Run: python3 test_autopilot.py"""
import datetime as dt
import unittest

import autopilot as ap

T0 = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.timezone.utc)


def fresh():
    return {"phase": "run", "done": [], "skipped": [], "failed": [], "running": {}, "notes": [], "notified": []}


def flat(stage, rate):  # every stage costs $10 at rate 1.0
    return 10.0 * rate


OK = lambda s: True  # every live check passed


def nxt(st, lane, t, bal, rate=1.0, high=flat, checked=OK):
    return ap.next_stage(st, lane, t, bal, rate, high, checked)


class CircleBack(unittest.TestCase):
    def setUp(self):
        self.st = fresh()
        self.st["done"] = [s for s in ap.PRIORITY if s not in ("7", "B2", "B6d")]

    def test_skipped_stage_waits_while_others_run_then_starts_on_real_money(self):
        st = self.st
        st["skipped"] = ["7", "B2"]
        st["running"] = {"B6d": {"lane": "L"}}
        cost = lambda s, r: {"7": 40.0, "B2": 150.0, "B6d": 30.0}[s]
        # plan money says no (20 < 40); real money: 85 - 10 safety - 30 running = 45 >= 40, so 7 comes back now
        s, why = nxt(st, "L", ap.LAST_START - dt.timedelta(hours=1), 20, high=cost)
        self.assertIsNone(s)  # without real money the lane only waits
        self.assertIn("waiting to circle back", why)
        s, why = ap.next_stage(st, "L", ap.LAST_START - dt.timedelta(hours=1), 20, 1.0, cost, OK, real_balance=85)
        self.assertEqual(s, "7")
        self.assertEqual((st["skipped"], st["circled_back"]), (["B2"], ["7"]))

    def test_lane_finishes_when_nothing_fits_and_nothing_runs(self):
        st = self.st
        st["done"] += ["B6d"]
        st["skipped"] = ["7", "B2"]
        cost = lambda s, r: {"7": 40.0, "B2": 150.0}[s]
        s, why = ap.next_stage(st, "L", T0, 0, 1.0, cost, OK, real_balance=45)  # 45 - 10 = 35 < 40
        self.assertEqual((s, why), (None, "lane finished"))

    def test_unstarted_stages_elsewhere_keep_their_money(self):
        st = self.st
        st["done"].remove("B9b")  # lane H still has B9b to start (50)
        st["done"] += ["B6d", "B2"]
        st["skipped"] = ["7"]
        cost = lambda s, r: {"7": 40.0, "B9b": 50.0}[s]
        s, why = ap.next_stage(st, "L", T0, 0, 1.0, cost, OK, real_balance=95)  # 95 - 10 - 50 = 35 < 40
        self.assertIsNone(s)
        self.assertIn("waiting to circle back", why)


    def test_extra_in_other_lane_leaves_money_for_a_skipped_main_stage(self):
        st = self.st
        st["done"] += ["B6d", "B2"]
        st["done"].remove("B3")
        st["skipped"] = ["7", "B3"]
        st["running"] = {"B6d": {"lane": "L"}}
        st["done"].remove("B6d")
        cost = lambda s, r: {"7": 40.0, "B3": 30.0, "B6d": 10.0}[s]
        # lane H: 80 - 10 safety - 10 running = 60; 7 (main, lane L) keeps 40 -> 20 < 30: B3 waits
        s, why = ap.next_stage(st, "H", T0, 0, 1.0, cost, OK, real_balance=80)
        self.assertIsNone(s)
        s, why = ap.next_stage(st, "H", T0, 0, 1.0, cost, OK, real_balance=120)  # 100 - 40 = 60 >= 30
        self.assertEqual(s, "B3")


class StageLeft(unittest.TestCase):
    def test_counts_finished_windows_over_all_attempts(self):
        import tempfile
        from pathlib import Path
        saved = ap.AP
        with tempfile.TemporaryDirectory() as d:
            ap.AP = Path(d)
            (ap.AP / "stage_7.log").write_text(
                "=== start stage 7\ntrain-001: F1 0.700, fcr 0.10, 300s, learned items 2\n"
                "train-002: F1 n/a, fcr n/a, 200s, learned items 2\ntest-001: 3 groups, rounds=1, 200s, repairs=0\n"
                "test-002: FAILED (see failures.log)\n=== start stage 7\n"
                "test-002: NO ANSWER (the Lead finished without one; scored as a miss), rounds=1, 300s\n")
            try:
                self.assertEqual(ap.windows_done("7"), 4)
                self.assertEqual(ap.stage_left("7"), ap.stage_windows("7") - 4)
                self.assertEqual(ap.windows_done("B2"), 0)  # no log yet
            finally:
                ap.AP = saved


class NextStage(unittest.TestCase):
    def test_lanes_start_with_main_and_respect_deps(self):
        st = fresh()
        self.assertEqual(nxt(st, "L", T0, 500)[0], "1")
        self.assertEqual(nxt(st, "H", T0, 500)[0], "2")
        self.assertEqual(nxt(st, "S", T0, 500)[0], "5")
        s, why = nxt({**fresh(), "done": ["2"]}, "L", T0, 500, checked=lambda s: s != "1")
        self.assertIsNone(s)
        st["done"] = ["2", "4", "6a", "6b", "8", "B10"]
        st["running"] = {"3": {"lane": "L", "reserve": 0}, "5": {"lane": "S", "reserve": 0}}
        s, why = nxt(st, "H", T0, 500)
        self.assertIsNone(s)  # B1 needs stage 1 (learning_native trained and frozen) done
        self.assertIn("waits", why)
        st["done"].append("1")
        self.assertEqual(nxt(st, "H", T0, 500)[0], "B1")

    def test_main_holds_never_skips(self):
        st = fresh()
        s, why = nxt(st, "L", T0, 45)  # 10 needed, 45 - 40 floor = 5 free
        self.assertIsNone(s)
        self.assertIn("never skipped", why)
        self.assertEqual(st["skipped"], [])

    def test_stages_ahead_are_reserved_and_backups_first_fit(self):
        st = fresh()
        st["done"] = ["1", "2", "4", "6a", "6b", "8"]  # 3, 5, 7, B2, B6a-e still ahead of B10: 9 x 10 = 90 reserved
        self.assertEqual(nxt(st, "H", T0, 150)[0], "B10")  # 150 - 40 floor - 90 = 20 >= 10
        self.assertIsNone(nxt(st, "H", T0, 135)[0])        # 5 free < 10: waits, not skipped
        self.assertEqual(st["skipped"], [])
        late = dt.datetime(2026, 11, 19, tzinfo=dt.timezone.utc)
        st2 = fresh()
        st2["done"] = [s for s in ap.MAIN] + ap.PRIORITY[ap.PRIORITY.index("B2"):ap.PRIORITY.index("B1")]
        big = lambda s, r: 100.0 if s == "B1" else 10.0
        s, _ = nxt(st2, "H", late, 60, high=big)  # floor released; B1 (100) can never fit: skipped, B3 takes its place
        self.assertEqual(s, "B3")
        self.assertIn("B1", st2["skipped"])

    def test_core_ahead_blocks_later_main(self):
        st = fresh()
        st["done"] = ["1", "2", "3"]
        self.assertEqual(nxt(st, "H", T0, 60)[0], "4")   # 60 - 40 = 20; nothing unstarted ahead of 4
        st["running"] = {"4": {"lane": "H", "reserve": 10.0}}
        self.assertEqual(nxt(st, "S", T0, 60)[0], "5")
        st["done"] += ["4", "5"]
        st["running"] = {}
        # 7 (lane L) has 6a, 6b ahead (lane H, not started): 45 - 40 - 20 = -15 -> waits for them
        s, why = nxt(st, "L", T0, 45)
        self.assertIsNone(s)

    def test_running_stages_are_reserved(self):
        st = fresh()
        st["running"] = {"2": {"lane": "H", "reserve": 0.0}}  # the reserve is what the stage still needs now
        left = lambda s, r: 50.0 if s == "2" else 10.0
        s, why = nxt(st, "L", T0, 95, high=left)  # 95 - 50 - 40 = 5 < 10
        self.assertIsNone(s)
        self.assertEqual(nxt(st, "L", T0, 95, high=lambda s, r: 10.0)[0], "1")  # 2 nearly done: 95 - 10 - 40 = 45

    def test_floor_and_last_start(self):
        st = fresh()
        late = dt.datetime(2026, 11, 18, 1, 0, tzinfo=dt.timezone.utc)
        self.assertEqual(nxt(st, "L", late, 20)[0], "1")  # floor released: 20 >= 10
        self.assertIsNone(nxt(st, "L", T0, 20)[0])        # before: 20 - 40 < 10
        end = ap.LAST_START
        self.assertIsNone(nxt(fresh(), "L", end, 500)[0])

    def test_promote_b5(self):
        st = fresh()
        st["promote_b5"] = True
        h = ap.order(st)["H"]
        self.assertEqual(h[h.index("B1") - 1], "B5")
        self.assertLess(ap.priority(st).index("B5"), ap.priority(st).index("B1"))
        self.assertEqual(sorted(h), sorted(ap.LANES["H"]))

    def test_v4_order_and_lanes(self):
        pr = ap.PRIORITY
        self.assertEqual(pr[:7], ["1", "2", "3", "4", "5", "6a", "6b"])  # Hermes arms before ablations
        # 2026-12-07: model placement and leave-one-dataset-out 2 and 4 before the second learning pass
        self.assertEqual(pr[7:11], ["8", "B6b", "B6d", "7"])
        self.assertEqual(ap.LANES["L"][:5], ["1", "3", "B6b", "B6d", "7"])
        self.assertEqual(sorted(sum(ap.LANES.values(), [])), sorted(pr))  # every stage in exactly one lane
        self.assertEqual(ap.LANES["S"], ["5"])
        self.assertEqual(set(pr), set(ap.ITEM))
        for s in pr:
            self.assertGreater(ap.stage_windows(s), 0, s)        # every stage maps onto funding_plan units

    def test_live_check_gate(self):
        none = lambda s: s not in ap.NEEDS_CHECK
        st = fresh()
        s, why = nxt(st, "L", T0, 500, checked=none)             # core stage 1: the lane waits, nothing is skipped
        self.assertIsNone(s)
        self.assertIn("live check", why)
        self.assertIsNone(nxt(st, "S", T0, 500, checked=none)[0])
        self.assertEqual(nxt(st, "H", T0, 500, checked=none)[0], "2")   # the reference lane is not held up
        st["done"] = ["1", "2", "3", "4", "5"]
        s, why = nxt(st, "H", T0, 500, checked=none)             # 6a, 6b unchecked: passed over, 8 runs
        self.assertEqual(s, "8")
        self.assertEqual(st["skipped"], [])
        st["done"] += ["7", "8"] + [x for x in ap.PRIORITY if x.startswith("B")]
        s, why = nxt(st, "H", T0, 500, checked=none)
        self.assertIsNone(s)
        self.assertIn("live check", why)                         # not "lane finished": 6a and 6b are still owed
        self.assertNotEqual(why, "lane finished")
        self.assertEqual(nxt(st, "H", T0, 500, checked=lambda s: s != "6b")[0], "6a")

    def test_live_ok_reads_control_files(self):
        import tempfile
        from pathlib import Path
        saved, ap.AP = ap.AP, Path(tempfile.mkdtemp())
        try:
            self.assertTrue(ap.live_ok("2"))
            self.assertFalse(ap.live_ok("1"))
            (ap.AP / "OK_1").write_text("")
            self.assertTrue(ap.live_ok("1"))
        finally:
            ap.AP = saved


class Band(unittest.TestCase):
    def test_band_ok(self):
        good = {"windows": 10, "cost_complete": True}
        self.assertTrue(ap.band_ok(0.4, good)[0])
        self.assertFalse(ap.band_ok(1.2, good)[0])
        self.assertFalse(ap.band_ok(0.4, {"windows": 6, "cost_complete": True})[0])
        self.assertFalse(ap.band_ok(0.4, {"windows": 10, "cost_complete": False})[0])
        self.assertFalse(ap.band_ok(None, {"windows": 0})[0])


class Simulation(unittest.TestCase):
    """Run both lanes to the end with the real window counts: spend never passes $500, the core always finishes."""

    def simulate(self, rate, budget=500.0):
        st, bal, t = fresh(), budget, T0
        spent = 0.0
        for _ in range(200):
            progressed = False
            n_skipped = len(st["skipped"])
            for lane in ap.LANES:
                s, why = ap.next_stage(st, lane, t, bal, rate, checked=OK)
                if s:
                    cost = ap.stage_high(s, rate) / 1.25  # the expected spend (high = 1.25x expected)
                    bal -= cost
                    spent += cost
                    st["done"].append(s)
                    progressed = True
            progressed = progressed or len(st["skipped"]) > n_skipped  # a skip lets stages behind it move
            if not progressed:
                if t < ap.FLOOR_FROM:
                    t = ap.FLOOR_FROM  # time passes: the floor is released
                    continue
                break
        return st, spent

    def test_rates(self):
        for rate in (0.25, 0.35, 0.45, 0.55, 0.62, 0.70):
            st, spent = self.simulate(rate)
            self.assertLessEqual(spent, 500.0, rate)
            self.assertTrue({"1", "2", "3", "4", "5"} <= set(st["done"]), (rate, st["done"]))
        st, spent = self.simulate(0.90)  # far above the measured $0.51: the stream (5) no longer fits its high
        self.assertLessEqual(spent, 500.0)       # estimate, so its lane holds and says so; nothing overspends
        self.assertTrue({"1", "2", "3", "4"} <= set(st["done"]), st["done"])
        self.assertNotIn("5", st["skipped"])
        st, _ = self.simulate(0.25)
        self.assertIn("B2", st["done"])  # cheap scenario: backups run
        st, _ = self.simulate(0.62)      # the likely test-window rate: every Hermes arm still runs
        self.assertTrue({"6a", "6b", "7"} <= set(st["done"]), st["done"])

    def test_purchase_under_500(self):
        """The real purchase is under $500: the plan adapts to the balance, never overspends, core still finishes."""
        for budget in (475.0, 450.0, 425.0):
            for rate in (0.55, 0.60):
                st, spent = self.simulate(rate, budget)
                self.assertLessEqual(spent, budget, (budget, rate))
                self.assertTrue({"1", "2", "3", "4", "5"} <= set(st["done"]), (budget, rate, st["done"]))
                self.assertTrue({"6a", "6b"} <= set(st["done"]), (budget, rate, st["done"]))


class FakeProc:
    def __init__(self, rc):
        self.rc = rc

    def poll(self):
        return self.rc


class StateMachine(unittest.TestCase):
    """step() end to end with fakes: no processes, no portal, no Telegram, state in a temp folder."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = {k: getattr(ap, k) for k in ("AP", "STATE", "now", "run_stage", "portal", "stage0_report",
                                                  "notify", "write_stage0_report", "recut_rate", "live_ok")}
        ap.AP, ap.STATE = self.tmp, self.tmp / "state.json"
        self.t = [ap.STAGE0_AT - dt.timedelta(hours=1)]
        self.rc = {"0": 0}
        self.bal = {"total_usable_credits": 0.0, "purchased_credits_remaining": 0.0}
        self.started, self.msgs = [], []
        ap.now = lambda: self.t[0]
        ap.run_stage = lambda s, fl, rate=0.35: (self.started.append(s), FakeProc(self.rc.get(s, None)))[1]
        ap.portal = lambda max_age=300: dict(self.bal)
        ap.stage0_report = lambda: {"windows": 10, "spent": 3.5, "cost_complete": True, "rate": 0.35,
                                    "windows_with_revisions": 0, "raw_alert_reads": 12, "f1_by_dataset": {}}
        ap.notify = lambda m: self.msgs.append(m)
        self.plain_saved = (ap.plain.send, ap.plain.AP, ap.plain._ledger, ap.plain._mark)
        ap.plain.send = lambda m: self.msgs.append(m)   # never reach the real Telegram bot from a test
        ap.plain.AP, ap.plain._ledger, ap.plain._mark = self.tmp, (lambda: {}), (lambda: {})
        ap.write_stage0_report = lambda rep: None
        ap.recut_rate = lambda st: 0.35
        ap.live_ok = lambda s: s != "5"   # the stream's live check has not been done yet

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(ap, k, v)
        ap.plain.send, ap.plain.AP, ap.plain._ledger, ap.plain._mark = self.plain_saved
        import shutil
        shutil.rmtree(self.tmp)

    def test_full_path(self):
        st, procs = ap.load_state(), {}
        ap.step(st, procs)
        self.assertEqual(self.started, [])                       # before 17:35: nothing
        self.t[0] = ap.STAGE0_AT
        self.rc["0"] = 5                                          # quota: retry later
        ap_n, ap.n_stage0_done = ap.n_stage0_done, lambda: 3
        ap.step(st, procs); ap.step(st, procs)
        ap.n_stage0_done = ap_n
        self.assertEqual(st["phase"], "stage0")
        self.assertIn("retry_stage0_at", st)
        self.t[0] = ap.STAGE0_AT + dt.timedelta(minutes=31)
        self.rc["0"] = 0
        ap.step(st, procs); ap.step(st, procs)
        self.assertEqual(st["phase"], "purchase")
        self.assertTrue(st["promote_b5"])                         # no revision rounds in stage 0
        self.assertTrue(any("stage 0" in m for m in self.msgs))
        ap.step(st, procs)
        self.assertEqual(st["phase"], "purchase")                 # no credits yet
        self.bal = {"total_usable_credits": 500.0, "purchased_credits_remaining": 500.0}
        import spend
        spend_mark, spend.MARK = spend.MARK, self.tmp / "mark.json"
        # keep the test's own mark to the end: the real one has a budget, so planning would read the real ledger
        self.addCleanup(setattr, spend, "MARK", spend_mark)
        ap.step(st, procs)
        self.assertEqual(st["phase"], "run")
        self.t[0] = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.timezone.utc)
        ap.step(st, procs)
        self.assertEqual(sorted(st["running"]), ["1", "2"])        # L and H start; S waits for its live check
        self.assertTrue(any("live check" in m for m in self.msgs))
        ap.live_ok = lambda s: True
        ap.step(st, procs)
        self.assertEqual(sorted(st["running"]), ["1", "2", "5"])   # the stream runs beside them in its own lane

    def test_stage0_quota_with_enough_windows_reports(self):
        ap_n, ap.n_stage0_done = ap.n_stage0_done, lambda: 9
        try:
            st, procs = ap.load_state(), {}
            self.t[0] = ap.STAGE0_AT
            self.rc["0"] = 5
            ap.step(st, procs); ap.step(st, procs)
            self.assertEqual(st["phase"], "purchase")  # 9/10 done when the allowance ran out: report, no day lost
        finally:
            ap.n_stage0_done = ap_n

    def test_bad_stage0_holds(self):
        ap.stage0_report = lambda: {"windows": 4, "spent": 1.0, "cost_complete": True, "rate": 0.25,
                                    "windows_with_revisions": 2, "raw_alert_reads": 0, "f1_by_dataset": {}}
        st, procs = ap.load_state(), {}
        self.t[0] = ap.STAGE0_AT
        ap.step(st, procs); ap.step(st, procs)
        self.assertEqual(st["phase"], "purchase")
        self.assertIn("4/10", st["hold"])
        self.bal = {"total_usable_credits": 500.0, "purchased_credits_remaining": 500.0}
        ap.step(st, procs)
        self.assertEqual(st["phase"], "purchase")                 # held despite credits
        (self.tmp / "GO").write_text("")
        import spend
        spend_mark, spend.MARK = spend.MARK, self.tmp / "mark.json"
        try:
            ap.step(st, procs)
        finally:
            spend.MARK = spend_mark
        self.assertEqual(st["phase"], "run")


class PlanBalance(unittest.TestCase):
    """2026-12-05: auto refill up to a total budget; the plan uses budget - spend, not the portal balance."""

    def setUp(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        import spend
        self.tmp = tempfile.TemporaryDirectory()
        self.mark = Path(self.tmp.name) / "mark.json"
        self.json = json
        self.p = [mock.patch.object(spend, "MARK", self.mark),
                  mock.patch.object(spend, "ledger", lambda: {"a": 8.35, "b": 50.0})]
        for x in self.p:
            x.start()

    def tearDown(self):
        for x in self.p:
            x.stop()
        self.tmp.cleanup()

    def test_budget_minus_spend(self):
        self.mark.write_text(self.json.dumps({"balance": 200, "estimated": 8.35, "purchased": 200, "budget": 475}))
        self.assertAlmostEqual(ap.plan_balance({}, 30.0), 475 - 50 * 1.10)
        self.assertAlmostEqual(ap.plan_balance({"k": 1.3}, 30.0), 475 - 50 * 1.3 * 1.10)
        self.assertAlmostEqual(ap.plan_balance({"k": 0.8}, 30.0), 475 - 50 * 1.10)  # k < 1 never loosens it

    def test_no_budget_uses_portal(self):
        self.mark.write_text(self.json.dumps({"balance": 200, "estimated": 8.35, "purchased": 200}))
        self.assertEqual(ap.plan_balance({}, 123.0), 123.0)


class AdoptAndRetry(unittest.TestCase):
    """A restarted autopilot adopts stage processes still running from the last copy; RETRY_<stage> re-queues."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = Path(tempfile.mkdtemp())
        self.saved = (ap.AP, ap.live_stage_pid, ap.log)
        ap.AP = self.tmp
        ap.log = lambda m: None
        self.live = {}
        ap.live_stage_pid = lambda s: self.live.get(s)

    def tearDown(self):
        ap.AP, ap.live_stage_pid, ap.log = self.saved

    def test_adopted_runs_until_pid_gone_then_reads_exit_from_log(self):
        self.live["2"] = 42
        (self.tmp / "stage_2.log").write_text("=== x start stage 2\nstopped (exit 4): old\n"
                                              "=== y start stage 2\n+ python3 batch.py\n")
        a = ap.Adopted("2", 42)
        self.assertIsNone(a.poll())
        del self.live["2"]
        self.assertEqual(a.poll(), 0)  # the failure belongs to an earlier start
        with (self.tmp / "stage_2.log").open("a") as f:
            f.write("stopped (exit 4): python3 batch.py H1_main\n")
        self.assertEqual(a.poll(), 4)
        self.live["2"] = 43  # a new process for the same stage is not ours
        self.assertEqual(a.poll(), 4)

    def test_retry_file_requeues_failed_stage(self):
        st = {"failed": ["1", "2"], "skipped": ["8"]}
        (self.tmp / "RETRY_1").touch()
        (self.tmp / "RETRY_8").touch()
        ap.retry_requests(st)
        self.assertEqual((st["failed"], st["skipped"]), (["2"], []))
        self.assertEqual(list(self.tmp.glob("RETRY_*")), [])

    def test_retry_reopens_a_finished_lane(self):
        st = {"failed": ["B2"], "skipped": [], "lane_done": ["L", "S"]}
        (self.tmp / "RETRY_B2").touch()
        ap.retry_requests(st)
        self.assertEqual((st["failed"], st["lane_done"]), ([], ["S"]))


if __name__ == "__main__":
    unittest.main()
