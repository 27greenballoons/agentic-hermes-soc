"""Offline tests for autopilot.py's decisions (no model calls, no portal, no processes). Run: python3 test_autopilot.py"""
import datetime as dt
import unittest

import autopilot as ap

T0 = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.timezone.utc)


def fresh():
    return {"phase": "run", "done": [], "skipped": [], "failed": [], "running": {}, "notes": [], "notified": []}


def flat(stage, rate):  # every stage costs $10 at rate 1.0
    return 10.0 * rate


class NextStage(unittest.TestCase):
    def test_lanes_start_with_main_and_respect_deps(self):
        st = fresh()
        self.assertEqual(ap.next_stage(st, "L", T0, 500, 1.0, flat)[0], "1")
        self.assertEqual(ap.next_stage(st, "H", T0, 500, 1.0, flat)[0], "2")
        st["done"] = ["2", "4", "6a", "6b", "8"]
        st["running"] = {"3": {"lane": "L", "reserve": 0}, "5": {"lane": "L", "reserve": 0}}
        s, why = ap.next_stage(st, "H", T0, 500, 1.0, flat)
        self.assertIsNone(s)  # B1 needs stage 1 (learning) done
        self.assertIn("waits", why)
        st["done"].append("1")
        self.assertEqual(ap.next_stage(st, "H", T0, 500, 1.0, flat)[0], "B1")

    def test_main_holds_never_skips(self):
        st = fresh()
        s, why = ap.next_stage(st, "L", T0, 45, 1.0, flat)  # 10 needed, 45 - 40 floor = 5 free
        self.assertIsNone(s)
        self.assertIn("never skipped", why)
        self.assertEqual(st["skipped"], [])

    def test_stages_ahead_are_reserved_and_backups_first_fit(self):
        st = fresh()
        st["done"] = ["1", "2", "4", "6a", "6b", "8"]  # 3, 5, 7a, 7b still ahead of B1: 4 x 10 = 40 reserved
        self.assertEqual(ap.next_stage(st, "H", T0, 100, 1.0, flat)[0], "B1")   # 100 - 40 floor - 40 = 20 >= 10
        self.assertIsNone(ap.next_stage(st, "H", T0, 85, 1.0, flat)[0])         # 5 free < 10: waits, not skipped
        self.assertEqual(st["skipped"], [])
        late = dt.datetime(2026, 11, 19, tzinfo=dt.timezone.utc)
        st2 = fresh()
        st2["done"] = [s for s in ap.MAIN]
        big = lambda s, r: 100.0 if s == "B1" else 10.0
        s, _ = ap.next_stage(st2, "H", late, 60, 1.0, big)  # floor released; B1 (100) can never fit: skipped
        self.assertEqual(s, "B3")
        self.assertIn("B1", st2["skipped"])

    def test_core_ahead_blocks_later_main(self):
        st = fresh()
        st["done"] = ["1", "2", "3"]
        # lane L wants 5 (core) - fine; lane H wants 4; with 50: 4 needs 10, ahead none -> starts
        self.assertEqual(ap.next_stage(st, "H", T0, 50, 1.0, flat)[0], "4")
        st["running"] = {"4": {"lane": "H", "reserve": 10.0}}
        self.assertEqual(ap.next_stage(st, "L", T0, 60, 1.0, flat)[0], "5")
        st["done"] += ["4", "5"]
        st["running"] = {}
        # 7a (lane L) has 6a, 6b ahead (lane H, not started): 45 - 40 - 20 = -15 -> waits for them
        s, why = ap.next_stage(st, "L", T0, 45, 1.0, flat)
        self.assertIsNone(s)

    def test_running_stages_are_reserved(self):
        st = fresh()
        st["running"] = {"2": {"lane": "H", "reserve": 50.0}}
        s, why = ap.next_stage(st, "L", T0, 95, 1.0, flat)  # 95 - 50 - 40 = 5 < 10
        self.assertIsNone(s)

    def test_floor_and_last_start(self):
        st = fresh()
        late = dt.datetime(2026, 11, 18, 1, 0, tzinfo=dt.timezone.utc)
        self.assertEqual(ap.next_stage(st, "L", late, 20, 1.0, flat)[0], "1")  # floor released: 20 >= 10
        self.assertIsNone(ap.next_stage(st, "L", T0, 20, 1.0, flat)[0])        # before: 20 - 40 < 10
        end = dt.datetime(2026, 11, 24, 0, 0, tzinfo=dt.timezone.utc)
        self.assertIsNone(ap.next_stage(fresh(), "L", end, 500, 1.0, flat)[0])

    def test_promote_b5(self):
        st = fresh()
        st["promote_b5"] = True
        h = ap.order(st)["H"]
        self.assertEqual(h[h.index("8") + 1], "B5")
        self.assertLess(ap.priority(st).index("B5"), ap.priority(st).index("B1"))
        self.assertEqual(sorted(h), sorted(ap.LANES["H"]))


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

    def simulate(self, rate):
        st, bal, t = fresh(), 500.0, T0
        spent = 0.0
        for _ in range(200):
            progressed = False
            n_skipped = len(st["skipped"])
            for lane in ap.LANES:
                s, why = ap.next_stage(st, lane, t, bal, rate)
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
        for rate in (0.25, 0.35, 0.45, 0.55, 0.70, 0.90):
            st, spent = self.simulate(rate)
            self.assertLessEqual(spent, 500.0, rate)
            self.assertTrue({"1", "2", "3", "4", "5"} <= set(st["done"]), (rate, st["done"]))
        st, _ = self.simulate(0.25)
        self.assertIn("B1", st["done"])  # cheap scenario: backups run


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
                                                  "notify", "write_stage0_report", "recut_rate")}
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
        ap.write_stage0_report = lambda rep: None
        ap.recut_rate = lambda st: 0.35

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(ap, k, v)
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
        try:
            ap.step(st, procs)
        finally:
            spend.MARK = spend_mark
        self.assertEqual(st["phase"], "run")
        self.t[0] = dt.datetime(2026, 11, 12, 12, 0, tzinfo=dt.timezone.utc)
        ap.step(st, procs)
        self.assertEqual(sorted(st["running"]), ["1", "2"])        # both lanes start their first core stage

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


if __name__ == "__main__":
    unittest.main()
