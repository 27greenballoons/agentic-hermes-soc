import datetime as dt
import unittest

import plain_updates as pu
import watchdog as w

T = dt.datetime(2026, 12, 6, 3, 0, tzinfo=dt.timezone.utc)


class Checks(unittest.TestCase):
    def setUp(self):
        self.saved = (pu._mark, pu._ledger, pu.stage_cost)
        self.spent = [10.0]
        pu._mark = lambda: {"estimated": 0.0, "budget": 475}
        pu._ledger = lambda: {"a": self.spent[0]}
        self.cost = {"2": (5.0, 3)}
        pu.stage_cost = lambda st, s: self.cost.get(s, (0.0, 0))

    def tearDown(self):
        pu._mark, pu._ledger, pu.stage_cost = self.saved

    def keys(self, st, wd, t=T, p=None, alive=True, paused=False):
        return {k for k, _ in w.checks(st, wd, t, p or {"logged_in": True, "total_usable_credits": 150.0},
                                        alive, paused)}

    def st(self, **kw):
        return {"phase": "run", "running": {"2": {}}, "done": [], "skipped": [], "failed": [], "rate": 0.6, **kw}

    def test_quiet_when_normal(self):
        self.assertEqual(self.keys(self.st(), {}), set())

    def test_fast_spending_and_budget(self):
        wd = {"spend_hist": [[(T - dt.timedelta(minutes=60)).isoformat(), 0.0]]}
        self.spent[0] = 50.0
        self.assertIn("fast", self.keys(self.st(), wd))
        self.spent[0] = 440.0
        self.assertIn("budget90", self.keys(self.st(), {}))

    def test_stage_overrun_and_low_balance(self):
        self.cost["2"] = (150.0, 100)   # expected 150 x 0.6 = 90; x1.25 = 112.5
        self.assertIn("over:2", self.keys(self.st(), {}))
        self.assertIn("lowbal", self.keys(self.st(), {}, p={"logged_in": True, "total_usable_credits": 5.0}))

    def test_stall_idle_dead_login_quota_failed(self):
        wd = {}
        self.keys(self.st(), wd, t=T - dt.timedelta(minutes=61))
        self.assertIn("stall:2", self.keys(self.st(), wd))
        idle = {"phase": "run", "running": {}, "done": [], "skipped": [], "failed": ["2"],
                "quota_wait_until": (T + dt.timedelta(minutes=10)).isoformat()}
        wd = {"idle_since": (T - dt.timedelta(minutes=31)).isoformat()}
        k = self.keys(idle, wd, alive=False, p={"logged_in": False})
        self.assertTrue({"idle", "dead", "login", "quota", "failed:2"} <= k)
        self.assertNotIn("failed:2", self.keys(idle, wd))   # reported once
        self.assertNotIn("idle", self.keys(idle, {"idle_since": T.isoformat()}, paused=True))

    def test_deadline(self):
        late = w.ap.LAST_START - dt.timedelta(hours=6)
        self.assertIn("deadline", self.keys(self.st(done=["1"]), {}, t=late))


if __name__ == "__main__":
    unittest.main()
