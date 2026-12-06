import datetime as dt
import tempfile
import unittest
from pathlib import Path

import plain_updates as pu


class Plain(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "runs" / "autopilot").mkdir(parents=True)
        (self.tmp / "runs" / "H1_main-r1" / "predictions").mkdir(parents=True)
        (self.tmp / "runs" / "learning_native-train-r1" / "predictions").mkdir(parents=True)
        self.saved = (pu.HERE, pu.AP, pu._ledger, pu._mark, pu.send)
        pu.HERE, pu.AP = self.tmp, self.tmp / "runs" / "autopilot"
        self.led = {"old": 8.35, "H1_main-r1": 1.0}
        pu._ledger = lambda: dict(self.led)
        pu._mark = lambda: {"estimated": 9.35, "budget": 475}
        pu.send = lambda m: None

    def tearDown(self):
        pu.HERE, pu.AP, pu._ledger, pu._mark, pu.send = self.saved

    def test_stage_cost_counts_only_its_own_folders_since_start(self):
        st = {"running": {"2": {}}, "done": [], "failed": []}
        (pu.AP / "stage_2.log").write_text("old line runs/learning_native-train-r1\n")
        pu.begin(st, "2")
        with (pu.AP / "stage_2.log").open("a") as f:
            f.write("+ python3 batch.py H1_main -> runs/H1_main-r1\n")
        self.led["H1_main-r1"] = 4.0               # +3.00 for this stage
        self.led["learning_native-train-r1"] = 2.0  # another stage's folder, named before this start
        (self.tmp / "runs" / "H1_main-r1" / "predictions" / "w1.json").write_text("{}")
        self.assertEqual(pu.stage_cost(st, "2"), (3.0, 1))
        self.assertIn("about $3.00", pu.finished(st, "2", 190.0))
        self.assertIn("$5.00 spent of the $475 budget", pu.money(None))

    def test_folders_found_from_commands_before_they_are_printed(self):
        runs = self.tmp / "runs"
        for d in ("native_stream-stream-r1", "H1_main-r2", "H1_main-cptc2018-r1", "H1_main-other-r1"):
            (runs / d / "predictions").mkdir(parents=True)
        (runs / "H1_main-cptc2018-r1" / "run.json").write_text('{"data_root": "/data/ext_datasets/cptc2018"}')
        (runs / "H1_main-other-r1" / "run.json").write_text('{"data_root": "/data/ext_datasets/other"}')
        (pu.AP / "stage_5.log").write_text(
            "+ python3 learning.py stream --condition native_stream --repeat 1 --execute --cap-usd 108.00\n"
            "+ python3 batch.py H1_main --repeat 2 --execute --cap-usd 45.00\n"
            "+ python3 batch.py H1_main --data-root cptc2018 --repeat 1 --execute --cap-usd 8\n"
            "+ python3 batch.py H1_main --repeat 3 --execute\n")  # not started yet: no folder, not counted
        (runs / "native_stream-stream-r1" / "predictions" / "w1.json").write_text("{}")
        self.assertEqual(pu._log_dirs("5", 0), {"native_stream-stream-r1", "H1_main-r2", "H1_main-cptc2018-r1"})
        self.assertEqual(pu.stage_cost({"stage_info": {"5": {"offset": 0, "ledger0": {}}}}, "5")[1], 1)

    def test_begin_keeps_first_start(self):
        st = {}
        pu.begin(st, "1")
        first = st["stage_info"]["1"]["since"]
        pu.begin(st, "1")
        self.assertEqual(st["stage_info"]["1"]["since"], first)

    def test_digest_and_timing(self):
        st = {"running": {}, "done": ["1"], "failed": [], "stage_info": {}}
        msg = pu.digest(st, lambda s: 18, 180.0, paused=False)
        self.assertIn("Finished: step 1", msg)
        self.assertIn("Nous account balance right now: $180.00", msg)
        t = dt.datetime(2026, 12, 6, tzinfo=dt.timezone.utc)
        self.assertTrue(pu.digest_due(st, t))
        st["last_digest"] = (t - dt.timedelta(minutes=30)).isoformat()
        self.assertFalse(pu.digest_due(st, t))


if __name__ == "__main__":
    unittest.main()
