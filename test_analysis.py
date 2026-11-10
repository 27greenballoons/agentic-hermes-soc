"""Offline tests for clusters, the ACE-style baselines, compare.py and agreement.py. No model calls.
Run: python3 test_analysis.py"""
import json
import tempfile
import unittest
from pathlib import Path

import agreement
import baselines
import clusters
import compare
from common import DATA_DIR, read_window


def alert(eid, sec, **kw):
    base = {"event_id": eid, "ts": f"2026-01-01T00:{sec // 60:02d}:{sec % 60:02d}Z", "detector": "wazuh",
            "rule_id": kw.pop("rule", "100"), "host": None, "src_ip": None, "dst_ip": None, "user": None}
    return {**base, **kw}


class Clusters(unittest.TestCase):
    def test_link_within_gap_and_chain(self):
        a = [alert("a", 0, host="h1"), alert("b", 20, host="h1"), alert("c", 70, host="h1"),
             alert("d", 75, user="u1"), alert("e", 80, user="u1", host="h1")]
        got = sorted(sorted(g) for g in clusters.link_groups(a, 30))
        self.assertEqual(got, [["a", "b"], ["c", "d", "e"]])

    def test_ignored_values_do_not_link(self):
        a = [alert("a", 0, src_ip="127.0.0.1"), alert("b", 5, src_ip="127.0.0.1")]
        self.assertEqual(len(clusters.link_groups(a, 30)), 2)

    def test_real_window_partition_is_complete(self):
        al = read_window("dev-001")
        cl = clusters.build_clusters(al)
        ids = [e for c in cl for e in c["event_ids"]]
        self.assertEqual(sorted(ids), sorted(a["event_id"] for a in al))
        self.assertEqual([c["id"] for c in cl], [f"k{i + 1}" for i in range(len(cl))])

    def test_moved_clusters_ignores_names(self):
        a = [{"group_id": "g1", "clusters": ["k1", "k2"]}, {"group_id": "g2", "clusters": ["k3"]}]
        b = [{"group_id": "x", "clusters": ["k3"]}, {"group_id": "y", "clusters": ["k2", "k1"]}]
        self.assertEqual(clusters.moved_clusters(a, b), 0)
        c = [{"group_id": "g1", "clusters": ["k1"]}, {"group_id": "g2", "clusters": ["k2", "k3"]}]
        self.assertEqual(clusters.moved_clusters(a, c), 3)

    def test_annotate_without_analyst_file(self):
        with tempfile.TemporaryDirectory() as d:
            clusters.prepare(Path(d), read_window("dev-001"))
            rep = clusters.annotate(Path(d))
            self.assertEqual(rep, {"annotations_missing": 1})
            self.assertIn("attacker:", (Path(d) / "annotated_table.txt").read_text())

    def test_noroles_table_keeps_signatures_drops_roles(self):
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)
            clusters.prepare(w, read_window("dev-001"))
            sig = json.loads((w / "signatures.json").read_text())[0]["sig"]
            addr = json.loads((w / "addresses.json").read_text())[0]["value"]
            (w / "annotations.json").write_text(json.dumps({
                "signatures": [{"sig": sig, "technique": "T1046", "tactic": "discovery", "noise": False}],
                "addresses": [{"value": addr, "role": "attacker"}, {"value": "nope", "role": "target"}]}))
            rep = clusters.annotate(w, roles=False)
            txt = (w / "annotated_table.txt").read_text()
            self.assertIn("src:", txt)
            self.assertIn("T1046", txt)
            self.assertNotIn("attacker:", txt)
            self.assertEqual((rep["unknown_addresses"], rep["unlabelled_addresses"], rep["bad_roles"]), (0, 0, 0))
            self.assertEqual(json.loads((w / "annotations_clean.json").read_text())["addresses"], {})
            # default still splits by role and counts the address repairs
            rep = clusters.annotate(w)
            self.assertIn("attacker:", (w / "annotated_table.txt").read_text())
            self.assertEqual(rep["unknown_addresses"], 1)


class Baselines(unittest.TestCase):
    def test_gap_rule_chains(self):
        a = [alert("a", 0), alert("b", 40), alert("c", 80), alert("d", 200)]
        self.assertEqual(baselines.gap_groups(a, 50), [["a", "b", "c"], ["d"]])

    def test_null_only_links_loopback(self):
        a = [alert("a", 0, src_ip="127.0.0.1"), alert("b", 5, src_ip="127.0.0.1")]
        self.assertEqual(len(baselines.entity_groups(a, 60, ("src_ip",))), 2)
        self.assertEqual(len(baselines.entity_groups(a, 60, ("src_ip",), baselines.NULL_ONLY)), 1)


def write_run(root: Path, name: str, preds: dict) -> Path:
    d = root / name / "predictions"
    d.mkdir(parents=True)
    for w, groups in preds.items():
        (d / f"{w}.json").write_text(json.dumps({"window_id": w, "groups": groups}))
    return root / name


def truth_groups(w):
    lab = json.loads((DATA_DIR / "truth" / "dev" / f"{w}.json").read_text())["labels"]
    by = {}
    for e, c in lab.items():
        if c != "background":
            by.setdefault(c, []).append(e)
    return [{"group_id": c, "event_ids": ev, "confidence": 0.9} for c, ev in by.items()]


WINS = ["dev-001", "dev-002", "dev-006", "dev-007"]   # two per dataset


class Compare(unittest.TestCase):
    def test_perfect_beats_empty_and_missing_counts_zero(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good = write_run(root, "good", {w: truth_groups(w) for w in WINS})
            empty = write_run(root, "empty", {w: [] for w in WINS})
            r = compare.run([str(good)], [str(empty)], "dev", ",".join(WINS), "f1", None, False)
            by = {(v["stratum"]): v["verdict"] for v in r["verdicts"]}
            self.assertEqual(by["ait-ads"], "above every comparison")
            self.assertEqual(by["stealthcup"], "above every comparison")
            row = next(c for c in r["rows"] if c["stratum"] == "ait-ads")
            self.assertAlmostEqual(row["a"], 1.0)
            part = write_run(root, "part", {w: truth_groups(w) for w in WINS[1:]})
            r2 = compare.run([str(part)], [str(good)], "dev", ",".join(WINS), "f1", None, False)
            self.assertTrue(any("dev-001" in w for w in r2["warnings"]))
            row = next(c for c in r2["rows"] if c["stratum"] == "ait-ads")
            self.assertAlmostEqual(row["a"], 0.5)   # one window scored 0, one perfect

    def test_repeats_are_averaged_and_equivalence(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            good = write_run(root, "good", {w: truth_groups(w) for w in WINS})
            empty = write_run(root, "empty", {w: [] for w in WINS})
            r = compare.run([f"{good},{empty}"], [str(good)], "dev", ",".join(WINS), "f1", 0.05, False)
            row = next(c for c in r["rows"] if c["stratum"] == "stealthcup")
            self.assertAlmostEqual(row["a"], 0.5)
            self.assertIn("not shown equivalent", r["verdicts"][1]["verdict"])
            r = compare.run([str(good)], [str(good)], "dev", ",".join(WINS), "f1", 0.05, False)
            self.assertIn("equivalent within", r["verdicts"][1]["verdict"])


class Agreement(unittest.TestCase):
    def test_identical_repeats_agree_fully(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = [write_run(root, f"r{i}", {w: truth_groups(w) for w in WINS}) for i in range(3)]
            rows = agreement.collect(runs, "dev")
            self.assertTrue(rows and all(r["agreement"] == 1.0 for r in rows))
            self.assertTrue(all(r["correct"] for r in rows))

    def test_auroc(self):
        self.assertEqual(agreement.auroc([0.9, 0.8, 0.1], [True, True, False]), 1.0)
        self.assertEqual(agreement.auroc([0.5, 0.5], [True, False]), 0.5)
        self.assertIsNone(agreement.auroc([0.5], [True]))


if __name__ == "__main__":
    unittest.main()
