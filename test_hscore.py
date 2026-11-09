import math, unittest
from hscore import score_window, calibration, citation_check, compare

IDS = list("abcdef")
LAB = {"a": "c1", "b": "c1", "c": "c1", "d": "c2", "e": "c2", "f": "background"}


def pred(*groups):
    return {"window_id": "w", "groups": [{"group_id": f"g{i}", "event_ids": list(g), "confidence": 0.5}
                                         for i, g in enumerate(groups)]}


class T(unittest.TestCase):
    def test_hand_computed(self):
        r = score_window(pred("abd", "cef"), IDS, LAB)
        self.assertAlmostEqual(r["precision"], 1 / 6)
        self.assertAlmostEqual(r["recall"], 1 / 4)
        self.assertAlmostEqual(r["f1"], 0.2)
        self.assertAlmostEqual(r["fcr"], 0.5)
        self.assertAlmostEqual(r["purity"], 0.5)
        self.assertAlmostEqual(r["recovery"], 0.5)

    def test_perfect(self):
        r = score_window(pred("abc", "de"), IDS, LAB)
        for m in ("precision", "recall", "f1", "purity", "recovery"):
            self.assertEqual(r[m], 1.0)
        self.assertEqual(r["fcr"], 0.0)

    def test_empty_prediction(self):
        r = score_window(pred(), IDS, LAB)
        self.assertEqual(r["f1"], 0.0)
        self.assertIsNone(r["precision"])
        self.assertEqual(r["recovery"], 0.0)

    def test_background_only_group_has_zero_purity(self):
        r = score_window(pred("f", "abc"), IDS, LAB)
        self.assertAlmostEqual(r["purity"], 3 / 4)

    def test_attack_with_background_is_not_fcr(self):
        r = score_window(pred("abcf"), IDS, LAB)
        self.assertEqual(r["fcr"], 0.0)
        self.assertAlmostEqual(r["precision"], 3 / 6)

    def test_missing_label_raises(self):
        with self.assertRaises(ValueError):
            score_window(pred("ab"), IDS + ["z"], LAB)

    def test_calibration_perfect(self):
        g = [{"confidence": 1.0, "correct": True}, {"confidence": 0.0, "correct": False}]
        c = calibration(g)
        self.assertEqual(c["ece"], 0.0)
        self.assertEqual(c["brier"], 0.0)

    def test_citations(self):
        a = {"groups": [{"rationale": "see aaaaaaaaaaaaaaaa and bbbbbbbbbbbbbbbb"}]}
        self.assertEqual(citation_check(a, {"aaaaaaaaaaaaaaaa"}), {"cited": 2, "invalid": 1})

    def test_compare_sign(self):
        mk = lambda n, v: {"run": n, "per_window": {f"w{i}": {"f1": x} for i, x in enumerate(v)}}
        c = compare(mk("a", [0.9, 0.8, 0.7, 0.9]), mk("b", [0.5, 0.4, 0.5, 0.6]))
        self.assertTrue(c["a_beats_b"])
        self.assertGreater(c["mean_diff"], 0)



class More(unittest.TestCase):
    def test_deferral(self):
        from hscore import deferral
        g = [{"confidence": 0.9, "n": 4, "purity": 1.0, "correct": True},
             {"confidence": 0.4, "n": 4, "purity": 0.25, "correct": False}]
        d = {x["threshold"]: x for x in deferral(g)}
        self.assertEqual(d[0.0]["deferred"], 0.0)
        self.assertEqual(d[0.5]["deferred"], 0.5)
        self.assertEqual(d[0.5]["purity_kept"], 1.0)
        self.assertEqual(d[0.5]["correct_kept"], 1.0)
        self.assertIsNone(d[0.9]["purity_kept"] if d[0.9]["groups_kept"] == 0 else None)

    def test_dataset_of(self):
        import tempfile, json
        from pathlib import Path
        from hscore import dataset_of
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a.jsonl", Path(t) / "b.jsonl"
            a.write_text(json.dumps({"detector": "wazuh"}) + "\n" + json.dumps({"detector": "aminer"}) + "\n")
            b.write_text(json.dumps({"detector": "wazuh"}) + "\n" + json.dumps({"detector": "suricata"}) + "\n")
            self.assertEqual((dataset_of(a), dataset_of(b)), ("ait-ads", "stealthcup"))

    def test_dataset_of_manifest(self):
        """External roots name their dataset in windows/manifest.json; that wins over detectors."""
        import tempfile, json
        from pathlib import Path
        from hscore import dataset_of
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "windows" / "test").mkdir(parents=True)
            w = Path(t) / "windows" / "test" / "test-001.jsonl"
            w.write_text(json.dumps({"detector": "suricata"}) + "\n")
            self.assertEqual(dataset_of(w), "stealthcup")
            (Path(t) / "windows" / "manifest.json").write_text(json.dumps({"dataset": "cptc2018", "windows": {}}))
            self.assertEqual(dataset_of(w), "cptc2018")


unittest.main()
