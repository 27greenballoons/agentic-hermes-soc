import math, unittest
from hscore import score_window, calibration, citation_check, compare, usage_from_obj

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
        self.assertEqual(citation_check(a, {"aaaaaaaaaaaaaaaa"}), {"cited": 2, "invalid": 1, "misplaced": 0})

    def test_citation_in_other_group_is_misplaced(self):
        x, y = "a" * 16, "b" * 16
        a = {"groups": [{"group_id": "g1", "event_ids": [x], "rationale": f"{x} then {y}"},
                        {"group_id": "g2", "event_ids": [y], "rationale": ""}]}
        self.assertEqual(citation_check(a, {x, y}), {"cited": 2, "invalid": 0, "misplaced": 1})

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


class Secondary(unittest.TestCase):
    """Secondary metrics added 2026-12-03 (hscore docstring), hand-computed."""

    def test_precision_splits_into_fcr_and_noise(self):
        for groups in (("abd", "cef"), ("abcf",), ("abc", "de"), ("abcdef",), ("af", "bd", "ce")):
            r = score_window(pred(*groups), IDS, LAB)
            self.assertAlmostEqual(r["precision"] + r["fcr"] + r["noise_rate"], 1.0, msg=groups)

    def test_worked_example(self):
        # {A1,A2,A3}, {B1,B2,noise}: pair F1 0.8 (doc example)
        r = score_window(pred("abc", "def"), IDS, LAB)
        self.assertAlmostEqual(r["f1"], 0.8)
        self.assertAlmostEqual(r["noise_rate"], 2 / 6)
        self.assertAlmostEqual(r["bcubed_precision"], (3 + 0.5 + 0.5 + 0) / 6)
        self.assertAlmostEqual(r["bcubed_recall"], 1.0)
        self.assertAlmostEqual(r["bcubed_f1"], 0.8)
        self.assertAlmostEqual(r["campaign_f1"], (1.0 + 2 * 2 / (3 + 2)) / 2)
        self.assertAlmostEqual(r["dominance"], 3 / 4)

    def test_big_campaign_hides_a_missed_small_one(self):
        ids = [f"A{i}" for i in range(20)] + [f"B{i}" for i in range(4)]
        lab = {e: "c1" if e[0] == "A" else "c2" for e in ids}
        r = score_window(pred(ids[:20], *[[e] for e in ids[20:]]), ids, lab)
        self.assertAlmostEqual(r["f1"], 2 * 190 / 196 / (1 + 190 / 196))   # 0.984: pairs hide the miss
        self.assertAlmostEqual(r["bcubed_f1"], 2 * (20 / 24) / (1 + 20 / 24))  # 0.909
        self.assertAlmostEqual(r["campaign_f1"], (1.0 + 2 / 5) / 2)        # 0.70: the miss counts fully
        self.assertAlmostEqual(r["dominance"], 190 / 196)

    def test_perfect_and_empty(self):
        r = score_window(pred("abc", "de"), IDS, LAB)
        for m in ("bcubed_precision", "bcubed_recall", "bcubed_f1", "campaign_f1"):
            self.assertEqual(r[m], 1.0)
        self.assertEqual(r["noise_rate"], 0.0)
        r = score_window(pred(), IDS, LAB)
        self.assertEqual(r["bcubed_f1"], 0.0)
        self.assertEqual(r["campaign_f1"], 0.0)
        self.assertIsNone(r["bcubed_precision"])
        self.assertIsNone(r["noise_rate"])

    def test_background_only_group(self):
        lab = dict(LAB, e="background")  # c1 = abc, c2 = d only, noise e f
        r = score_window(pred("abc", "ef"), IDS, lab)
        self.assertAlmostEqual(r["bcubed_precision"], 3 / 5)   # e and f each score 0
        self.assertAlmostEqual(r["bcubed_recall"], 1.0)        # d's campaign has 1 event: not counted
        self.assertAlmostEqual(r["campaign_f1"], (1.0 + 0.0) / 2)
        self.assertAlmostEqual(r["noise_rate"], 1 / 4)

    def test_no_campaign_window(self):
        lab = {e: "background" for e in IDS}
        r = score_window(pred("ab"), IDS, lab)
        for m in ("f1", "bcubed_f1", "campaign_f1", "dominance"):
            self.assertIsNone(r[m])



class LeadUsageCost(unittest.TestCase):
    def test_hermes_session_usage_counts_total_once(self):
        d = {"estimated_cost_usd": 0.114, "auxiliary": {"estimated_cost_usd": 0.002,
             "by_task": {"t": {"estimated_cost_usd": 0.002}}},
             "total_including_auxiliary": {"estimated_cost_usd": 0.116}, "input_tokens": 18}
        self.assertAlmostEqual(usage_from_obj(d)["cost_usd"], 0.116)
        self.assertAlmostEqual(usage_from_obj({"estimated_cost_usd": 0.2})["cost_usd"], 0.2)
        self.assertAlmostEqual(usage_from_obj({"cost_usd": 0.3, "estimated_cost_usd": 9})["cost_usd"], 0.3)

if __name__ == "__main__":
    unittest.main()
