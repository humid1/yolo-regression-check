import json
import tempfile
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from yolo_regression.evaluation import compare
from yolo_regression.inputs import load_dataset, load_predictions
from yolo_regression.workflow import ComparisonOptions, run_comparison

PROJECT = Path(__file__).resolve().parents[1]
DEMO = PROJECT / "demo"


class SliceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=PROJECT)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.groups = self.root / "groups.json"
        self.html = self.root / "report.html"
        self.summary = self.root / "summary.json"

    def compare(self, slices_file, **kwargs):
        return run_comparison(DEMO / "annotations.json", DEMO / "baseline.json", DEMO / "candidate-equal-recall.json",
                              self.html, options=ComparisonOptions(), slices_file=slices_file, **kwargs)

    def test_overlapping_groups_explain_equal_overall_recall(self):
        path = DEMO / "slices.json"
        run = self.compare(path, json_output=self.summary)
        self.assertTrue(all(c.baseline_tp == c.candidate_tp for c in run.comparison.classes))
        metrics = run.slice_metrics
        self.assertEqual(metrics.definition_sha256, sha256(path.read_bytes()).hexdigest())
        self.assertEqual((metrics.covered_images, metrics.total_slices), (5, 3))
        night, camera, day = metrics.slices
        self.assertEqual((night.name, night.images, night.ground_truth), ("lighting/night", 2, 2))
        self.assertEqual((night.baseline_recall, night.candidate_recall, night.recall_delta_pp), (1, 0.5, -50))
        self.assertEqual((night.new_misses, night.evidence_image_ids), (1, [1]))
        self.assertEqual((camera.recall_delta_pp, camera.evidence_image_ids), (-25, [1]))
        self.assertEqual((day.recall_delta_pp, day.recovered, day.evidence_image_ids), (25, 1, []))
        self.assertEqual(json.loads(self.summary.read_text(encoding="utf-8"))["slice_metrics"], asdict(metrics))
        self.assertIn("100.0% → 50.0%", self.html.read_text(encoding="utf-8"))

    def test_invalid_groups_do_not_publish_a_report(self):
        invalid = [[], {}, [2], [{"name": "  ", "image_ids": [1]}],
                   [{"name": "a", "image_ids": [1]}, {"name": "a", "image_ids": [2]}]]
        invalid.extend([{"name": "a", "image_ids": ids}] for ids in ([], "12", [1, 1], [99], ["1"], [True]))
        for data in invalid:
            with self.subTest(data=data):
                self.groups.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.compare(self.groups, json_output=self.summary)
                self.assertFalse(self.html.exists())
                self.assertFalse(self.summary.exists())

    def test_slices_file_cannot_be_overwritten_by_json_output(self):
        content = (DEMO / "slices.json").read_bytes()
        self.groups.write_bytes(content)
        with self.assertRaises(ValueError):
            self.compare(self.groups, json_output=self.groups)
        self.assertEqual(self.groups.read_bytes(), content)
        self.assertFalse(self.html.exists())

    def test_slice_counts_match_evaluation_on_each_subset(self):
        definitions = json.loads((DEMO / "slices.json").read_text(encoding="utf-8"))
        groups = {row["name"]: row["image_ids"] for row in definitions}
        raw = json.loads((DEMO / "annotations.json").read_text(encoding="utf-8"))
        options = ComparisonOptions(confidence=0.4, iou=0.6, min_localization_drop=0.01)
        path = self.root / "subset.json"
        run = run_comparison(DEMO / "annotations.json", DEMO / "baseline.json", DEMO / "candidate.json", self.html,
                             options=options, slices_file=DEMO / "slices.json")
        dataset = run.comparison.dataset
        baseline = load_predictions(DEMO / "baseline.json", dataset)
        candidate = load_predictions(DEMO / "candidate.json", dataset)
        for row in run.slice_metrics.slices:
            with self.subTest(name=row.name):
                ids = groups[row.name]
                subset = {**raw, "images": [i for i in raw["images"] if i["id"] in ids],
                          "annotations": [a for a in raw["annotations"] if a["image_id"] in ids]}
                path.write_text(json.dumps(subset), encoding="utf-8")
                direct = compare(load_dataset(path), [b for b in baseline if b.image_id in ids],
                                 [b for b in candidate if b.image_id in ids], options.confidence, options.iou,
                                 options.min_localization_drop)
                expected = [sum(getattr(c, key) for c in direct.classes) for key in
                            ("total", "baseline_tp", "candidate_tp", "new_misses", "recovered",
                             "added_fp", "localization_regressions")]
                self.assertEqual([row.ground_truth, row.baseline_tp, row.candidate_tp, row.new_misses,
                                  row.recovered, row.added_false_positives, row.localization_regressions], expected)
