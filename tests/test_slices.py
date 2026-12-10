import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from yolo_regression.__main__ import main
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
        self.policy = self.root / "policy.json"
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

    def test_scene_check_blocks_release_with_steady_per_class_recall(self):
        command = ["--annotations", str(DEMO / "annotations.json"), "--baseline", str(DEMO / "baseline.json"),
                   "--candidate", str(DEMO / "candidate-equal-recall.json"), "--gate-class", "0",
                   "--max-recall-drop-pp", "0", "--max-new-false-positives", "0",
                   "--slices-file", str(DEMO / "slices.json"), "--slice-gates-file", str(self.policy),
                   "--output", str(self.html), "--json-output", str(self.summary), "--top", "1"]
        self.policy.write_bytes((DEMO / "slice-gates.json").read_bytes())
        errors = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(errors):
            self.assertEqual(main(command), 1)
        data = json.loads(self.summary.read_text(encoding="utf-8"))
        self.assertEqual(data["gate_status"], "failed")
        self.assertEqual(data["gate_failures"], [])
        gate = data["slice_gate"]
        self.assertEqual(gate["policy_sha256"], sha256(self.policy.read_bytes()).hexdigest())
        self.assertEqual(gate["failures"], [
            {"slice_name": "lighting/night", "metric": "recall_drop_pp", "actual": 50, "limit": 10,
             "evidence_image_ids": [1]},
            {"slice_name": "lighting/night", "metric": "new_misses", "actual": 1, "limit": 0,
             "evidence_image_ids": [1]},
        ])
        self.assertIn("lighting/night", errors.getvalue())
        html = self.html.read_text(encoding="utf-8")
        self.assertIn("发布门禁未通过", html)
        self.assertIn("门禁失败证据", html)

        self.policy.write_text('[{"name":"lighting/night","max_recall_drop_pp":50,"max_new_misses":1}]',
                               encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(command), 0)
        self.assertEqual(json.loads(self.summary.read_text(encoding="utf-8"))["gate_status"], "passed")

    def test_background_scene_can_gate_false_positives_and_prioritize_its_image(self):
        raw = json.loads((DEMO / "annotations.json").read_text(encoding="utf-8"))
        raw["images"].append({"id": "background", "file_name": "background.jpg", "width": 100, "height": 100})
        annotations = self.root / "annotations.json"
        annotations.write_text(json.dumps(raw), encoding="utf-8")
        predictions = json.loads((DEMO / "candidate.json").read_text(encoding="utf-8"))
        predictions.append({"image_id": "background", "category_id": 0, "score": 0.9, "bbox": [5, 5, 10, 10]})
        candidate = self.root / "candidate.json"
        candidate.write_text(json.dumps(predictions), encoding="utf-8")
        self.groups.write_text('[{"name":"background","image_ids":["background"]}]', encoding="utf-8")
        self.policy.write_text('[{"name":"background","max_new_false_positives":0}]', encoding="utf-8")
        options = ComparisonOptions(top=1)
        run = run_comparison(annotations, DEMO / "baseline.json", candidate, self.html, options=options,
                             slices_file=self.groups, slice_gates_file=self.policy, json_output=self.summary)
        self.assertEqual(run.gate.status, "failed")
        failure = run.gate.slice_gate.failures[0]
        self.assertEqual((failure.actual, failure.evidence_image_ids), (1, ["background"]))
        samples = json.loads(self.summary.read_text(encoding="utf-8"))["sample_previews"]
        self.assertEqual([(row["image_id"], row["gate_evidence"]) for row in samples],
                         [("background", True), (3, False), (1, False)])
        self.policy.write_text('[{"name":"background","max_recall_drop_pp":0}]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "无可计分标注"):
            run_comparison(annotations, DEMO / "baseline.json", candidate, self.root / "invalid.html",
                           options=options, slices_file=self.groups, slice_gates_file=self.policy)
        self.assertFalse((self.root / "invalid.html").exists())

    def test_scene_policy_errors_are_reported_before_output(self):
        invalid = ('[]', '[{"name":"missing","max_new_misses":0}]', '[{"name":"lighting/night"}]',
                   '[{"name":"lighting/night","max_new_miss":0}]',
                   '[{"name":"lighting/night","max_new_misses":true}]',
                   '[{"name":"lighting/night","max_new_misses":0.5}]',
                   '[{"name":"lighting/night","max_recall_drop_pp":101}]',
                   '[{"name":"lighting/night","max_new_misses":0,"max_new_misses":1}]',
                   '[{"name":"lighting/night","max_new_misses":0},{"name":"lighting/night","max_new_misses":1}]')
        for data in invalid:
            with self.subTest(data=data):
                self.policy.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.compare(DEMO / "slices.json", slice_gates_file=self.policy, json_output=self.summary)
                self.assertFalse(self.html.exists())
                self.assertFalse(self.summary.exists())

        content = (DEMO / "slice-gates.json").read_bytes()
        self.policy.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "需要同时指定"):
            self.compare(None, slice_gates_file=self.policy)
        with self.assertRaisesRegex(ValueError, "JSON 输出路径"):
            self.compare(DEMO / "slices.json", slice_gates_file=self.policy, json_output=self.policy)
        self.assertEqual(self.policy.read_bytes(), content)
        self.assertFalse(self.html.exists())
