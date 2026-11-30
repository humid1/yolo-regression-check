import contextlib
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from yolo_regression.__main__ import main
from yolo_regression.coco_metrics import evaluate_coco_metrics
from yolo_regression.inputs import Dataset, Detection, Image, Label

PROJECT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(find_spec("faster_coco_eval"), "Install the metrics extra to test COCO AP")
class CocoMetricsTests(unittest.TestCase):
    def test_empty_export_scores_zero_and_unsupported_classes_are_null(self):
        images = {7: Image(7, "7.png", 200, 200), "no_objects": Image("no_objects", "empty.png", 200, 200)}
        box = (15, 10, 110, 110)
        label = Label(0, 7, 8, box, False, coco_area=400)
        dataset = Dataset(images, {8: "small mask extent", 42: "no ground truth"}, [label])
        metrics = evaluate_coco_metrics(dataset, [Detection(7, 8, box, 0.125)], [])
        self.assertAlmostEqual(metrics.map50_95.baseline, 1)
        self.assertEqual(metrics.map50_95.candidate, 0)
        self.assertAlmostEqual(metrics.map50_95.delta_pp, -100)
        self.assertAlmostEqual(metrics.map_small.baseline, 1)
        self.assertIsNone(metrics.map_large.baseline)
        supported, absent = metrics.classes
        self.assertEqual([supported.category_id, absent.category_id], [8, 42])
        self.assertEqual(supported.ap75.candidate, 0)
        self.assertIsNone(absent.ap50_95.baseline)
        self.assertIsNone(absent.ap50_95.delta_pp)

    def test_shifted_box_scores_at_ap50_but_not_ap75(self):
        image = Image("val-a", "val-a.jpg", 100, 100)
        truth = (10, 10, 10, 10)
        dataset = Dataset({image.id: image}, {0: "item"}, [Label(0, image.id, 0, truth, False)])
        metrics = evaluate_coco_metrics(dataset, [Detection(image.id, 0, truth, 0.9)],
                                        [Detection(image.id, 0, (13, 10, 10, 10), 0.9)])
        self.assertAlmostEqual(metrics.classes[0].ap50.candidate, 1)
        self.assertEqual(metrics.classes[0].ap75.candidate, 0)
        self.assertAlmostEqual(metrics.classes[0].ap50_95.candidate, 0.1)

    def test_cli_coco_ap_uses_full_exports_and_keeps_fixed_threshold_gate(self):
        with tempfile.TemporaryDirectory(dir=PROJECT) as directory:
            root = Path(directory)
            truth = {"image_id": "scene", "category_id": 0, "bbox": [5, 5, 10, 10]}
            documents = {
                "annotations": {
                    "images": [{"id": "scene", "file_name": "scene.jpg", "width": 80, "height": 80}],
                    "categories": [{"id": 0, "name": "part"}], "annotations": [truth],
                },
                "baseline": [{**truth, "score": 0.8}],
                "candidate": [{**truth, "score": 0.2}],
            }
            for name, value in documents.items():
                (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
            args = ["--annotations", str(root / "annotations.json"), "--baseline", str(root / "baseline.json"),
                    "--candidate", str(root / "candidate.json"), "--output", str(root / "report.html"),
                    "--json-output", str(root / "report.json"), "--max-new-misses", "0"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args), 1)
                before = json.loads((root / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(main([*args, "--coco-metrics"]), 1)
            after = json.loads((root / "report.json").read_text(encoding="utf-8"))
            self.assertIsNone(before["coco_metrics"])
            self.assertEqual(after["gate_failures"], before["gate_failures"])
            self.assertEqual(after["new_misses"], 1)
            self.assertAlmostEqual(after["coco_metrics"]["map50_95"]["candidate"], 1)
            self.assertEqual(after["coco_metrics"]["map50_95"]["delta_pp"], 0)
            self.assertIn("COCO 边界框指标", (root / "report.html").read_text(encoding="utf-8"))
