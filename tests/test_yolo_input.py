import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path

from yolo_regression.__main__ import main
from yolo_regression.inputs import YoloInput, load_annotations
from yolo_regression.manifest import main as create_manifest

PROJECT = Path(__file__).resolve().parents[1]
HAS_YOLO = find_spec("PIL") and find_spec("yaml")


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(workspace):
    from PIL import Image

    dataset = workspace / "dataset"
    specs = [("val/001.png", (100, 80)), ("val/part_A.png", (80, 60)), ("extra/shift.png", (100, 100))]
    for name, size in specs:
        path = dataset / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, "teal").save(path)
    for name, label in (("val/001.txt", "0 .25 .25 .2 .25\n"), ("extra/shift.txt", "1 .5 .5 .2 .2\n")):
        path = dataset / "labels" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(label, encoding="utf-8")
    (dataset / "splits").mkdir()
    (dataset / "splits/val.txt").write_text("../images/val/001.png\n../images/val/part_A.png\n", encoding="utf-8")
    (workspace / "data.yaml").write_text(
        "path: dataset\nval: [splits/val.txt, images/extra]\nnames: [washer, bolt]\n", encoding="utf-8",
    )
    first = {"image_id": 1, "category_id": 0, "bbox": [15, 10, 20, 20], "score": 0.9}
    second = {"image_id": "shift", "category_id": 1, "bbox": [40, 40, 20, 20], "score": 0.9}
    background = {"image_id": "part_A", "category_id": 0, "bbox": [5, 5, 20, 20], "score": 0.9}
    write_json(workspace / "baseline.json", [first, second])
    write_json(workspace / "candidate.json", [second, background])
    write_json(workspace / "coverage.json", {"image_ids": [1, "shift", "part_A"],
              "categories": [{"id": 0, "name": "washer"}, {"id": 1, "name": "bolt"}]})


@unittest.skipUnless(HAS_YOLO, "Install the yolo extra to test native annotations")
class YoloInputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=PROJECT)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        fixture(self.root)
        self.config = self.root / "data.yaml"

    def test_native_cli_pairs_with_ultralytics_ids_and_embeds_each_image_once(self):
        annotations = load_annotations(YoloInput(self.config))
        self.assertEqual(set(annotations.dataset.images), {1, "shift", "part_A"})
        self.assertEqual(next(label.box for label in annotations.dataset.labels if label.image_id == 1), (15, 10, 20, 20))

        report = self.root / "report.html"
        summary = self.root / "report.json"
        groups = self.root / "groups.json"
        write_json(groups, [{"name": "background", "image_ids": ["part_A"]}])
        args = ["--yolo-data", str(self.config), "--baseline", str(self.root / "baseline.json"),
                "--candidate", str(self.root / "candidate.json"), "--max-new-misses", "0",
                "--output", str(report), "--json-output", str(summary), "--slices-file", str(groups)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 1)
        data = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(data["provenance"]["annotation_format"], "yolo_txt")
        self.assertEqual((data["validation_images"], data["new_misses"], data["added_false_positives"]), (3, 1, 1))
        background = data["slice_metrics"]["slices"][0]
        self.assertEqual((data["slice_metrics"]["covered_images"], background["ground_truth"]), (1, 0))
        self.assertIsNone(background["recall_delta_pp"])
        self.assertEqual((background["added_false_positives"], background["evidence_image_ids"]), (1, ["part_A"]))
        html = report.read_text(encoding="utf-8")
        self.assertEqual(html.count("data:image/png;base64,"), 2)
        self.assertEqual(html.count('class="plane"'), 6)

    def test_rerooted_yaml_and_changed_labels_have_expected_fingerprints(self):
        original = load_annotations(YoloInput(self.config)).sha256
        self.config.write_text("path: stale\nval: [images/extra, splits/val.txt]\nnames: {1: bolt, 0: washer}\n",
                               encoding="utf-8")
        source = YoloInput(self.config, dataset_root=self.root / "dataset")
        self.assertEqual(load_annotations(source).sha256, original)
        (self.root / "dataset/labels/val/001.txt").write_text("0 .25 .25 .22 .25\n", encoding="utf-8")
        self.assertNotEqual(load_annotations(source).sha256, original)

    def test_manifest_verification_rejects_changes_to_native_labels(self):
        manifest_paths = []
        for name in ("baseline", "candidate"):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                create_manifest(["--yolo-data", str(self.config), "--predictions", str(self.root / f"{name}.json"),
                                 "--coverage", str(self.root / "coverage.json")])
            path = self.root / f"{name}-manifest.json"
            path.write_text(output.getvalue(), encoding="utf-8")
            manifest_paths.append(path)
        summary = self.root / "report.json"
        args = ["--yolo-data", str(self.config), "--baseline", str(self.root / "baseline.json"),
                "--candidate", str(self.root / "candidate.json"), "--baseline-manifest", str(manifest_paths[0]),
                "--candidate-manifest", str(manifest_paths[1]), "--output", str(self.root / "report.html"),
                "--json-output", str(summary)]
        errors = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            self.assertEqual(main(args), 0)
            self.assertTrue(json.loads(summary.read_text(encoding="utf-8"))["provenance"]["coverage_verified"])
            (self.root / "dataset/labels/val/001.txt").write_text("0 .23 .25 .2 .25\n", encoding="utf-8")
            self.assertEqual(main(args), 2)
        self.assertIn("标注 SHA-256 不匹配", errors.getvalue())

    def test_numeric_stems_that_export_the_same_id_are_rejected(self):
        dataset = self.root / "dataset"
        shutil.copyfile(dataset / "images/val/001.png", dataset / "images/extra/1.png")
        with self.assertRaisesRegex(ValueError, "预测图片 ID 1 冲突"):
            load_annotations(YoloInput(self.config))


@unittest.skipUnless(HAS_YOLO and find_spec("mcp"), "Install the yolo and mcp extras for this test")
class YoloMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_inputs_and_nested_paths_through_stdio(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        with tempfile.TemporaryDirectory(dir=PROJECT) as directory:
            root = Path(directory) / "workspace"
            fixture(root)
            server = StdioServerParameters(command=sys.executable, cwd=PROJECT, args=[
                "-B", "-m", "yolo_regression.mcp_server", "--workspace", str(root),
            ])
            async with stdio_client(server) as (reader, writer), ClientSession(
                reader, writer, read_timeout_seconds=timedelta(seconds=15),
            ) as session:
                await session.initialize()
                args = {"yolo_data": "data.yaml", "baseline": "baseline.json", "candidate": "candidate.json"}
                result = await session.call_tool("compare_yolo_predictions", args)
                self.assertFalse(result.isError, result.content)
                self.assertEqual(result.structuredContent["provenance"]["annotation_format"], "yolo_txt")

                shutil.copyfile(root / "dataset/images/val/001.png", root.parent / "outside.png")
                (root / "dataset/splits/val.txt").write_text("../../../outside.png\n", encoding="utf-8")
                rejected = await session.call_tool("compare_yolo_predictions", args)
                self.assertTrue(rejected.isError, rejected.content)
                self.assertIn("inside the configured workspace", rejected.content[0].text)
