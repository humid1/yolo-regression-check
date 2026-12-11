# YOLO Regression Check

**English** · [简体中文](README.zh-CN.md)

Compare a baseline and a candidate YOLO model on the same labeled validation set. The HTML report shows changes in recall, precision, and false positives for each class and puts ground truth, baseline predictions, and candidate predictions side by side for affected images.

Use the report to review newly missed objects, investigate low-confidence predictions or possible class mix-ups, and gate model updates in CI. The CLI uses Python's standard library and runs offline by default.

## Quick start

Clone the repository and run the demo with Python 3.10 or later. The demo includes synthetic annotations and predictions, so you can run it without a GPU, model weights, or an API key.

```sh
git clone https://github.com/humid1/yolo-regression-check.git
cd yolo-regression-check
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --output demo-report.html
```

Open `demo-report.html` in your browser. In the demo, recall for the washer class (`垫片`) drops from 75% to 50%. The candidate misses two previously detected objects and recovers one previous miss. One of the new misses has a low-confidence prediction of the right class. The other has an overlapping prediction of a different class.

The demo shows bounding boxes on a grid. With your own validation set, add `--images-dir` to embed JPEG, PNG, or WebP images of up to 1 MB each. The CLI and generated report currently display their labels and messages in Chinese.

## Compare directly from YOLO labels

Install the optional YOLO input extra, then pass your Ultralytics `data.yaml` and the two `predictions.json` files generated with `save_json=True`.

```sh
python -m pip install -e ".[yolo]"
python -m yolo_regression --yolo-data data.yaml --baseline baseline/predictions.json --candidate candidate/predictions.json --max-new-misses 0 --output reports/yolo.html --json-output reports/yolo.json
```

The reader accepts local detection datasets with normalized YOLO TXT boxes. It uses `val` by default and accepts `--split train` or `--split test`. A split can point to image directories, individual images, or `.txt` lists. The dataset root defaults to the YAML directory. A relative `path` resolves from the YAML directory, and `--dataset-root` overrides it. Split paths resolve from the dataset root, and relative image-list entries resolve from the list file. The split must contain images under that root and at least one detection box. Images without a label file count as background images. [Ultralytics detection dataset format](https://docs.ultralytics.com/datasets/detect)

The importer uses Ultralytics-style image IDs. A numeric filename stem such as `001` becomes `1`, and a name such as `part_A` stays a string. Duplicate IDs are rejected. For ordinary custom datasets, the prediction category IDs must match the dataset's zero-based classes. For evaluation exports that use sparse official COCO category IDs, use `--annotations` with the matching COCO JSON. [Ultralytics prediction export](https://docs.ultralytics.com/reference/models/yolo/detect/val/)

Native input automatically locates preview images under the dataset root. Each embedded image is stored once and shared across the three panels. Run manifests also accept `--yolo-data`, `--split`, and `--dataset-root`. The YOLO annotation fingerprint covers relative filenames, image dimensions, class mappings, and converted annotation boxes. In JSON, `provenance.annotation_format` is `yolo_txt` for native inputs and `coco_json` for COCO input.

## Compare your own models

Generate predictions for both models on the same labeled validation set. The CLI accepts three COCO-style JSON files.

| Input | Required fields |
| --- | --- |
| Annotations | An object containing `images`, `categories`, and `annotations`. Each image needs `id`, `file_name`, `width`, and `height`. Each category needs `id` and `name`. Each annotation needs `image_id`, `category_id`, and `bbox`. |
| Baseline and candidate predictions | One array per model. Each prediction needs `image_id`, `category_id`, `bbox`, and a `score` between 0 and 1. |

Use original-image pixel coordinates in `[x, y, width, height]` format, with `x` and `y` at the top-left of the box. Image and category IDs must match across the files, including the JSON type of each ID. If you export predictions with Ultralytics `save_json=True`, check the ID mappings and export at a confidence threshold below the one you use for comparison if you want to inspect low-scoring boxes. [Ultralytics prediction export documentation](https://docs.ultralytics.com/reference/models/yolo/detect/val/#ultralytics.models.yolo.detect.val.DetectionValidator.pred_to_json)

```sh
python -m yolo_regression --annotations instances_val.json --baseline baseline/predictions.json --candidate candidate/predictions.json --images-dir images/val --confidence 0.3 --iou 0.5 --max-recall-drop-pp 5 --output report.html
```

For each image and class, the CLI processes predictions in descending confidence order. Each prediction is matched to the unmatched annotation with the highest IoU, provided both thresholds are met. Crowd annotations are excluded from the recall denominator. An unmatched prediction is excluded from the false-positive count when enough of its area overlaps a crowd annotation of the same class.

The tool then pairs false positives across runs one to one by image, class, and the selected IoU threshold. Paired boxes are persistent false positives. Unpaired candidate boxes are new, while unpaired baseline boxes are resolved. A false positive that moves to a different part of an image can therefore appear as one new and one resolved box even when the total count stays the same.

When both models match the same annotation, the report highlights localization regressions and shows each model's IoU. Use `--min-localization-drop` to change the minimum absolute IoU drop reported. The default is `0.1` on the 0-to-1 IoU scale. Use `--top` to limit HTML previews. Samples that contribute to a failed gate appear first, followed by other changes.

## Verify validation coverage

Have your evaluator save the IDs of every image it finished processing, including images with zero predictions, and its class mapping. The coverage JSON contains an `image_ids` array and a `categories` array of `{id, name}` objects. The [demo coverage file](demo/coverage.json) describes the synthetic runs in this repo. For your own models, use the coverage produced by each run.

```sh
python -m yolo_regression.manifest --annotations demo/annotations.json --predictions demo/baseline.json --coverage demo/coverage.json --revision baseline-v1 > baseline-manifest.json
python -m yolo_regression.manifest --annotations demo/annotations.json --predictions demo/candidate-equal-recall.json --coverage demo/coverage.json --revision candidate-v2 > candidate-manifest.json
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --baseline-manifest baseline-manifest.json --candidate-manifest candidate-manifest.json --output reports/verified.html --json-output reports/verified.json
```

When both manifests are supplied, mismatched coverage, category mappings, or input fingerprints cause exit code `2` before evaluation. For COCO, both annotation digests must match the exact annotation file. For YOLO, both manifests must match the dataset and split used for comparison. Reports include annotation and prediction SHA-256 fingerprints. Use `--baseline-revision` and `--candidate-revision` to include source revisions directly, or set them when generating the manifests.

## CI checks

Use one or more limits per class. A metric must exceed its limit to fail the check. The report is written even when the check fails.

| Option | What it checks |
| --- | --- |
| `--max-recall-drop-pp` | Maximum net recall drop in **percentage points**. A drop from 75% to 50% is 25 percentage points. |
| `--max-new-misses` | Maximum number of annotations matched by the baseline and missed by the candidate. |
| `--max-new-false-positives` | Maximum number of new, unpaired false-positive boxes. |
| `--gate-class ID` | Check only the given annotation category IDs. Repeat the option to select multiple categories. Every class is checked by default. |

Add `--json-output` to save a machine-readable report alongside the HTML. Schema version `1` includes gate failures with the class ID, metric, observed value, and limit. The JSON includes all affected samples regardless of the HTML preview limit.

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --gate-class 0 --max-new-misses 0 --output reports/yolo-regression.html --json-output reports/yolo-regression.json
```

The washer class stays at 75% recall and one newly missed object causes this command to fail. To try class and scene checks in CI, copy the [GitHub Actions example](examples/github-actions/yolo-regression.yml) to `.github/workflows/yolo-regression.yml`. On pull requests, it reads baseline predictions, annotations, and both scene JSON files from the PR base commit. It reads candidate predictions from the checked-out merge commit. On manual runs it uses the selected revision for both checkouts. It records both revisions, lists the rules that failed and affected images, and keeps both reports as artifacts. Replace the demo inputs and limits with your own for production use. [GitHub job summaries](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#adding-a-job-summary) · [Workflow artifacts](https://docs.github.com/en/actions/tutorials/store-and-share-data)

| Exit code | Meaning |
| --- | --- |
| `0` | The report was generated and any configured check passed. |
| `1` | At least one class or scene check exceeded a configured limit. |
| `2` | An argument, input, or output error occurred. |

## Optional local Ollama diagnostics

By default, the CLI investigates the class with the most newly missed objects. It groups annotations by bounding-box area, then checks whether new misses overlap a same-class prediction below the confidence threshold or a prediction of a different class at or above it.

Add `--ollama-model YOUR_LOCAL_MODEL` to let a model running in Ollama choose the next check based on the aggregate results. Requests go to `127.0.0.1:11434` and include only aggregate findings and predefined check names. If Ollama is unavailable or returns an invalid response, the CLI completes the remaining checks using its built-in rules. The configured CI limits determine the gate outcome. [Ollama structured outputs documentation](https://docs.ollama.com/capabilities/structured-outputs)

## Optional COCO AP metrics

Install the metrics extra to compare bounding-box mAP50–95, mAP50, mAP75, small/medium/large object AP, and per-class AP. This works with COCO and native YOLO annotations. Include `yolo` alongside `metrics` when installing both extras.

```sh
python -m pip install -e ".[metrics]"
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --coco-metrics --output reports/coco-ap.html --json-output reports/coco-ap.json
```

The evaluator uses all boxes in each prediction export, ranks them by confidence, and applies the COCO defaults for IoU thresholds and `maxDets=100`. Export both runs with the same inference settings and a suitably low export confidence. `--confidence` and `--iou` control the fixed-threshold comparison and release gates. For object-size metrics, the evaluator uses COCO annotation `area` when present and bounding-box area otherwise. Classes and size ranges with no scorable ground truth display `—` in HTML and `null` in JSON. [COCO reference evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [Faster COCO Eval](https://github.com/MiXaiLL76/faster_coco_eval)

The JSON `coco_metrics` section records the backend version and baseline and candidate AP on a 0–1 scale. `delta_pp` is candidate minus baseline in percentage points.

## Compare confidence thresholds

Repeat `--sweep-confidence` to compare the same two prediction exports at several score cutoffs, holding IoU fixed. The report includes the operating cutoff from `--confidence` and combines counts across classes. Use exports with confidence cutoffs at or below the lowest threshold you want to test.

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --confidence 0.3 --sweep-confidence 0.2 --sweep-confidence 0.9 --output reports/confidence-sweep.html --json-output reports/confidence-sweep.json
```

At 0.30, the candidate detects 4 of 6 objects with one false positive. At 0.20, it detects 5 of 6 with one false positive, recovering one of the two objects newly missed at 0.30. At 0.90, it detects 2 of 6 with zero false positives.

The JSON `confidence_sweep` lists TP, FP, FN, precision, recall, and F1 for both models at each threshold. Precision is `null` if there are no scored predictions. `restored_new_misses` counts objects matched by the baseline and newly missed by the candidate at the operating cutoff that the candidate matches at the listed threshold. For MCP, pass `sweep_confidences` as a list of numbers between 0 and 1. Release checks use the operating cutoff.

## Compare cameras, lighting, or other image groups

Pass a JSON array of named groups with `--slices-file`. Each entry contains a unique `name` and an `image_ids` array, for example `{"name": "lighting/night", "image_ids": [1, 3]}`. Use the exact image IDs and types from the validation set. An image may belong to multiple groups or to none. [Example group file](demo/slices.json)

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --slices-file demo/slices.json --output reports/slices.html --json-output reports/slices.json
```

In this synthetic example, both models detect 5 of 6 objects overall. In the night group, recall falls from 2/2 to 1/2, and image 1 contains the new miss. In daylight, recall rises from 3/4 to 4/4. The report pools non-crowd objects across classes in each group at the selected confidence and IoU. A group with no scorable objects has `null` recall and can still have new false positives.

HTML and JSON include all groups. In MCP, pass `slices_file` to receive up to ten groups with the largest recall drops first. Each row includes up to three example image IDs in JSON or filenames in HTML. `slice_metrics.covered_images` counts distinct images across groups. COCO AP is computed over the full validation set.

### Set release limits for critical scenes

Pass `--slice-gates-file` alongside `--slices-file`. Each policy entry matches a group by `name` and sets one or more of `max_recall_drop_pp`, `max_new_misses`, and `max_new_false_positives`. The recall limit uses percentage points and requires scorable ground truth in the group. Count limits are nonnegative integers. A metric equal to its limit passes. Each scene check pools all categories in that group. [Example policy](demo/slice-gates.json)

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --gate-class 0 --max-recall-drop-pp 0 --max-new-false-positives 0 --slices-file demo/slices.json --slice-gates-file demo/slice-gates.json --output reports/slice-gate.html --json-output reports/slice-gate.json
```

Both class checks in this example pass. The night group loses 50 percentage points of recall and has one new miss, so the command exits with code `1` and writes both reports. An unknown group, invalid policy, or recall rule for a group with no scorable annotations is an input error and returns code `2`.

In MCP, pass `slices_file` and `slice_gates_file`. JSON and MCP include the applied limits, policy digest, and failing metrics with up to three contributing image IDs in `slice_gate`. `gate_failures` lists class failures, and `gate_status` reflects all configured checks.

## Use with Claude Code, Codex, or another MCP client

Install the optional MCP extra from this repository. Use a virtual environment if you want to keep the dependencies isolated.

```sh
python -m pip install -e ".[mcp]"
```

In the commands below, replace `/absolute/path/to/python` with the interpreter you used to install the extra, and replace `/absolute/path/to/workspace` with the directory that contains your validation data. To try the demo, use the root of this repository as the workspace.

```sh
claude mcp add --transport stdio yolo-regression -- "/absolute/path/to/python" -m yolo_regression.mcp_server --workspace "/absolute/path/to/workspace"
codex mcp add yolo-regression -- "/absolute/path/to/python" -m yolo_regression.mcp_server --workspace "/absolute/path/to/workspace"
```

Run the line for your client. Use `claude mcp list` or `codex mcp list` to verify registration, then start a new session. Other local MCP clients can use the same Python interpreter and arguments with the `stdio` transport. [Claude Code MCP setup](https://code.claude.com/docs/en/mcp) · [Codex MCP setup](https://developers.openai.com/codex/mcp)

Ask the client to compare `demo/baseline.json` and `demo/candidate.json` using `demo/annotations.json` and a 5-percentage-point recall gate. The `compare_yolo_predictions` tool returns a structured summary, the gate status, and a path to the full HTML report. A failed gate still returns a report. Paths must resolve inside `--workspace`. By default, each call creates a new file under `reports/` and leaves existing reports intact.

The MCP tool also accepts `max_new_misses`, `max_new_false_positives`, and `gate_class_ids`. The result includes the failing rule and actual value in `gate_failures` for each threshold exceeded. Pass both `baseline_manifest` and `candidate_manifest` to verify coverage. Use `min_localization_drop` to set the localization reporting threshold.

To use native YOLO input through MCP, install both extras with `python -m pip install -e ".[mcp,yolo]"`. Pass `yolo_data` in place of `annotations` and optionally set `split` or `dataset_root`. Keep the YAML, image lists, images, and labels within the configured MCP workspace.

For COCO AP through MCP, install `.[mcp,metrics]` and pass `coco_metrics: true`. The summary includes up to ten classes, ordered by AP50–95 drop. The complete class table is in the HTML and CLI JSON reports.

### Use the Skill

The repository includes a [Claude Code Skill](.claude/skills/yolo-regression-check/SKILL.md) and a [Codex Skill](.agents/skills/yolo-regression-check/SKILL.md). Start the client in this checkout or copy the corresponding `yolo-regression-check` skill folder into the same skill location in your own project. Invoke `/yolo-regression-check` in Claude Code or `$yolo-regression-check` in Codex. The Skill uses the MCP tool when available and can run the CLI directly otherwise. [Claude Code Skills](https://code.claude.com/docs/en/skills) · [Codex Skills](https://developers.openai.com/codex/skills)

## Run the tests

```sh
python -m unittest discover -s tests -v
```

Install the optional `mcp`, `yolo`, and `metrics` extras to include the stdio, native-input, and COCO AP integration tests.

## License

[MIT](LICENSE)
