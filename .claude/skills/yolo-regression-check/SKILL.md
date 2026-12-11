---
name: yolo-regression-check
description: Compare baseline and candidate YOLO detection predictions on the same labeled validation set, diagnose new misses and false positives, and check release limits by class or scene. Use when reviewing a YOLO version or investigating a detection regression with Ultralytics or COCO annotations.
---

# YOLO Regression Check

- Identify the annotations, baseline prediction JSON, and candidate prediction JSON. Accept COCO annotation JSON or an Ultralytics `data.yaml` with YOLO detection labels. Preserve baseline and candidate order and use the same split, image IDs, and category IDs for both runs. Use the bundled demo when the user asks for it.
- Call `compare_yolo_predictions` when available. Pass `annotations` for COCO or `yolo_data` for Ultralytics, together with `baseline` and `candidate`. Native YOLO uses `val` unless the caller specifies `split`. Paths are relative to the configured workspace or absolute paths inside it. Native YOLO uses its dataset root for previews by default. Use `images_dir` for a separate image directory, and let the tool generate a report path unless the user specifies an unused path.
- Pass both run manifests when available. They must come from evaluator-reported coverage, including images with zero detections. Use `baseline_manifest` and `candidate_manifest` in MCP, or `--baseline-manifest` and `--candidate-manifest` in the CLI. If verification fails, report the input mismatch.
- Use the user's confidence and IoU thresholds when specified. The defaults are 0.3 confidence and 0.5 IoU. Configure only the limits requested. Use percentage points for `max_recall_drop_pp` and counts for `max_new_misses` and `max_new_false_positives`. Pass annotation category IDs in `gate_class_ids` when the checks are scoped to particular classes.
- For COCO AP, use `coco_metrics: true` in MCP or `--coco-metrics` in the CLI. The optional `metrics` extra computes AP from full prediction exports. Report AP changes alongside the fixed-threshold gate result and use `delta_pp` for candidate-minus-baseline changes.
- To check whether lower confidence could recover misses, pass `sweep_confidences` in MCP or repeat `--sweep-confidence` in the CLI. Read `confidence_sweep` for recall and false-positive counts at each cutoff, and `restored_new_misses` for matches restored from the configured cutoff's new misses. Check that the prediction export includes boxes at the lowest cutoff tested.
- For scene comparisons, pass the user’s group JSON as `slices_file` in MCP or `--slices-file` in the CLI. Cite the group’s image and ground-truth counts with its recall change. Use `evidence_image_ids` to locate examples. Groups may overlap.
- For scene release checks, also pass the policy JSON as `slice_gates_file` in MCP or `--slice-gates-file` in the CLI. Read `slice_gate.failures` for the failed scene, observed value, limit, and contributing image IDs. The overall `gate_status` covers both class and scene checks.
- When MCP is unavailable, run the installed CLI or run it from this repository. Use `--yolo-data data.yaml` for native labels or `--annotations annotations.json` for COCO and choose a fresh report path. Use `--max-recall-drop-pp`, `--max-new-misses`, and `--max-new-false-positives` for the corresponding limits. Repeat `--gate-class` for each selected category ID and use `--json-output` when a machine-readable report is requested.

```sh
python -m yolo_regression --annotations annotations.json --baseline baseline.json --candidate candidate.json --output yolo-regression-report.html
```

Report the largest recall drops, new misses or false positives, affected samples, and the HTML report path. Use `gate_failures` to identify which rules failed and cite samples marked `gate_evidence`. For localization regressions, report both IoUs for the same annotation. Treat low-score boxes and overlapping boxes of another class as clues to review. MCP can return `gate_status: failed` after generating the report. CLI exit code `1` also indicates a failed gate with reports available, and code `2` indicates an error.
