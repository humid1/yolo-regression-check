import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .coco_metrics import CocoMetrics, evaluate_coco_metrics
from .diagnostics import Diagnosis, diagnose
from .evaluation import DEFAULT_LOCALIZATION_DROP, Comparison, compare
from .gates import GatePolicy, GateResult, evaluate_gate, evaluate_slice_gate
from .inputs import YoloInput, load_annotations, load_predictions, read_json_document
from .manifest import Provenance, Sources, verify_sources
from .report import render_report
from .slices import SliceReport, evaluate_slices, load_groups
from .summary import build_summary


@dataclass(frozen=True)
class ComparisonOptions:
    confidence: float = 0.3
    iou: float = 0.5
    top: int = 20
    gate: GatePolicy = GatePolicy()
    ollama_model: str | None = None
    min_localization_drop: float = DEFAULT_LOCALIZATION_DROP
    coco_metrics: bool = False
    sweep_confidences: tuple[float, ...] = ()

    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("--confidence 应在 0 到 1 之间")
        if any(not 0 <= value <= 1 for value in self.sweep_confidences):
            raise ValueError("--sweep-confidence 应在 0 到 1 之间")
        if not 0 < self.iou <= 1:
            raise ValueError("--iou 应大于 0 且小于或等于 1")
        if self.top < 0:
            raise ValueError("--top 应为非负整数")
        if not 0 < self.min_localization_drop <= 1:
            raise ValueError("--min-localization-drop 应大于 0 且小于或等于 1")
        if self.ollama_model is not None and not self.ollama_model.strip():
            raise ValueError("--ollama-model 需要非空模型名")


@dataclass(frozen=True)
class ComparisonRun:
    comparison: Comparison
    diagnosis: Diagnosis
    gate: GateResult
    report_path: Path
    provenance: Provenance
    coco_metrics: CocoMetrics | None = None
    slice_metrics: SliceReport | None = None


def _write_text(path: Path, content: str, overwrite: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        if overwrite:
            temporary.replace(path)
        else:
            # Linking publishes the completed file and fails atomically if the destination exists.
            path.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_comparison(annotations: Path | YoloInput, baseline: Path, candidate: Path, output: Path, *,
                   options: ComparisonOptions, images_dir: Path | None = None,
                   json_output: Path | None = None, overwrite: bool = True,
                   sources: Sources = Sources(), slices_file: Path | None = None,
                   slice_gates_file: Path | None = None) -> ComparisonRun:
    if slice_gates_file is not None and slices_file is None:
        raise ValueError("--slice-gates-file 需要同时指定 --slices-file")
    output = output.resolve()
    annotation = load_annotations(annotations)
    input_paths = annotation.paths | {baseline.resolve(), candidate.resolve()}
    input_paths.update(path.resolve() for path in
                       (sources.baseline_manifest, sources.candidate_manifest, slices_file, slice_gates_file)
                       if path is not None)
    if output in input_paths:
        raise ValueError("报告输出路径与输入文件相同")
    if json_output is not None:
        json_output = json_output.resolve()
        if json_output in input_paths or json_output == output:
            raise ValueError("JSON 输出路径与输入文件或 HTML 报告相同")
    if images_dir is None:
        images_dir = annotation.images_dir
    if images_dir is not None:
        images_dir = images_dir.resolve()
        if not images_dir.is_dir():
            raise ValueError(f"{images_dir} 应为样本图片目录")

    dataset = annotation.dataset
    document = read_json_document(baseline)
    baseline_predictions, baseline_sha256 = load_predictions(document, dataset), document.sha256
    document = read_json_document(candidate)
    candidate_predictions, candidate_sha256 = load_predictions(document, dataset), document.sha256
    del document
    provenance = verify_sources(dataset, annotation.sha256, baseline_sha256, candidate_sha256, sources,
                                annotation_format=annotation.format)
    comparison = compare(dataset, baseline_predictions, candidate_predictions, options.confidence, options.iou,
                         options.min_localization_drop, sweep_confidences=options.sweep_confidences)
    gate = evaluate_gate(comparison, options.gate)
    slices = None
    if slices_file is not None:
        groups, digest = load_groups(slices_file, dataset)
        slices = evaluate_slices(groups, digest, comparison)
        if slice_gates_file is not None:
            gate = evaluate_slice_gate(comparison, gate, slice_gates_file, groups, slices)
    metrics = evaluate_coco_metrics(dataset, baseline_predictions, candidate_predictions) if options.coco_metrics else None
    diagnosis = diagnose(comparison, options.ollama_model)
    html = render_report(comparison, diagnosis, images_dir, options.top, gate, provenance,
                         coco_metrics=metrics, slice_metrics=slices)
    _write_text(output, html, overwrite)
    if json_output is not None:
        summary = build_summary(comparison, diagnosis, gate, output, provenance, coco_metrics=metrics, slice_metrics=slices)
        _write_text(json_output, json.dumps(asdict(summary), ensure_ascii=False, indent=2) + "\n", overwrite)
    return ComparisonRun(comparison, diagnosis, gate, output, provenance, metrics, slices)
