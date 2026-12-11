from base64 import b64encode
from html import escape
from pathlib import Path

from .coco_metrics import AveragePrecisionChange, CocoMetrics
from .diagnostics import Diagnosis
from .evaluation import ClassChange, Comparison, ImageChange, overlap
from .gates import GateResult, ranked_samples
from .inputs import Box, Image
from .manifest import Provenance
from .slices import SliceReport

STYLE = """
:root { color-scheme: light; font: 16px/1.55 system-ui, sans-serif; color: #17242e; background: #f2f5f5; }
* { box-sizing: border-box; }
body { margin: 0; }
main { width: min(1120px, 94%); margin: 2.5rem auto 4rem; }
header, section { padding: clamp(1rem, 3vw, 2rem); background: #fff; border: 1px solid #d6e1e0; border-radius: 12px; margin-bottom: 1rem; }
header { border-top: 5px solid #087e72; }
h1, h2, h3 { line-height: 1.2; overflow-wrap: anywhere; }
h1 { font-size: clamp(1.8rem, 4vw, 2.8rem); margin: 0 0 .5rem; }
h2 { font-size: 1.4rem; margin: 0 0 .85rem; }
h3 { font-size: 1.05rem; margin: .65rem 0; }
p { margin: .5rem 0; }
.muted { color: #51636b; }
.summary { display: flex; flex-wrap: wrap; gap: 1.5rem; margin-top: 1.2rem; }
.summary strong { font-size: 1.7rem; display: block; font-variant-numeric: tabular-nums; }
.table-scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #e1e9e9; text-align: left; padding: .6rem; }
thead { background: #edf4f3; }
td { font-variant-numeric: tabular-nums; }
.bad { color: #a52d42; font-weight: 700; }
.sample { border-top: 1px solid #d6e1e0; padding: 1rem 0; }
.sample:first-of-type { margin-top: 1rem; }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(230px, 100%), 1fr)); gap: .85rem; }
figure { margin: 0; min-width: 0; }
figcaption { font-weight: 600; margin: .25rem 0; }
.plane {
  position: relative; overflow: hidden; border-radius: 6px; background-color: #21333e;
  background-image: var(--sample-image,
    repeating-linear-gradient(0deg, #ffffff15 0 1px, transparent 1px 20%),
    repeating-linear-gradient(90deg, #ffffff15 0 1px, transparent 1px 20%));
  background-size: 100% 100%; background-repeat: no-repeat;
}
.box { position: absolute; border: 2px solid currentColor; }
.label { color: #edf4f3; }
.missed { color: #f6a4da; border-style: dashed; }
.match { color: #5de0c9; }
.fp { color: #c3b9aa; border-style: dashed; }
.new-fp { color: #ff8f7f; border-style: dashed; }
.resolved-fp { color: #a8cfff; border-style: dotted; }
.localization { color: #e2b8ff; border-style: dotted; }
.weak { color: #ffd574; border-style: dotted; }
.legend { display: flex; flex-wrap: wrap; gap: .4rem 1rem; }
.legend span::before { content: ''; display: inline-block; width: .65rem; height: .65rem; margin-right: .3rem; border: 2px solid currentColor; vertical-align: -.08em; border-radius: 2px; background: #21333e; }
.legend .label { color: #3b5765; } .legend .missed { color: #a43080; }
.legend .match { color: #087e72; } .legend .fp { color: #66594c; } .legend .weak { color: #8d5e0d; }
.legend .new-fp { color: #a52d42; } .legend .resolved-fp { color: #285c98; }
.legend .localization { color: #77528c; }
.provenance td { overflow-wrap: anywhere; }
"""

GATE_NAMES = {"recall_drop_pp": "召回降幅（百分点）", "new_misses": "新增漏检", "new_false_positives": "新增误检框"}


def _table(headers, rows):
    head = "".join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _rate(count, total):
    return f"{count / total:.1%}" if total else "—"


def _class_row(change: ClassChange):
    before_recall = _rate(change.baseline_tp, change.total)
    after_recall = _rate(change.candidate_tp, change.total)
    before_precision = _rate(change.baseline_tp, change.baseline_tp + change.baseline_fp)
    after_precision = _rate(change.candidate_tp, change.candidate_tp + change.candidate_fp)
    delta = f"{-change.recall_drop_pp:+.1f}" if change.recall_drop_pp else "0.0"
    return (change.name, change.total, f"{before_recall} → {after_recall}", delta if change.total else "—",
            f"{before_precision} → {after_precision}", f"{change.baseline_fp} → {change.candidate_fp}",
            change.added_fp, change.resolved_fp, change.persistent_fp, change.new_misses, change.recovered,
            change.localization_regressions)


def _image_url(root: Path | None, file_name: str) -> str:
    if root is None:
        return ""
    try:
        relative_path = Path(file_name)
        if relative_path.anchor or ".." in relative_path.parts:
            return ""
        image_path = (root / relative_path).resolve()
        if not image_path.is_relative_to(root) or not image_path.is_file():
            return ""
        with image_path.open("rb") as image_file:
            content = image_file.read(1_000_001)
    except (OSError, RuntimeError, ValueError):
        return ""
    if len(content) > 1_000_000:
        return ""
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        media_type = "png"
    elif content.startswith(b"\xff\xd8\xff"):
        media_type = "jpeg"
    elif content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        media_type = "webp"
    else:
        return ""
    return f"data:image/{media_type};base64,{b64encode(content).decode('ascii')}"


def _box(image: Image, box: Box, style: str, title: str):
    x, y, width, height = box
    left, right = max(x, 0), min(x + width, image.width)
    top, bottom = max(y, 0), min(y + height, image.height)
    if left >= right or top >= bottom:
        return ""
    position = (f"left:{left / image.width:.3%};top:{top / image.height:.3%};"
                f"width:{(right - left) / image.width:.3%};height:{(bottom - top) / image.height:.3%}")
    return f'<span class="box {style}" style="{position}" title="{escape(title)}"></span>'


def _sample(comparison: Comparison, change: ImageChange, images_dir: Path | None, gate_evidence: bool):
    dataset = comparison.dataset
    image = dataset.images[change.image_id]
    labels = comparison.labels_by_image.get(image.id, ())
    missed = {label.index for label in change.new_misses}
    localized = {item.label.index for item in change.localization}
    file_name = escape(image.file_name)
    source = _image_url(images_dir, image.file_name)
    background = f' style="--sample-image:url(\'{source}\')"' if source else ""
    label_boxes = [_box(image, label.box, "missed" if label.index in missed else "label",
                        dataset.categories[label.category_id]) for label in labels]
    panels = [("标注", label_boxes)]
    fp_changes = change.false_positives
    for index, (caption, evaluation, change_style, changed_boxes) in enumerate((
        ("基准预测", comparison.baseline, "resolved-fp", fp_changes.resolved),
        ("候选预测", comparison.candidate, "new-fp", fp_changes.added),
    )):
        matches = [evaluation.matches[label.index] for label in labels
                   if label.index in evaluation.matches and label.index not in localized]
        shifted = [evaluation.matches[item.label.index] for item in change.localization]
        persistent = [pair[index] for pair in fp_changes.persistent]
        boxes = [
            _box(image, prediction.box, style, f"{dataset.categories[prediction.category_id]} {prediction.score:.2f}")
            for style, predictions in (("match", matches), ("localization", shifted), ("fp", persistent),
                                       (change_style, changed_boxes))
            for prediction in predictions
        ]
        if evaluation is comparison.candidate:
            boxes.extend(
                _box(image, prediction.box, "weak", f"{dataset.categories[prediction.category_id]} {prediction.score:.2f}")
                for prediction in comparison.candidate_by_image.get(image.id, ())
                if prediction.score < comparison.confidence and any(
                    prediction.category_id == label.category_id and overlap(prediction.box, label.box) >= comparison.iou
                    for label in change.new_misses
                )
            )
        panels.append((caption, boxes))
    figures = "".join(
        f'<figure><figcaption>{caption}</figcaption><div class="plane" '
        f'style="aspect-ratio:{image.width} / {image.height}">{"".join(boxes)}</div></figure>'
        for caption, boxes in panels
    )
    badge = '<p class="bad">门禁失败证据</p>' if gate_evidence else ""
    localization_rows = ""
    if change.localization:
        localization_rows = _table(("定位退步类别", "基准 IoU", "候选 IoU"), (
            (dataset.categories[item.label.category_id], f"{item.baseline_iou:.3f}", f"{item.candidate_iou:.3f}")
            for item in change.localization
        ))
    return (f'<article class="sample"{background}><h3>{file_name}</h3>{badge}<p class="muted">图片 ID {escape(str(image.id))} · '
            f'新增漏检 {len(change.new_misses)} · 新增误检 {change.added_fp} · 消除误检 {len(fp_changes.resolved)}'
            f' · 持续误检 {len(fp_changes.persistent)} · 定位退步 {len(change.localization)}</p>'
            f'<div class="panels">{figures}</div>{localization_rows}</article>')


def _gate_value(value: int | float) -> str:
    return str(value) if isinstance(value, int) else f"{value:g}"


def _gate_section(gate: GateResult, comparison: Comparison) -> str:
    if gate.status == "not_configured":
        return ""
    sections = ['<p class="bad">发布门禁未通过。</p>' if gate.status == "failed" else "<p>发布门禁通过。</p>"]
    if gate.limits:
        scope = ", ".join(map(str, gate.category_ids)) if gate.category_ids else "全部类别"
        limits = " · ".join(f"{GATE_NAMES[metric]} ≤ {_gate_value(limit)}" for metric, limit in gate.limits.items())
        sections.append(f'<p class="muted">类别门禁 {scope} · {escape(limits)}</p>')
        if gate.failures:
            sections.append(_table(("类别", "指标", "实测", "阈值"), (
                (f"{row.category_name} ({row.category_id})", GATE_NAMES[row.metric],
                 _gate_value(row.actual), _gate_value(row.limit))
                for row in gate.failures
            )))
    if gate.slice_gate is not None:
        images = comparison.dataset.images
        slice_gate = gate.slice_gate
        sections.append(_table(("场景门禁", "阈值"), (
            (name, " · ".join(f"{GATE_NAMES[metric]} ≤ {_gate_value(limit)}" for metric, limit in rules.items()))
            for name, rules in slice_gate.limits.items()
        )))
        if slice_gate.failures:
            sections.append(_table(("未通过场景", "指标", "实测", "阈值", "复查图片"), (
                (row.slice_name, GATE_NAMES[row.metric], _gate_value(row.actual), _gate_value(row.limit),
                 "、".join(images[i].file_name for i in row.evidence_image_ids)) for row in slice_gate.failures
            )))
        sections.append(f'<p class="muted">场景门禁文件 SHA-256 · {slice_gate.policy_sha256}</p>')
    return "".join(sections)


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2%}"


def _ap_delta(change: AveragePrecisionChange) -> str:
    return "—" if change.delta_pp is None else f"{change.delta_pp:+.2f}"


def _coco_section(metrics: CocoMetrics | None) -> str:
    if metrics is None:
        return ""
    aggregate = _table(("指标", "基准", "候选", "变化（百分点）"), (
        (title, _percent(change.baseline), _percent(change.candidate), _ap_delta(change))
        for title, change in (("mAP50–95", metrics.map50_95), ("mAP50", metrics.map50), ("mAP75", metrics.map75),
                              ("小目标 mAP", metrics.map_small), ("中目标 mAP", metrics.map_medium),
                              ("大目标 mAP", metrics.map_large))
    ))
    classes = _table(("类别", "AP50–95", "AP50–95 变化（百分点）", "AP50", "AP75"), (
        (f"{row.name} ({row.category_id})",
         f"{_percent(row.ap50_95.baseline)} → {_percent(row.ap50_95.candidate)}", _ap_delta(row.ap50_95),
         f"{_percent(row.ap50.baseline)} → {_percent(row.ap50.candidate)}",
         f"{_percent(row.ap75.baseline)} → {_percent(row.ap75.candidate)}") for row in metrics.classes
    ))
    backend = escape(f"{metrics.backend} {metrics.backend_version}")
    return (f'<section><h2>COCO 边界框指标</h2><p class="muted">使用两份完整预测导出，按置信度排序，'
            f'采用 COCO 默认 IoU 和 maxDets=100 设置。评估后端 {backend}。</p>{aggregate}'
            f'<h3>逐类别 AP</h3>{classes}</section>')


def _slice_section(metrics: SliceReport | None, comparison: Comparison) -> str:
    if metrics is None:
        return ""
    images = comparison.dataset.images
    table = _table(("分组", "图片数", "标注数", "基准 → 候选召回率", "变化（百分点）", "新增漏检",
                    "恢复检出", "新增误检", "定位退步", "复查图片"), (
        (row.name, row.images, row.ground_truth,
         f"{_rate(row.baseline_tp, row.ground_truth)} → {_rate(row.candidate_tp, row.ground_truth)}",
         f"{row.recall_delta_pp:+.2f}" if row.recall_delta_pp is not None else "—",
         row.new_misses, row.recovered, row.added_false_positives, row.localization_regressions,
         "、".join(images[i].file_name for i in row.evidence_image_ids) or "—") for row in metrics.slices
    ))
    return (f'<section><h2>场景分组</h2><p>共 {metrics.total_slices} 组，覆盖 {metrics.covered_images} / '
            f'{len(images)} 张验证图片。各组可重叠，按相同置信度和 IoU 阈值独立统计。</p>{table}'
            f'<p class="muted">分组文件 SHA-256 · {metrics.definition_sha256}</p></section>')


def _confidence_section(comparison: Comparison) -> str:
    sweep = comparison.confidence_sweep
    if sweep is None:
        return ""
    rows = []
    for point in sweep.points:
        threshold = str(point.confidence)
        if point.confidence == comparison.confidence:
            threshold += "（工作阈值）"
        baseline, candidate = point.baseline, point.candidate
        rows.append((threshold, f"{_percent(baseline.precision)} → {_percent(candidate.precision)}",
                     f"{_percent(baseline.recall)} → {_percent(candidate.recall)}",
                     f"{_percent(baseline.f1)} → {_percent(candidate.f1)}",
                     f"{baseline.fp} → {candidate.fp}", point.restored_new_misses))
    table = _table(("置信度 ≥", "精确率", "召回率", "F1", "误检框数", "补回当前新增漏检"), rows)
    return (f'<section><h2>置信度阈值对照</h2><p>汇总 {sweep.ground_truth} 个可计分标注。'
            f'指标顺序为基准 → 候选。最后一列统计候选模型在该阈值下补回了多少工作阈值处的新增漏检。</p>'
            f'{table}</section>')


def render_report(comparison: Comparison, diagnosis: Diagnosis, images_dir: Path | None, top: int,
                  gate: GateResult, provenance: Provenance, *, coco_metrics: CocoMetrics | None = None,
                  slice_metrics: SliceReport | None = None) -> str:
    classes = _table(("类别", "标注数", "召回率", "召回变化（百分点）", "精确率", "误检数", "新增误检",
                      "消除误检", "持续误检", "新增漏检", "恢复检出", "定位退步"),
                     (_class_row(change) for change in comparison.classes))
    findings = "".join(f"<h3>{escape(item.title)}</h3>{_table(item.columns, item.rows)}<p>{escape(item.next_step)}</p>"
                       for item in diagnosis.findings)
    shown = ranked_samples(comparison, gate)[:top]
    samples = "".join(_sample(comparison, image, images_dir, evidence) for image, evidence in shown)
    sample_summary = f"展示 {len(shown)} / {len(comparison.images)} 张受影响图片。"
    misses = sum(change.new_misses for change in comparison.classes)
    added_fp = sum(change.added_fp for change in comparison.classes)
    resolved_fp = sum(change.resolved_fp for change in comparison.classes)
    localization = sum(change.localization_regressions for change in comparison.classes)
    coverage = "已核对两份运行清单" if provenance.coverage_verified else "未提交运行清单"
    annotation_label = "验证标注（YOLO TXT）" if provenance.annotation_format == "yolo_txt" else "验证标注（COCO JSON）"
    sources = _table(("输入", "来源版本", "SHA-256"), (
        (annotation_label, "—", provenance.annotations_sha256),
        ("基准预测", provenance.baseline.revision or "—", provenance.baseline.predictions_sha256),
        ("候选预测", provenance.candidate.revision or "—", provenance.candidate.predictions_sha256),
    ))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>YOLO 模型回归诊断</title><style>{STYLE}</style></head><body><main>
<header><h1>YOLO 模型回归诊断</h1>
<p class="muted">基准模型与候选模型使用同一份标注 · 置信度 ≥ {comparison.confidence:g} · IoU ≥ {comparison.iou:g}</p>
{_gate_section(gate, comparison)}<div class="summary"><div><strong>{len(comparison.dataset.images)}</strong>验证集图片</div>
<div><strong>{misses}</strong>新增漏检</div><div><strong>{added_fp}</strong>新增误检</div>
<div><strong>{resolved_fp}</strong>消除误检</div><div><strong>{localization}</strong>定位退步</div></div></header>
<section><h2>类别变化</h2>{classes}
<p class="muted">指标顺序为基准 → 候选。两版误检框在同一图片与类别中按 IoU 一对一匹配。
两版都检出时，IoU 降幅达到 {comparison.min_localization_drop:g} 的框计为定位退步。</p></section>
{_coco_section(coco_metrics)}
{_slice_section(slice_metrics, comparison)}
{_confidence_section(comparison)}
<section><h2>漏检诊断</h2><p>{escape(diagnosis.message)}</p>{findings}</section>
<section><h2>样本复查</h2><p>{sample_summary}</p>
<div class="legend"><span class="label">标注</span><span class="missed">新增漏检</span>
<span class="match">正确匹配</span><span class="new-fp">新增误检</span><span class="resolved-fp">消除误检</span>
<span class="fp">持续误检</span><span class="weak">低分同类别预测</span><span class="localization">定位退步</span></div>
{samples}</section><section class="provenance"><h2>比较来源</h2><p>{coverage}</p>{sources}</section></main></body></html>
"""
