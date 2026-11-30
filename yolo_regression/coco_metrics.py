from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.metadata import version

from .inputs import Dataset, Detection, Label, _number


@dataclass(frozen=True)
class AveragePrecisionChange:
    baseline: float | None
    candidate: float | None
    delta_pp: float | None


@dataclass(frozen=True)
class ClassAveragePrecision:
    category_id: int
    name: str
    ap50_95: AveragePrecisionChange
    ap50: AveragePrecisionChange
    ap75: AveragePrecisionChange


@dataclass(frozen=True)
class CocoMetrics:
    backend: str
    backend_version: str
    map50_95: AveragePrecisionChange
    map50: AveragePrecisionChange
    map75: AveragePrecisionChange
    map_small: AveragePrecisionChange
    map_medium: AveragePrecisionChange
    map_large: AveragePrecisionChange
    classes: list[ClassAveragePrecision]


def _annotation_area(label: Label) -> float:
    if label.coco_area is None:
        return label.box[2] * label.box[3]
    area = _number(label.coco_area, f"第 {label.index + 1} 条标注的 area")
    if area < 0:
        raise ValueError(f"第 {label.index + 1} 条标注的 area 应为非负数值")
    return area


def _quiet(*_args, **_kwargs):
    # MCP shares stdout with the transport protocol.
    pass


def _ap_change(baseline, candidate) -> AveragePrecisionChange:
    if baseline is None or candidate is None:
        return AveragePrecisionChange(baseline, candidate, None)
    return AveragePrecisionChange(baseline, candidate, 100 * (candidate - baseline))


def _mean_precision(values) -> float | None:
    available = values[values >= 0]
    return float(available.mean()) if available.size else None


@cache
def load_coco_backend():
    try:
        return import_module("faster_coco_eval"), None
    except ImportError as error:
        return None, error


def evaluate_coco_metrics(dataset: Dataset, baseline: list[Detection], candidate: list[Detection]) -> CocoMetrics:
    backend, error = load_coco_backend()
    if backend is None:
        raise ValueError('COCO AP 需要可选依赖。请运行 python -m pip install -e ".[metrics]"') from error

    # Preserve the reference's image ordering for score ties. Remapping also handles string image IDs.
    ids = sorted(dataset.images, key=lambda item: (isinstance(item, str), item))
    image_ids = {value: index for index, value in enumerate(ids, start=1)}
    category_ids = {value: index for index, value in enumerate(sorted(dataset.categories), start=1)}
    metadata = {
        "images": [{"id": image_ids[image_id], "width": dataset.images[image_id].width,
                    "height": dataset.images[image_id].height} for image_id in ids],
        "categories": [{"id": evaluator_id, "name": dataset.categories[original]}
                       for original, evaluator_id in category_ids.items()],
    }
    ground_truth = backend.COCO({**metadata, "annotations": [
        {"id": index, "image_id": image_ids[label.image_id], "category_id": category_ids[label.category_id],
         "bbox": list(label.box), "area": _annotation_area(label), "iscrowd": int(label.crowd)}
        for index, label in enumerate(dataset.labels, start=1)
    ]}, print_function=_quiet)

    def evaluate(predictions):
        # An explicit detection dataset also supports empty exports, which should score zero for labeled classes.
        detections = backend.COCO({**metadata, "annotations": [
            {"id": index, "image_id": image_ids[box.image_id], "category_id": category_ids[box.category_id],
             "bbox": list(box.box), "area": box.box[2] * box.box[3], "score": box.score, "iscrowd": 0}
            for index, box in enumerate(predictions, start=1)
        ]}, print_function=_quiet)
        evaluator = backend.COCOeval_faster(ground_truth, detections, iouType="bbox", print_function=_quiet)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        aggregate = [float(value) if value >= 0 else None for value in evaluator.stats[:6]]
        params = evaluator.params
        all_areas = params.areaRngLbl.index("all")
        max_detections = list(params.maxDets).index(100)
        iou_thresholds = list(params.iouThrs)
        at_50, at_75 = iou_thresholds.index(0.5), iou_thresholds.index(0.75)
        per_class = {}
        for index, evaluator_id in enumerate(params.catIds):
            precision = evaluator.eval["precision"][:, :, index, all_areas, max_detections]
            per_class[evaluator_id] = tuple(_mean_precision(values)
                                            for values in (precision, precision[at_50], precision[at_75]))
        return aggregate, per_class

    before, before_classes = evaluate(baseline)
    after, after_classes = evaluate(candidate)
    classes = [ClassAveragePrecision(
        category_id, dataset.categories[category_id],
        *(_ap_change(a, b) for a, b in zip(before_classes[evaluator_id], after_classes[evaluator_id])),
    ) for category_id, evaluator_id in category_ids.items()]
    classes.sort(key=lambda row: (row.ap50_95.delta_pp is None, row.ap50_95.delta_pp or 0.0, row.category_id))
    return CocoMetrics("faster-coco-eval", version("faster-coco-eval"),
                       *(_ap_change(a, b) for a, b in zip(before, after)), classes)
