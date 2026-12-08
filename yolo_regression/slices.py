from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path

from .evaluation import Comparison
from .inputs import Id, _image_id, _nonempty_string, _rows, read_json_document


@dataclass(frozen=True)
class SliceMetrics:
    name: str
    images: int
    ground_truth: int
    baseline_tp: int
    candidate_tp: int
    baseline_recall: float | None
    candidate_recall: float | None
    recall_delta_pp: float | None
    new_misses: int
    recovered: int
    added_false_positives: int
    localization_regressions: int
    evidence_image_ids: list[Id]


@dataclass(frozen=True)
class SliceReport:
    definition_sha256: str
    covered_images: int
    total_slices: int
    slices: list[SliceMetrics]


def _load_groups(path: Path, comparison: Comparison) -> tuple[dict[str, set[Id]], str]:
    document = read_json_document(path)
    groups = {}
    for row, context in _rows(document.value, str(path)):
        name = _nonempty_string(row.get("name"), f"{context} name")
        if name in groups:
            raise ValueError(f"{context} 分组名称重复 {name!r}")
        members = row.get("image_ids")
        if not isinstance(members, list) or not members:
            raise ValueError(f"{context} image_ids 需要非空数组")
        ids = set()
        for value in members:
            image_id = _image_id(value, f"{context} image_ids")
            if image_id not in comparison.dataset.images:
                raise ValueError(f"{context} 引用了未知图片 ID {image_id!r}")
            if image_id in ids:
                raise ValueError(f"{context} 组内图片 ID 重复 {image_id!r}")
            ids.add(image_id)
        groups[name] = ids
    if not groups:
        raise ValueError(f"{path} 需要至少一个分组")
    return groups, document.sha256


def evaluate_slices(path: Path, comparison: Comparison) -> SliceReport:
    groups, digest = _load_groups(path, comparison)
    before = comparison.baseline.matches
    after = comparison.candidate.matches
    baseline_tp = Counter(box.image_id for box in before.values())
    candidate_tp = Counter(box.image_id for box in after.values())
    recovered = Counter(box.image_id for index, box in after.items() if index not in before)
    # comparison.images is already ranked for review and may also contain resolved-only changes.
    changes = {row.image_id: row for row in comparison.images if row.new_misses or row.added_fp or row.localization}
    rank = {image_id: index for index, image_id in enumerate(changes)}

    slices = []
    covered = set()
    for name, ids in groups.items():
        covered.update(ids)
        total = sum(len(comparison.labels_by_image.get(image_id, ())) for image_id in ids)
        old = sum(baseline_tp[i] for i in ids)
        new = sum(candidate_tp[i] for i in ids)
        affected = [changes[i] for i in ids if i in changes]
        evidence_ids = nsmallest(3, (row.image_id for row in affected), key=rank.__getitem__)
        slices.append(SliceMetrics(
            name=name, images=len(ids), ground_truth=total, baseline_tp=old, candidate_tp=new,
            baseline_recall=old / total if total else None, candidate_recall=new / total if total else None,
            recall_delta_pp=100 * (new - old) / total if total else None,
            new_misses=sum(len(row.new_misses) for row in affected), recovered=sum(recovered[i] for i in ids),
            added_false_positives=sum(row.added_fp for row in affected),
            localization_regressions=sum(len(row.localization) for row in affected), evidence_image_ids=evidence_ids,
        ))
    slices.sort(key=lambda row: (row.recall_delta_pp or 0.0, -row.new_misses, -row.added_false_positives,
                                 -row.localization_regressions, row.name))
    return SliceReport(digest, len(covered), len(slices), slices)
