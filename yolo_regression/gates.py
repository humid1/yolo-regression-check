from dataclasses import dataclass, replace
from heapq import nsmallest
from math import isclose
from pathlib import Path
from typing import Literal

from .evaluation import Comparison, ImageChange
from .inputs import Id, _integer, _nonempty_string, _number, _rows, read_json_document
from .slices import SliceReport

Metric = Literal["recall_drop_pp", "new_misses", "new_false_positives"]
GateStatus = Literal["not_configured", "passed", "failed"]


@dataclass(frozen=True)
class GatePolicy:
    max_recall_drop_pp: float | None = None
    max_new_misses: int | None = None
    max_new_false_positives: int | None = None
    category_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.max_recall_drop_pp is not None and not 0 <= self.max_recall_drop_pp <= 100:
            raise ValueError("--max-recall-drop-pp 应在 0 到 100 之间")
        if self.max_new_misses is not None and self.max_new_misses < 0:
            raise ValueError("--max-new-misses 应为非负整数")
        if self.max_new_false_positives is not None and self.max_new_false_positives < 0:
            raise ValueError("--max-new-false-positives 应为非负整数")
        if any(category_id < 0 for category_id in self.category_ids):
            raise ValueError("--gate-class 应为非负类别 ID")
        if self.category_ids and not self.limits:
            raise ValueError("--gate-class 需要至少一个门禁阈值")

    @property
    def limits(self) -> dict[Metric, float | int]:
        configured: dict[Metric, float | int] = {}
        if self.max_recall_drop_pp is not None:
            configured["recall_drop_pp"] = self.max_recall_drop_pp
        if self.max_new_misses is not None:
            configured["new_misses"] = self.max_new_misses
        if self.max_new_false_positives is not None:
            configured["new_false_positives"] = self.max_new_false_positives
        return configured


@dataclass(frozen=True)
class GateFailure:
    category_id: int
    category_name: str
    metric: Metric
    actual: int | float
    limit: int | float


@dataclass(frozen=True)
class SliceGateFailure:
    slice_name: str
    metric: Metric
    actual: int | float
    limit: int | float
    evidence_image_ids: list[Id]


@dataclass(frozen=True)
class SliceGateResult:
    policy_sha256: str
    limits: dict[str, dict[Metric, int | float]]
    failures: list[SliceGateFailure]


@dataclass(frozen=True)
class GateResult:
    status: GateStatus
    limits: dict[Metric, float | int]
    category_ids: tuple[int, ...]
    failures: list[GateFailure]
    slice_gate: SliceGateResult | None = None
    slice_evidence_ids: frozenset[Id] = frozenset()


def _exceeds_limit(metric: Metric, actual: int | float, limit: int | float) -> bool:
    return actual > limit and (metric != "recall_drop_pp" or not isclose(actual, limit, rel_tol=0, abs_tol=1e-10))


def evaluate_gate(comparison: Comparison, policy: GatePolicy) -> GateResult:
    limits = policy.limits
    if not limits:
        return GateResult("not_configured", {}, (), [])

    category_ids = tuple(sorted(set(policy.category_ids)))
    unknown_ids = set(category_ids) - comparison.dataset.categories.keys()
    if unknown_ids:
        raise ValueError(f"门禁引用了未知类别 ID {', '.join(map(str, sorted(unknown_ids)))}")

    failures = []
    for row in comparison.classes:
        if category_ids and row.category_id not in category_ids:
            continue
        values = {"recall_drop_pp": row.recall_drop_pp, "new_misses": row.new_misses,
                  "new_false_positives": row.added_fp}
        for metric, limit in limits.items():
            actual = values[metric]
            if _exceeds_limit(metric, actual, limit):
                failures.append(GateFailure(row.category_id, row.name, metric, actual, limit))
    return GateResult("failed" if failures else "passed", limits, category_ids, failures)


def _load_slice_limits(path: Path) -> tuple[dict[str, dict[Metric, int | float]], str]:
    document = read_json_document(path, unique_keys=True)
    allowed = {"name", "max_recall_drop_pp", "max_new_misses", "max_new_false_positives"}
    limits = {}
    for row, context in _rows(document.value, str(path)):
        name = _nonempty_string(row.get("name"), f"{context} name")
        if name in limits:
            raise ValueError(f"{context} 重复配置分组门禁 {name!r}")
        unknown = row.keys() - allowed
        if unknown:
            raise ValueError(f"{context} 包含未知门禁字段 {', '.join(sorted(unknown))}")
        values = {}
        for field in ("max_recall_drop_pp", "max_new_misses", "max_new_false_positives"):
            if field in row:
                parse = _number if field == "max_recall_drop_pp" else _integer
                values[field] = parse(row[field], f"{context} {field}")
        if not values:
            raise ValueError(f"{context} 需要至少一个门禁阈值")
        try:
            limits[name] = GatePolicy(**values).limits
        except ValueError as error:
            raise ValueError(f"{context} — {error}") from error
    if not limits:
        raise ValueError(f"{path} 需要至少一条分组门禁规则")
    return limits, document.sha256


def evaluate_slice_gate(comparison: Comparison, gate: GateResult, path: Path,
                        groups: dict[str, set[Id]], report: SliceReport) -> GateResult:
    limits, digest = _load_slice_limits(path)
    rows = {row.name: row for row in report.slices}
    affected = {row.image_id: index for index, row in enumerate(comparison.images)}
    failures = []
    evidence_ids = set()
    for name, rules in limits.items():
        if name not in rows:
            raise ValueError(f"场景门禁引用了未知分组 {name!r}")
        row = rows[name]
        values = {"recall_drop_pp": None if row.recall_delta_pp is None else -row.recall_delta_pp,
                  "new_misses": row.new_misses, "new_false_positives": row.added_false_positives}
        for metric, limit in rules.items():
            actual = values[metric]
            if actual is None:
                raise ValueError(f"分组 {name!r} 无可计分标注，无法检查召回降幅")
            if not _exceeds_limit(metric, actual, limit):
                continue
            ranks = []
            for image_id in groups[name]:
                if image_id in affected:
                    rank = affected[image_id]
                    change = comparison.images[rank]
                    contributes = change.added_fp > 0 if metric == "new_false_positives" else bool(change.new_misses)
                    if contributes:
                        evidence_ids.add(image_id)
                        ranks.append(rank)
            examples = [comparison.images[index].image_id for index in nsmallest(3, ranks)]
            failures.append(SliceGateFailure(name, metric, actual, limit, examples))
    return replace(gate, status="failed" if failures or gate.failures else "passed",
                   slice_gate=SliceGateResult(digest, limits, failures), slice_evidence_ids=frozenset(evidence_ids))


def ranked_samples(comparison: Comparison, gate: GateResult) -> list[tuple[ImageChange, bool]]:
    missed_classes = {item.category_id for item in gate.failures if item.metric in ("new_misses", "recall_drop_pp")}
    false_positive_classes = {item.category_id for item in gate.failures if item.metric == "new_false_positives"}
    evidence = []
    remaining = []
    for row in comparison.images:
        contributes = (row.image_id in gate.slice_evidence_ids
                       or any(label.category_id in missed_classes for label in row.new_misses)
                       or any(box.category_id in false_positive_classes for box in row.false_positives.added))
        (evidence if contributes else remaining).append((row, contributes))
    return evidence + remaining
