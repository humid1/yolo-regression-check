import argparse
import sys
from pathlib import Path

from .gates import GatePolicy
from .inputs import add_annotation_args, annotation_arg
from .manifest import Sources
from .workflow import ComparisonOptions, run_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="比较同一验证集上的两份目标检测预测并生成 HTML 报告")
    add_annotation_args(parser)
    parser.add_argument("--baseline", required=True, type=Path, help="基准模型预测 JSON")
    parser.add_argument("--candidate", required=True, type=Path, help="候选模型预测 JSON")
    parser.add_argument("--output", type=Path, default=Path("report.html"), help="报告输出路径（默认 report.html）")
    parser.add_argument("--json-output", type=Path, help="可选的结构化 JSON 报告输出路径")
    parser.add_argument("--images-dir", type=Path, help="可选样本图目录，按标注 file_name 查找")
    parser.add_argument("--confidence", type=float, default=ComparisonOptions.confidence, help="最低预测置信度（默认 0.3）")
    parser.add_argument("--sweep-confidence", type=float, action="append", default=[],
                        help="额外比较一个置信度阈值，可重复指定")
    parser.add_argument("--iou", type=float, default=ComparisonOptions.iou, help="匹配所需的最小 IoU（默认 0.5）")
    parser.add_argument("--top", type=int, default=ComparisonOptions.top, help="报告中的最多样本数（默认 20）")
    parser.add_argument("--max-recall-drop-pp", type=float, help="类别召回率允许下降的百分点数，用于 CI")
    parser.add_argument("--max-new-misses", type=int, help="每类允许的新增漏检数，用于 CI")
    parser.add_argument("--max-new-false-positives", type=int, help="每类允许的新增误检框数，用于 CI")
    parser.add_argument("--gate-class", type=int, action="append", default=[], help="仅检查指定类别 ID，可重复")
    parser.add_argument("--min-localization-drop", type=float, default=ComparisonOptions.min_localization_drop,
                        help="报告定位退步的最小 IoU 降幅（默认 0.1）")
    parser.add_argument("--coco-metrics", action="store_true", help="额外计算 COCO mAP 和逐类别 AP")
    parser.add_argument("--slices-file", type=Path, help="按场景比较固定阈值指标的图片分组 JSON")
    parser.add_argument("--slice-gates-file", type=Path, help="各场景的发布门禁阈值 JSON，需同时指定 --slices-file")
    parser.add_argument("--baseline-manifest", type=Path, help="基准运行清单 JSON")
    parser.add_argument("--candidate-manifest", type=Path, help="候选运行清单 JSON")
    parser.add_argument("--baseline-revision", help="记录到报告的基准版本")
    parser.add_argument("--candidate-revision", help="记录到报告的候选版本")
    parser.add_argument("--ollama-model", help="可选的本地 Ollama 模型名，用于选择诊断检查")
    args = parser.parse_args(argv)

    try:
        annotations = annotation_arg(args)
        gate = GatePolicy(args.max_recall_drop_pp, args.max_new_misses,
                          args.max_new_false_positives, tuple(args.gate_class))
        options = ComparisonOptions(confidence=args.confidence, iou=args.iou, top=args.top,
                                    gate=gate, ollama_model=args.ollama_model,
                                    min_localization_drop=args.min_localization_drop, coco_metrics=args.coco_metrics,
                                    sweep_confidences=tuple(args.sweep_confidence))
        sources = Sources(args.baseline_manifest, args.candidate_manifest,
                          args.baseline_revision, args.candidate_revision)
    except ValueError as error:
        parser.error(str(error))

    try:
        result = run_comparison(annotations, args.baseline, args.candidate, args.output,
                                options=options, images_dir=args.images_dir, json_output=args.json_output,
                                sources=sources, slices_file=args.slices_file, slice_gates_file=args.slice_gates_file)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"诊断失败 — {error}", file=sys.stderr)
        return 2

    print(f"报告已写入 {result.report_path}")
    if args.json_output is not None:
        print(f"JSON 报告已写入 {args.json_output}")
    if result.gate.status == "failed":
        for failure in result.gate.failures:
            print(f"{failure.category_name}（ID {failure.category_id}） {failure.metric} "
                  f"{failure.actual:g} 超过阈值 {failure.limit:g}", file=sys.stderr)
        if result.gate.slice_gate is not None:
            for failure in result.gate.slice_gate.failures:
                print(f"场景 {failure.slice_name!r} {failure.metric} "
                      f"{failure.actual:g} 超过阈值 {failure.limit:g}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
