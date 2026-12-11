# YOLO 模型回归诊断

[English](README.md) · **简体中文**

在同一份带标注的验证集上对比基准 YOLO 模型与候选模型。HTML 报告展示各类别召回率、精确率和误检数的变化，并把受影响图片的标注框、基准预测框和候选预测框并排展示。

你可以用报告复查新出现的漏检，找出低置信度预测或可能的类别混淆，也可以在 CI 中拦截超出阈值的模型版本。命令行工具只使用 Python 标准库，默认离线运行。

## 快速开始

克隆仓库并使用 Python 3.10 或更新版本运行示例。示例自带合成标注和预测数据，无需 GPU、模型权重或 API Key。

```sh
git clone https://github.com/humid1/yolo-regression-check.git
cd yolo-regression-check
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --output demo-report.html
```

在浏览器中打开 `demo-report.html`。示例里，垫片类别的召回率从 75% 降到 50%。候选模型漏掉了两个原来能检出的目标，同时恢复检出一个原来漏掉的目标。两处新增漏检各有一条线索，一处有置信度偏低的同类预测框，另一处有位置重叠但类别不同的预测框。

示例用网格显示框的位置。使用自己的验证集时，可以加上 `--images-dir` 将 JPEG、PNG 或 WebP 图片嵌入报告，每张图最多 1 MB。命令行提示和报告界面目前使用简体中文。

## 直接使用 YOLO 标注对比

安装可选的 YOLO 输入依赖，然后传入 Ultralytics 的 `data.yaml` 和用 `save_json=True` 导出的两份 `predictions.json`。

```sh
python -m pip install -e ".[yolo]"
python -m yolo_regression --yolo-data data.yaml --baseline baseline/predictions.json --candidate candidate/predictions.json --max-new-misses 0 --output reports/yolo.html --json-output reports/yolo.json
```

支持本地目标检测数据集中的归一化 YOLO TXT 框。默认读取 `val`，也可以指定 `--split train` 或 `--split test`。划分可以指向图片目录、单张图片或 `.txt` 图片清单。数据集根目录默认是 YAML 所在目录，相对 `path` 以 YAML 所在目录为准，也可用 `--dataset-root` 覆盖。划分路径以数据集根目录为准，清单里的相对路径以清单所在目录为准。划分中的图片须位于数据集根目录下，且整个划分至少包含一个检测框。缺少标签文件的图片按背景图处理。 [Ultralytics 检测数据集格式](https://docs.ultralytics.com/datasets/detect)

图片 ID 遵循 Ultralytics 的导出规则。纯数字文件名如 `001` 转为整数 `1`，`part_A` 仍是字符串。重复 ID 会报错。普通自定义数据集的预测类别 ID 需要与数据集的零基类别一致。使用官方稀疏 COCO 类别 ID 的导出时，可搭配对应的 COCO JSON 走 `--annotations`。 [Ultralytics 预测导出](https://docs.ultralytics.com/reference/models/yolo/detect/val/)

原生输入会从数据集根目录自动查找报告用图。每张嵌入图片只保存一份，由三个面板共享。运行清单也支持 `--yolo-data`、`--split` 和 `--dataset-root`。YOLO 标注指纹涵盖相对文件名、图片尺寸、类别映射和转换后的标注框。JSON 中的 `provenance.annotation_format` 用 `yolo_txt` 和 `coco_json` 分别标识两种来源。

## 对比自己的模型

先在同一份带标注的验证集上导出两个模型的预测。工具接收三份 COCO 风格的 JSON 文件。

| 输入 | 必填字段 |
| --- | --- |
| 标注 | 一个包含 `images`、`categories` 和 `annotations` 的对象。每张图片包含 `id`、`file_name`、`width`、`height`，每个类别包含 `id` 和 `name`，每条标注包含 `image_id`、`category_id` 和 `bbox`。 |
| 基准预测和候选预测 | 每个模型对应一个数组。每条预测包含 `image_id`、`category_id`、`bbox` 和取值范围为 0 到 1 的 `score`。 |

`bbox` 使用原图的像素坐标 `[x, y, width, height]`，其中 `x` 和 `y` 是框左上角的坐标。三份文件的图片 ID 和类别 ID（包括 JSON 类型）必须一致。如果用 Ultralytics 的 `save_json=True` 导出预测，请核对 ID 映射。需要复查低置信度预测时，导出阈值应低于诊断所用阈值。 [Ultralytics 预测导出文档](https://docs.ultralytics.com/reference/models/yolo/detect/val/#ultralytics.models.yolo.detect.val.DetectionValidator.pred_to_json)

```sh
python -m yolo_regression --annotations instances_val.json --baseline baseline/predictions.json --candidate candidate/predictions.json --images-dir images/val --confidence 0.3 --iou 0.5 --max-recall-drop-pp 5 --output report.html
```

在同一张图的同一类别内，工具按置信度从高到低处理预测，同时满足置信度和 IoU 阈值时，会匹配 IoU 最大且尚未匹配的标注。`iscrowd` 标注不计入召回率的分母。未匹配的同类预测有足够面积与 `iscrowd` 标注重叠时，不计为误检。

工具再按图片、类别和所选的 IoU 阈值，对两版误检框做一对一匹配。配对的是持续误检，未配对的候选框是新增误检，未配对的基准框是消除的误检。因此，误检框换到图片的另一处时，即使总数相同，也可能同时记录一个新增和一个消除的误检。

两版都检出同一标注时，报告会突出定位退步并显示各自的 IoU。`--min-localization-drop` 控制纳入报告的最小绝对降幅，默认是在 0 到 1 的 IoU 刻度上下降 `0.1`。可用 `--top` 限制 HTML 预览数，触发门禁规则的样本优先展示。

## 核对验证集覆盖范围

让评估程序记录每张实际处理完成的图片 ID，包括零检出的图片，并保存本次评估使用的类别映射。覆盖记录包含 `image_ids` 数组和由 `{id, name}` 对象组成的 `categories` 数组。[示例覆盖记录](demo/coverage.json) 对应仓库中的合成数据。对比自己的模型时，应使用每次评估实际产生的记录。

```sh
python -m yolo_regression.manifest --annotations demo/annotations.json --predictions demo/baseline.json --coverage demo/coverage.json --revision baseline-v1 > baseline-manifest.json
python -m yolo_regression.manifest --annotations demo/annotations.json --predictions demo/candidate-equal-recall.json --coverage demo/coverage.json --revision candidate-v2 > candidate-manifest.json
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --baseline-manifest baseline-manifest.json --candidate-manifest candidate-manifest.json --output reports/verified.html --json-output reports/verified.json
```

提供两份运行清单后，如果图片覆盖、类别映射或输入指纹对不上，程序在比较前返回退出码 `2`。COCO 清单核对标注文件的原始字节，YOLO 清单核对同一数据集和划分的标注指纹。报告会记录标注与预测的 SHA-256。可直接传入 `--baseline-revision` 和 `--candidate-revision`，也可在生成清单时记录来源版本。

## CI 检查

可以按类别启用一项或多项阈值。指标超过阈值时检查失败，仍会写出报告。

| 参数 | 检查内容 |
| --- | --- |
| `--max-recall-drop-pp` | 允许的净召回降幅，单位为**百分点**。从 75% 降到 50% 是下降 25 个百分点。 |
| `--max-new-misses` | 允许的新增漏检数，对应基准模型检出而候选模型漏掉的标注。 |
| `--max-new-false-positives` | 允许的新增误检框数，对应候选模型中未配对的误检框。 |
| `--gate-class ID` | 仅检查指定的标注类别 ID。可重复指定多个类别。默认检查全部类别。 |

加上 `--json-output` 可同时保存机器可读的报告。JSON 的 `schema_version` 为 `1`，记录失败类别 ID、指标、实测值和阈值。JSON 包含全部受影响样本，HTML 的预览数量可单独设置。

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --gate-class 0 --max-new-misses 0 --output reports/yolo-regression.html --json-output reports/yolo-regression.json
```

垫片类别的召回率仍为 75%，这条命令会因一处新增漏检而失败。将 [GitHub Actions 示例](examples/github-actions/yolo-regression.yml) 复制到 `.github/workflows/yolo-regression.yml`，可在 CI 中试跑类别和场景检查。PR 检查从目标提交读取基准预测、标注、场景分组和门禁规则，从检出的合并提交读取候选预测。手动运行时，两次 checkout 都使用所选版本。任务摘要记录双方版本、失败规则和受影响图片，并将 HTML 和 JSON 报告保存为工作流产物。用于生产时，替换成自己的数据路径和阈值。[GitHub 任务摘要](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#adding-a-job-summary) · [工作流产物](https://docs.github.com/en/actions/tutorials/store-and-share-data)

| 退出码 | 含义 |
| --- | --- |
| `0` | 报告生成成功，已配置的检查通过。 |
| `1` | 至少一项类别或场景指标超过配置的阈值。 |
| `2` | 参数、输入或输出有误。 |

## 可选的本地 Ollama 诊断

默认检查新增漏检最多的类别。工具会按标注框面积分组，并检查新增漏检附近是否有置信度低于阈值的同类别预测，或者置信度达到阈值的其他类别预测。

加上 `--ollama-model YOUR_LOCAL_MODEL`，即可让本地 Ollama 模型根据已收集的统计选择下一项检查。请求发往 `127.0.0.1:11434`，只包含汇总结果和预定义的检查名称。Ollama 不可用或响应无效时，工具会使用内置规则完成剩余检查。CI 结果由配置的门禁阈值决定。 [Ollama 结构化输出文档](https://docs.ollama.com/capabilities/structured-outputs)

## 可选的 COCO AP 指标

安装指标依赖后，可对比检测框的 mAP50–95、mAP50、mAP75、小中大目标 AP 和逐类别 AP。COCO JSON 与原生 YOLO 标注都支持。使用原生 YOLO 标注时，可一并安装 `yolo` 和 `metrics`。

```sh
python -m pip install -e ".[metrics]"
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --coco-metrics --output reports/coco-ap.html --json-output reports/coco-ap.json
```

评估使用两个导出文件中的全部预测框，按置信度排序，并采用 COCO 默认的 IoU 阈值和 `maxDets=100`。请用相同的推理设置和足够低的导出置信度生成两份预测。`--confidence` 和 `--iou` 用于固定阈值比较及发布门禁。按目标大小统计时，优先使用 COCO 标注的 `area`，否则使用检测框面积。没有可计分标注的类别或尺寸范围，在 HTML 中显示 `—`，在 JSON 中显示 `null`。 [COCO 参考评估器](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [Faster COCO Eval](https://github.com/MiXaiLL76/faster_coco_eval)

JSON 的 `coco_metrics` 节点记录评估后端版本和两版 AP。AP 使用 0 到 1 的刻度，`delta_pp` 是候选减去基准的百分点数。

## 对比不同置信度阈值

重复传入 `--sweep-confidence`，可用同两份预测文件对比不同置信度阈值，评估 IoU 固定。报告包括 `--confidence` 指定的工作阈值，并汇总所有类别的计数。导出预测时，置信度下限应小于或等于要测试的最低阈值。

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate.json --confidence 0.3 --sweep-confidence 0.2 --sweep-confidence 0.9 --output reports/confidence-sweep.html --json-output reports/confidence-sweep.json
```

在 0.30 阈值下，候选模型检出 6 个目标中的 4 个，有 1 个误检框。阈值降到 0.20 后检出 5 个目标，有 1 个误检框，补回了 0.30 阈值下两处新增漏检中的一处。阈值升到 0.90 后检出 2 个目标，误检框数为 0。

JSON 的 `confidence_sweep` 按阈值列出两版的 TP、FP、FN、精确率、召回率和 F1。一个阈值下没有可计分的预测时，精确率为 `null`。`restored_new_misses` 统计在工作阈值下基准检出、候选漏检，且候选能在该行阈值下检出的目标。在 MCP 中，给 `sweep_confidences` 传入一个由 0 到 1 之间的数值组成的数组。发布门禁按工作阈值计算。

## 按相机、光照或其他场景分组比较

通过 `--slices-file` 传入 JSON 数组。每个分组有唯一的 `name` 和一组 `image_ids`，例如 `{"name": "lighting/night", "image_ids": [1, 3]}`。图片 ID 的值和类型须与验证集一致。一张图可以属于多个分组，也可以不分组。[示例分组文件](demo/slices.json)

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --slices-file demo/slices.json --output reports/slices.html --json-output reports/slices.json
```

在这个合成示例中，两个模型整体都检出 6 个目标中的 5 个。夜间组从检出 2/2 降到 1/2，图片 1 出现新增漏检。白天组从 3/4 升到 4/4。每组使用指定的置信度和 IoU，汇总所有类别的非 crowd 目标计算召回率。只有背景或 crowd 标注的组，召回率为 `null`，仍可统计新增误检。

HTML 和 JSON 包含全部分组。在 MCP 中传入 `slices_file`，摘要优先展示召回降幅最大的组，最多 10 组。每组最多列出三张退步样本，JSON 提供图片 ID，HTML 提供文件名。`slice_metrics.covered_images` 是跨组去重后的图片数。COCO AP 按整份验证集计算。

### 给关键场景设置发布门禁

同时传入 `--slices-file` 和 `--slice-gates-file`。每条规则用 `name` 匹配一个场景分组，并设置 `max_recall_drop_pp`、`max_new_misses`、`max_new_false_positives` 中至少一项。召回降幅以百分点为单位，对应分组须有可计分标注。计数阈值是非负整数。指标等于阈值时通过。场景门禁汇总组内所有类别。[门禁文件示例](demo/slice-gates.json)

```sh
python -m yolo_regression --annotations demo/annotations.json --baseline demo/baseline.json --candidate demo/candidate-equal-recall.json --gate-class 0 --max-recall-drop-pp 0 --max-new-false-positives 0 --slices-file demo/slices.json --slice-gates-file demo/slice-gates.json --output reports/slice-gate.html --json-output reports/slice-gate.json
```

示例里的两项类别检查都通过了。夜间组召回下降 50 个百分点，且有 1 处新增漏检，因此命令写出两份报告并返回退出码 `1`。引用未知分组、填写无效规则，或为无可计分标注的组设置召回门禁，都会作为输入错误返回退出码 `2`。

在 MCP 中传入 `slices_file` 和 `slice_gates_file`。JSON 和 MCP 的 `slice_gate` 记录生效阈值、门禁文件摘要和失败指标，每项失败指标最多列出三个相关图片 ID。`gate_failures` 记录类别门禁失败项，`gate_status` 汇总所有配置的门禁。

## 接入 Claude Code、Codex 或其他 MCP 客户端

在本仓库目录下安装可选的 MCP 依赖。需要隔离依赖时，可以先激活 Python 虚拟环境。

```sh
python -m pip install -e ".[mcp]"
```

把下面的 `/absolute/path/to/python` 换成安装依赖时使用的 Python 解释器，把 `/absolute/path/to/workspace` 换成存放验证数据的目录。试跑示例时，将工作目录设为本仓库根目录即可。

```sh
claude mcp add --transport stdio yolo-regression -- "/absolute/path/to/python" -m yolo_regression.mcp_server --workspace "/absolute/path/to/workspace"
codex mcp add yolo-regression -- "/absolute/path/to/python" -m yolo_regression.mcp_server --workspace "/absolute/path/to/workspace"
```

执行所用客户端对应的命令，通过 `claude mcp list` 或 `codex mcp list` 确认注册后，开启新会话。其他本地 MCP 客户端可用同一个解释器和参数，通过 `stdio` 连接。 [Claude Code MCP 配置](https://code.claude.com/docs/en/mcp) · [Codex MCP 配置](https://developers.openai.com/codex/mcp)

试着让客户端用 `demo/annotations.json` 对比 `demo/baseline.json` 和 `demo/candidate.json`，并设置 5 个百分点的召回降幅阈值。`compare_yolo_predictions` 工具会返回结构化诊断摘要、阈值检查结果和完整 HTML 报告路径。超出阈值时仍会生成报告。所有路径解析后都须位于 `--workspace` 目录内，每次调用默认在 `reports/` 下生成一份新报告，已有报告会保留。

MCP 工具也接受 `max_new_misses`、`max_new_false_positives` 和 `gate_class_ids`。如果某类指标超过阈值，可从 `gate_failures` 获取具体规则和实测值。传入 `baseline_manifest` 和 `candidate_manifest` 可核对输入覆盖，通过 `min_localization_drop` 设置定位退步的报告阈值。

要在 MCP 中使用原生 YOLO 输入，可用 `python -m pip install -e ".[mcp,yolo]"` 安装两项依赖。传入 `yolo_data`，并按需设置 `split` 或 `dataset_root`。YAML、图片清单、图片和标签均应位于 MCP 配置的工作目录内。

要在 MCP 中计算 COCO AP，请安装 `.[mcp,metrics]` 并传入 `coco_metrics: true`。摘要按 AP50–95 降幅展示最多 10 个类别，完整的类别表可在 HTML 和 CLI JSON 报告中查看。

### 使用 Skill

仓库自带 [Claude Code Skill](.claude/skills/yolo-regression-check/SKILL.md) 和 [Codex Skill](.agents/skills/yolo-regression-check/SKILL.md)。可以在本仓库中启动客户端，也可以把对应的 `yolo-regression-check` 目录复制到自己项目的同一 Skill 位置。在 Claude Code 中调用 `/yolo-regression-check`，在 Codex 中调用 `$yolo-regression-check`。Skill 优先使用 MCP 工具，也支持直接运行 CLI。 [Claude Code Skills](https://code.claude.com/docs/en/skills) · [Codex Skills](https://developers.openai.com/codex/skills)

## 运行测试

```sh
python -m unittest discover -s tests -v
```

安装可选的 `mcp`、`yolo` 和 `metrics` 依赖后，测试会包含 `stdio`、原生输入和 COCO AP 的集成测试。

## 许可证

[MIT](LICENSE)
