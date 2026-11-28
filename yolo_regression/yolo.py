import json
from hashlib import sha256
from math import isfinite
from os.path import abspath
from pathlib import Path

from .inputs import AnnotationInput, Dataset, Id, Image, Label, YoloInput, _integer, _nonempty_string

IMAGE_SUFFIXES = {".avif", ".bmp", ".dng", ".heic", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


def _checked_path(path: Path, workspace: Path | None) -> Path:
    path = Path(abspath(path))
    if workspace is not None and (not path.is_relative_to(workspace) or not path.resolve().is_relative_to(workspace)):
        raise ValueError(f"{path} must be inside the configured workspace")
    return path


def _local_path(base: Path, value, field: str, workspace: Path | None) -> Path:
    value = _nonempty_string(value, field)
    path = Path(value)
    if "://" in value or path.anchor and not path.is_absolute():
        raise ValueError(f"{field} 需要可解析的本地路径")
    return _checked_path(base / path, workspace)


def _categories(data: dict) -> dict[int, str]:
    names = data.get("names")
    count = _integer(data["nc"], "nc", 1) if "nc" in data else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names is None and count is not None:
        if count > 1_000_000:
            raise ValueError("nc 超出可读取的类别数量")
        names = {index: f"class_{index}" for index in range(count)}
    if not isinstance(names, dict) or not names:
        raise ValueError("data.yaml 需要 names 列表、类别映射或 nc")

    result = {}
    for key, name in names.items():
        if isinstance(key, str) and key.isdecimal():
            key = int(key)
        category_id = _integer(key, "names 类别 ID")
        if category_id in result:
            raise ValueError(f"names 有重复的类别 ID {category_id}")
        result[category_id] = _nonempty_string(name, f"names 类别 {category_id}")
    if set(result) != set(range(len(result))) or (count is not None and count != len(result)):
        raise ValueError("names 类别 ID 须从 0 连续编号，类别数应与 nc 一致")
    return dict(sorted(result.items()))


def _split_images(root: Path, data: dict, split: str, workspace: Path | None, paths: set[Path]) -> list[Path]:
    entries = data.get(split)
    if isinstance(entries, str):
        entries = [entries]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"data.yaml 需要 {split} 的图片目录、图片文件或清单")

    images = set()
    for entry in entries:
        path = _local_path(root, entry, split, workspace)
        if path.is_dir():
            images.update(item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES and item.is_file())
        elif path.is_file() and path.suffix.lower() == ".txt":
            paths.add(path.resolve())
            for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
                if line.strip():
                    images.add(_local_path(path.parent, line.strip(), f"{path} 第 {number} 行", workspace))
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.add(path)
        else:
            raise ValueError(f"{split} 路径不存在或格式不支持 — {path}")
    if not images:
        raise ValueError(f"{split} 没有找到图片")
    return sorted(images, key=lambda image: image.as_posix())


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    if "images" in parts[:-1]:
        index = len(parts) - 1 - parts[::-1].index("images")
        parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _read_labels(path: Path, image: Image, categories: dict[int, str], labels: list[Label]):
    if not path.exists():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        context = f"{path} 第 {number} 行"
        cells = line.split()
        if len(cells) != 5:
            raise ValueError(f"{context} 需要 YOLO 检测标签 class x_center y_center width height")
        try:
            category = int(cells[0])
            center_x, center_y, width, height = map(float, cells[1:])
        except ValueError as error:
            raise ValueError(f"{context} 标签格式错误") from error
        if category not in categories or not all(isfinite(value) and 0 <= value <= 1
                                                 for value in (center_x, center_y, width, height)):
            raise ValueError(f"{context} 类别 ID 或归一化坐标超出范围")
        box = (image.width * (center_x - width / 2), image.height * (center_y - height / 2),
               image.width * width, image.height * height)
        if box[2] * box[3] == 0:
            raise ValueError(f"{context} 的框面积须大于零")
        labels.append(Label(len(labels), image.id, category, box, False))


def load_yolo_annotations(source: YoloInput) -> AnnotationInput:
    try:
        import yaml
        from PIL import Image as PillowImage
    except ModuleNotFoundError as error:
        raise ValueError('YOLO 标注支持需要安装可选依赖。运行 python -m pip install -e ".[yolo]"') from error

    config = _checked_path(source.yaml, source.workspace)
    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"无效的 dataset YAML — {config} — {error}") from error
    if not isinstance(data, dict) or source.split not in ("train", "val", "test"):
        raise ValueError("需要检测数据集 YAML 和 train、val 或 test 划分")
    path_value = data.get("path")
    root = (_checked_path(source.dataset_root, source.workspace) if source.dataset_root is not None else
            _local_path(config.parent, "." if path_value is None else path_value, "data.yaml path", source.workspace))
    if not root.is_dir():
        raise ValueError(f"数据集根目录不存在 — {root}")
    resolved_root = root.resolve()
    categories = _categories(data)
    paths = {config.resolve()}
    images: dict[Id, Image] = {}
    labels: list[Label] = []
    fingerprint = sha256(b"yolo-detection-annotations-v1\n")
    fingerprint.update(json.dumps(categories, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    for path in _split_images(root, data, source.split, source.workspace, paths):
        path = _checked_path(path, source.workspace)
        resolved_image = path.resolve()
        if not path.is_relative_to(root) or not resolved_image.is_relative_to(resolved_root):
            raise ValueError(f"图片须位于数据集根目录内 — {path}。可用 --dataset-root 指定共同根目录。")
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            raise ValueError(f"找不到支持的图片 — {path}")
        image_id = int(path.stem) if path.stem.isdecimal() else path.stem
        if image_id in images:
            raise ValueError(f"预测图片 ID {image_id!r} 冲突 — {images[image_id].file_name} 和 {path}")
        try:
            with PillowImage.open(path) as photo:
                width, height = photo.size
                if photo.getexif().get(274) in (5, 6, 7, 8):
                    width, height = height, width
        except (OSError, ValueError, PillowImage.DecompressionBombError) as error:
            raise ValueError(f"读取图片尺寸失败 — {path} — {error}") from error

        image = Image(image_id, path.relative_to(root).as_posix(), width, height)
        images[image_id] = image
        label_path = _checked_path(_label_path(path), source.workspace)
        first = len(labels)
        _read_labels(label_path, image, categories, labels)
        paths.update((resolved_image, label_path.resolve()))
        record = (image.id, image.file_name, width, height,
                  [(label.category_id, label.box) for label in labels[first:]])
        fingerprint.update(b"\n")
        fingerprint.update(json.dumps(record, separators=(",", ":")).encode("utf-8"))

    if not labels:
        raise ValueError(f"{source.split} 需要至少一个 YOLO 检测标注框")
    return AnnotationInput(Dataset(images, categories, labels), fingerprint.hexdigest(), "yolo_txt", root, paths)
