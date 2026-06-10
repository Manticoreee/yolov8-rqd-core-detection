from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def find_image(image_dir: Path, stem: str) -> Path:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{stem}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(stem)


def group_name(stem: str) -> str:
    return stem.split("_")[0]


def labelme_to_yolo(json_path: Path) -> list[list[float]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    width = float(data["imageWidth"])
    height = float(data["imageHeight"])
    boxes: list[list[float]] = []
    for shape in data.get("shapes", []):
        label = shape.get("label", "").strip()
        if label not in {"core", "rock"}:
            raise ValueError(f"Unexpected label {label!r} in {json_path}")
        points = shape.get("points", [])
        if len(points) != 2:
            raise ValueError(f"Expected rectangle points in {json_path}")
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x1, x2 = max(0.0, min(xs)), min(width, max(xs))
        y1, y2 = max(0.0, min(ys)), min(height, max(ys))
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 1 or box_h <= 1:
            continue
        boxes.append([0.0, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, box_w / width, box_h / height])
    return boxes


def write_labels(path: Path, boxes: list[list[float]]) -> None:
    lines = [f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for cls, x, y, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def hflip_boxes(boxes: list[list[float]]) -> list[list[float]]:
    return [[cls, 1.0 - x, y, w, h] for cls, x, y, w, h in boxes]


def save_image(path: Path, image, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    else:
        cv2.imwrite(str(path), image)


def adjust_brightness_contrast(image, alpha: float = 1.0, beta: float = 0.0):
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def choose_val_stems(stems: list[str], val_count: int, seed: int) -> set[str]:
    rng = random.Random(seed)
    by_group: dict[str, list[str]] = {}
    for stem in stems:
        by_group.setdefault(group_name(stem), []).append(stem)

    groups = {g: sorted(v) for g, v in by_group.items()}
    for stems_in_group in groups.values():
        rng.shuffle(stems_in_group)

    total = len(stems)
    raw_counts = {g: len(v) * val_count / total for g, v in groups.items()}
    val_counts = {g: int(raw_counts[g]) for g in groups}
    remaining = val_count - sum(val_counts.values())
    fractions = sorted(((raw_counts[g] - val_counts[g], g) for g in groups), reverse=True)
    for _, group in fractions[:remaining]:
        val_counts[group] += 1

    val: set[str] = set()
    for group, count in val_counts.items():
        val.update(groups[group][:count])
    return val


def build_dataset(raw_dir: Path, dataset_out: Path, exclude_houtman: bool, seed: int, val_count: int) -> None:
    if dataset_out.exists():
        shutil.rmtree(dataset_out)

    for split in ("train", "valid"):
        (dataset_out / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_out / split / "labels").mkdir(parents=True, exist_ok=True)

    stems = sorted(p.stem for p in raw_dir.glob("*.json"))
    if exclude_houtman:
        stems = [stem for stem in stems if not stem.startswith("Houtman1_")]
    if val_count >= len(stems):
        raise ValueError(f"val_count={val_count} must be smaller than source image count={len(stems)}")

    val_stems = choose_val_stems(stems, val_count, seed)
    rows = ["stem,split,variant,group,boxes"]
    stats = {
        "source_images": len(stems),
        "train_original_images": 0,
        "valid_images": 0,
        "train_total_images": 0,
        "train_total_boxes": 0,
        "valid_boxes": 0,
    }

    train_variants = [
        ("original", lambda img: img, lambda boxes: boxes),
        ("hflip", lambda img: cv2.flip(img, 1), hflip_boxes),
        ("bright_up", lambda img: adjust_brightness_contrast(img, alpha=1.0, beta=25), lambda boxes: boxes),
        ("bright_down", lambda img: adjust_brightness_contrast(img, alpha=1.0, beta=-25), lambda boxes: boxes),
        ("contrast_up", lambda img: adjust_brightness_contrast(img, alpha=1.18, beta=0), lambda boxes: boxes),
        ("contrast_down", lambda img: adjust_brightness_contrast(img, alpha=0.85, beta=0), lambda boxes: boxes),
    ]

    for stem in stems:
        image_path = find_image(raw_dir, stem)
        boxes = labelme_to_yolo(raw_dir / f"{stem}.json")
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        if stem in val_stems:
            shutil.copy2(image_path, dataset_out / "valid" / "images" / image_path.name)
            write_labels(dataset_out / "valid" / "labels" / f"{stem}.txt", boxes)
            rows.append(f"{stem},valid,original,{group_name(stem)},{len(boxes)}")
            stats["valid_images"] += 1
            stats["valid_boxes"] += len(boxes)
            continue

        stats["train_original_images"] += 1
        for variant_name, image_fn, boxes_fn in train_variants:
            out_stem = stem if variant_name == "original" else f"{stem}_aug_{variant_name}"
            out_image = dataset_out / "train" / "images" / f"{out_stem}{image_path.suffix.lower()}"
            out_boxes = boxes_fn(boxes)
            save_image(out_image, image_fn(image))
            write_labels(dataset_out / "train" / "labels" / f"{out_stem}.txt", out_boxes)
            rows.append(f"{out_stem},train,{variant_name},{group_name(stem)},{len(out_boxes)}")
            stats["train_total_images"] += 1
            stats["train_total_boxes"] += len(out_boxes)

    (dataset_out / "data.yaml").write_text(
        f"path: {str(dataset_out).replace(chr(92), '/')}\n"
        "train: train/images\n"
        "val: valid/images\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: core\n",
        encoding="utf-8",
    )
    (dataset_out / "split_aug_val50.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (dataset_out / "dataset_readme.txt").write_text(
        "\n".join(
            [
                "Dataset built for YOLOv8m augmented training with 50 original validation images.",
                f"raw_dir: {raw_dir}",
                f"exclude_houtman: {exclude_houtman}",
                f"seed: {seed}",
                f"validation_count: {val_count}",
                "Validation images are original only.",
                "Training variants: original, hflip, bright_up, bright_down, contrast_up, contrast_down.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"dataset: {dataset_out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--dataset-out", type=Path, required=True)
    parser.add_argument("--exclude-houtman", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-count", type=int, default=50)
    args = parser.parse_args()
    build_dataset(args.raw_dir, args.dataset_out, args.exclude_houtman, args.seed, args.val_count)


if __name__ == "__main__":
    main()
