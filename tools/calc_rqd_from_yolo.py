from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


@dataclass
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float | None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def width(self) -> float:
        return self.x2 - self.x1


def group_name(stem: str) -> str:
    return stem.split("_")[0]


def find_image(image_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def read_yolo_labels(label_path: Path, image_w: int, image_h: int) -> list[Box]:
    boxes: list[Box] = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        conf = float(parts[5]) if len(parts) >= 6 else None
        x1 = (xc - bw / 2) * image_w
        y1 = (yc - bh / 2) * image_h
        x2 = (xc + bw / 2) * image_w
        y2 = (yc + bh / 2) * image_h
        boxes.append(Box(cls=cls, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf))
    return boxes


def cluster_rows(boxes: list[Box], row_count: int) -> list[list[Box]]:
    if not boxes:
        return []
    k = min(row_count, len(boxes))
    ys = sorted(box.cy for box in boxes)
    centers = [ys[round(i * (len(ys) - 1) / max(1, k - 1))] for i in range(k)]
    for _ in range(20):
        rows: list[list[Box]] = [[] for _ in centers]
        for box in boxes:
            idx = min(range(len(centers)), key=lambda i: abs(box.cy - centers[i]))
            rows[idx].append(box)
        new_centers = []
        for idx, row in enumerate(rows):
            if row:
                new_centers.append(sum(box.cy for box in row) / len(row))
            else:
                new_centers.append(centers[idx])
        if max(abs(a - b) for a, b in zip(centers, new_centers)) < 1:
            break
        centers = new_centers
    rows = [[] for _ in centers]
    for box in boxes:
        idx = min(range(len(centers)), key=lambda i: abs(box.cy - centers[i]))
        rows[idx].append(box)
    return [sorted(row, key=lambda box: box.x1) for _, row in sorted(zip(centers, rows), key=lambda item: item[0]) if row]


def read_drill_lengths(path: Path | None) -> dict[str, float]:
    if path is None or not path.exists():
        return {}
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stem = (row.get("image") or row.get("stem") or row.get("image_stem") or "").strip()
            value = (row.get("drilled_length_mm") or row.get("length_mm") or "").strip()
            if stem and value:
                out[Path(stem).stem] = float(value)
    return out


def load_calibration(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def group_calibration(config: dict, stem: str) -> tuple[float, float, float, float, int]:
    defaults = config.get("default", {})
    group = config.get("groups", {}).get(group_name(stem), {})
    x0 = float(group.get("x0_px", defaults.get("x0_px", 0)))
    x1000 = float(group.get("x1000_px", defaults.get("x1000_px", 0)))
    row_length_mm = float(group.get("row_length_mm", defaults.get("row_length_mm", 1000)))
    min_counted_mm = float(group.get("min_counted_length_mm", defaults.get("min_counted_length_mm", 100)))
    row_count = int(group.get("row_count", defaults.get("row_count", 6)))
    if x1000 <= x0:
        raise ValueError(f"Invalid calibration for {stem}: x0={x0}, x1000={x1000}")
    return x0, x1000, row_length_mm, min_counted_mm, row_count


def draw_overlay(image, rows: list[list[Box]], x0: float, x1000: float, row_length_mm: float, min_counted_mm: float) -> None:
    mm_per_px = row_length_mm / (x1000 - x0)
    cv2.line(image, (round(x0), 0), (round(x0), image.shape[0] - 1), (255, 255, 0), 4)
    cv2.line(image, (round(x1000), 0), (round(x1000), image.shape[0] - 1), (255, 255, 0), 4)
    for row_idx, row in enumerate(rows, start=1):
        counted = 0.0
        total = 0.0
        for box in row:
            clipped_w = max(0.0, min(box.x2, x1000) - max(box.x1, x0))
            length_mm = clipped_w * mm_per_px
            total += length_mm
            is_counted = length_mm >= min_counted_mm
            counted += length_mm if is_counted else 0.0
            color = (0, 220, 0) if is_counted else (0, 180, 255)
            cv2.rectangle(image, (round(box.x1), round(box.y1)), (round(box.x2), round(box.y2)), color, 6)
            label = f"{length_mm:.0f}mm"
            cv2.putText(image, label, (round(box.x1), max(40, round(box.y1) - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4)
        if row:
            y = round(sum(box.cy for box in row) / len(row))
            cv2.putText(
                image,
                f"row {row_idx}: RQD {counted / row_length_mm * 100:.1f}%",
                (round(x0) + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.6,
                (255, 255, 0),
                5,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate RQD from YOLO detection labels.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("configs/rqd_calibration.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--drill-length-csv", type=Path)
    parser.add_argument("--save-overlays", action="store_true")
    args = parser.parse_args()

    config = load_calibration(args.calibration)
    drill_lengths = read_drill_lengths(args.drill_length_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.output_dir / "overlays"
    if args.save_overlays:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []

    for label_path in sorted(args.labels_dir.glob("*.txt")):
        image_path = find_image(args.image_dir, label_path.stem)
        if image_path is None:
            print(f"skip missing image: {label_path.stem}")
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"skip unreadable image: {image_path}")
            continue
        image_h, image_w = image.shape[:2]
        boxes = read_yolo_labels(label_path, image_w, image_h)
        x0, x1000, row_length_mm, min_counted_mm, row_count = group_calibration(config, label_path.stem)
        mm_per_px = row_length_mm / (x1000 - x0)
        rows = cluster_rows(boxes, row_count)

        image_total_mm = 0.0
        image_counted_mm = 0.0
        for row_idx, row in enumerate(rows, start=1):
            row_total_mm = 0.0
            row_counted_mm = 0.0
            for det_idx, box in enumerate(row, start=1):
                clipped_w = max(0.0, min(box.x2, x1000) - max(box.x1, x0))
                length_mm = clipped_w * mm_per_px
                counted = length_mm >= min_counted_mm
                row_total_mm += length_mm
                row_counted_mm += length_mm if counted else 0.0
                segment_rows.append(
                    {
                        "image": label_path.stem,
                        "row": row_idx,
                        "det": det_idx,
                        "x1_px": round(box.x1, 2),
                        "x2_px": round(box.x2, 2),
                        "width_px": round(box.width, 2),
                        "length_mm": round(length_mm, 2),
                        "counted_for_rqd": int(counted),
                        "confidence": "" if box.conf is None else round(box.conf, 4),
                    }
                )
            image_total_mm += row_total_mm
            image_counted_mm += row_counted_mm

        drilled_length_mm = float(drill_lengths.get(label_path.stem, len(rows) * row_length_mm))
        rqd = 100.0 * image_counted_mm / drilled_length_mm if drilled_length_mm > 0 else 0.0
        summary_rows.append(
            {
                "image": label_path.stem,
                "rows_detected": len(rows),
                "detections": len(boxes),
                "total_detected_core_mm": round(image_total_mm, 2),
                "counted_core_ge_100mm": round(image_counted_mm, 2),
                "drilled_length_mm": round(drilled_length_mm, 2),
                "rqd_percent": round(rqd, 2),
                "x0_px": x0,
                "x1000_px": x1000,
                "mm_per_px": round(mm_per_px, 6),
            }
        )

        if args.save_overlays:
            draw_overlay(image, rows, x0, x1000, row_length_mm, min_counted_mm)
            cv2.imwrite(str(overlay_dir / f"{label_path.stem}_rqd.jpg"), image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    summary_path = args.output_dir / "rqd_summary.csv"
    segments_path = args.output_dir / "rqd_segments.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)
    with segments_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(segment_rows[0].keys()) if segment_rows else [])
        if segment_rows:
            writer.writeheader()
            writer.writerows(segment_rows)

    if summary_rows:
        avg_rqd = sum(float(row["rqd_percent"]) for row in summary_rows) / len(summary_rows)
        print(f"images: {len(summary_rows)}")
        print(f"average_rqd_percent: {avg_rqd:.2f}")
        print(f"summary: {summary_path}")
        print(f"segments: {segments_path}")
        if args.save_overlays:
            print(f"overlays: {overlay_dir}")


if __name__ == "__main__":
    main()
