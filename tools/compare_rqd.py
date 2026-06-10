from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_summary(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image = row["image"]
            out[image] = {
                "rqd_percent": float(row["rqd_percent"]),
                "counted_core_ge_100mm": float(row["counted_core_ge_100mm"]),
                "drilled_length_mm": float(row["drilled_length_mm"]),
                "detections": float(row["detections"]),
                "rows_detected": float(row["rows_detected"]),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare predicted RQD against GT RQD.")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    gt = read_summary(args.gt)
    pred = read_summary(args.pred)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for image in sorted(set(gt) & set(pred)):
        gt_rqd = gt[image]["rqd_percent"]
        pred_rqd = pred[image]["rqd_percent"]
        error = pred_rqd - gt_rqd
        abs_error = abs(error)
        rows.append(
            {
                "image": image,
                "gt_rqd_percent": round(gt_rqd, 2),
                "pred_rqd_percent": round(pred_rqd, 2),
                "error_percent_points": round(error, 2),
                "abs_error_percent_points": round(abs_error, 2),
                "gt_counted_mm": round(gt[image]["counted_core_ge_100mm"], 2),
                "pred_counted_mm": round(pred[image]["counted_core_ge_100mm"], 2),
                "counted_mm_error": round(pred[image]["counted_core_ge_100mm"] - gt[image]["counted_core_ge_100mm"], 2),
                "drilled_length_mm": round(gt[image]["drilled_length_mm"], 2),
                "gt_detections": int(gt[image]["detections"]),
                "pred_detections": int(pred[image]["detections"]),
            }
        )

    out_csv = args.out_dir / "rqd_eval.csv"
    if rows:
        with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    abs_errors = [float(row["abs_error_percent_points"]) for row in rows]
    signed_errors = [float(row["error_percent_points"]) for row in rows]
    within_5 = sum(1 for error in abs_errors if error <= 5.0)
    within_10 = sum(1 for error in abs_errors if error <= 10.0)
    mean_abs = sum(abs_errors) / len(abs_errors) if abs_errors else 0.0
    mean_signed = sum(signed_errors) / len(signed_errors) if signed_errors else 0.0
    max_abs = max(abs_errors) if abs_errors else 0.0
    worst = max(rows, key=lambda row: float(row["abs_error_percent_points"])) if rows else None

    metrics = [
        f"images: {len(rows)}",
        f"mean_abs_error_percent_points: {mean_abs:.2f}",
        f"mean_signed_error_percent_points: {mean_signed:.2f}",
        f"max_abs_error_percent_points: {max_abs:.2f}",
        f"within_5_percent_points: {within_5}/{len(rows)}",
        f"within_10_percent_points: {within_10}/{len(rows)}",
    ]
    if worst:
        metrics.append(
            "worst_image: "
            f"{worst['image']} "
            f"gt={worst['gt_rqd_percent']} "
            f"pred={worst['pred_rqd_percent']} "
            f"abs_error={worst['abs_error_percent_points']}"
        )
    metrics_path = args.out_dir / "rqd_eval_metrics.txt"
    metrics_path.write_text("\n".join(metrics) + "\n", encoding="utf-8")

    print("\n".join(metrics))
    print(f"eval_csv: {out_csv}")
    print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
