"""Confidence-threshold operating-point sweep; this does not calculate AP50."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

from v1_eval_utils import CLASS_NAMES, image_operating_counts, infer_directory, list_images, load_labels


def parse_thresholds(value):
    try:
        values = sorted(set(float(v.strip()) for v in value.split(",") if v.strip()))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated numeric thresholds") from exc
    if not values or any(not 0 <= v <= 1 for v in values):
        raise argparse.ArgumentTypeError("Thresholds must be in [0, 1]")
    return values


def score_counts(tp, fp, fn):
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Precision/Recall/F1 by confidence threshold (not mAP).")
    parser.add_argument("--data-dir", required=True); parser.add_argument("--weights", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--out", default="results/threshold_sweep.csv")
    parser.add_argument("--conf-thresholds", type=parse_thresholds,
                        default=parse_thresholds("0.001,0.005,0.01,0.02,0.05,0.10"))
    parser.add_argument("--imgsz", type=int, default=640); parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--match-iou", type=float, default=0.5); parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="0"); parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    root = Path(args.data_dir)
    images = list_images(root / "images" / args.split, args.limit)
    gt = load_labels(root / "labels" / args.split, images)
    preds = infer_directory(args.weights, images, imgsz=args.imgsz,
        conf=min(args.conf_thresholds), iou=args.nms_iou, max_det=args.max_det, device=args.device)
    rows = []
    for threshold in args.conf_thresholds:
        totals = {c: [0, 0, 0] for c in range(len(CLASS_NAMES))}
        for image in images:
            counts = image_operating_counts(gt[image.stem], preds[image.stem],
                                            conf_threshold=threshold, iou_threshold=args.match_iou)
            for class_id, values in counts.items():
                for i, value in enumerate(values): totals[class_id][i] += value
        micro = [sum(totals[c][i] for c in totals) for i in range(3)]
        rows.append({"threshold": threshold, "class_id": "ALL_MICRO", "class_name": "ALL_MICRO",
                     **score_counts(*micro)})
        for class_id, class_name in enumerate(CLASS_NAMES):
            rows.append({"threshold": threshold, "class_id": class_id, "class_name": class_name,
                         **score_counts(*totals[class_id])})
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["threshold", "class_id", "class_name", "tp", "fp", "fn", "precision", "recall", "f1"]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    report = {
        "split": args.split, "images": len(images), "weights": str(args.weights),
        "confidence_thresholds": args.conf_thresholds, "matching_iou": args.match_iou,
        "nms_iou": args.nms_iou, "metric": "micro and per-class Precision/Recall/F1 at fixed IoU=0.5",
        "not_calculated": "AP50/mAP@0.5; operating-point analysis is not an official competition score",
        "output_csv": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
