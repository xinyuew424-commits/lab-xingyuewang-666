"""Read-only model/label disagreement mining. Predictions are only review cues."""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from v1_eval_utils import CLASS_NAMES, box_iou_xywh, infer_directory, list_images, load_labels


def draw_preview(image_path, gt_rows, pred_rows, destination):
    from PIL import Image, ImageDraw
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for row, color, prefix in [(r, (35, 210, 90), "GT") for r in gt_rows] + [
            (r, (255, 145, 20), "P") for r in pred_rows]:
        x, y, w, h = row["xywh"]
        bounds = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
        text = f"{prefix} {CLASS_NAMES[row['class_id']]}"
        if prefix == "P":
            text += f" {row['conf']:.2f}"
        draw.rectangle(bounds, outline=color, width=2)
        draw.text((bounds[0]+2, max(0, bounds[1]-12)), text, fill=color)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=90)


def main():
    parser = argparse.ArgumentParser(description="Create human-review candidates; never writes label files.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--out-dir", default="results/review_candidates")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--candidate-iou", type=float, default=0.10)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--max-previews", type=int, default=200)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or not 0 <= args.candidate_iou <= args.match_iou <= 1:
        parser.error("Require 0<=conf<=1 and 0<=candidate-iou<=match-iou<=1")

    root = Path(args.data_dir)
    images = list_images(root / "images" / args.split, args.limit)
    labels = load_labels(root / "labels" / args.split, images)
    predictions = infer_directory(args.weights, images, imgsz=args.imgsz, conf=args.conf,
                                  iou=args.nms_iou, max_det=args.max_det, device=args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates, missed_gt, preview_ids = [], [], []
    candidate_types, candidate_classes = Counter(), Counter()

    for image in images:
        image_id = image.stem
        gt_rows, pred_rows = labels[image_id], predictions[image_id]
        flagged = False
        for pred_index, pred in enumerate(sorted(pred_rows, key=lambda r: r["conf"], reverse=True)):
            overlaps = [(box_iou_xywh(pred["xywh"], g["xywh"]), i, g["class_id"])
                        for i, g in enumerate(gt_rows)]
            best_any = max(overlaps, default=(0.0, -1, -1))
            same = [item for item in overlaps if item[2] == pred["class_id"]]
            best_same = max(same, default=(0.0, -1, -1))
            if best_same[0] >= args.match_iou:
                continue
            if best_any[0] >= args.match_iou:
                issue, ref_index = "possible_class_mismatch", best_any[1]
            elif best_same[0] >= args.candidate_iou:
                issue, ref_index = "possible_box_localization_issue", best_same[1]
            elif best_any[0] >= args.candidate_iou:
                issue, ref_index = "possible_class_or_box_issue", best_any[1]
            else:
                issue, ref_index = "unmatched_prediction_review", -1
            reference = gt_rows[ref_index] if ref_index >= 0 else None
            candidates.append({
                "split": args.split, "image_id": image_id, "prediction_index": pred_index,
                "candidate_type": issue,
                "review_priority": "high" if pred["class_id"] in (3, 5, 6, 11) or
                    (reference and reference["class_id"] in (3, 5, 6, 11)) else "normal",
                "pred_class_id": pred["class_id"], "pred_class": CLASS_NAMES[pred["class_id"]],
                "pred_conf": round(pred["conf"], 6),
                "pred_xywh": " ".join(f"{v:.6f}" for v in pred["xywh"]),
                "reference_gt_class": CLASS_NAMES[reference["class_id"]] if reference else "",
                "best_any_gt_iou": round(best_any[0], 6),
                "best_same_class_iou": round(best_same[0], 6),
                "reference_gt_index": ref_index,
            })
            candidate_types[issue] += 1
            candidate_classes[CLASS_NAMES[pred["class_id"]]] += 1
            flagged = True

        # Model misses are coverage cues, not evidence of incorrect ground truth.
        for gt_index, gt_row in enumerate(gt_rows):
            best = max((box_iou_xywh(gt_row["xywh"], p["xywh"])
                        for p in pred_rows if p["class_id"] == gt_row["class_id"]), default=0.0)
            if best < args.candidate_iou:
                missed_gt.append({
                    "split": args.split, "image_id": image_id, "gt_index": gt_index,
                    "class_name": CLASS_NAMES[gt_row["class_id"]],
                    "best_same_class_prediction_iou": round(best, 6),
                    "interpretation": "model_not_covering_gt; inspect image and annotation; not a confirmed label defect",
                })
                flagged = True
        if flagged and len(preview_ids) < args.max_previews:
            preview_ids.append(image_id)
            draw_preview(image, gt_rows, pred_rows, out_dir / "previews" / f"{image_id}.jpg")

    candidate_fields = ["split", "image_id", "prediction_index", "candidate_type", "review_priority",
        "pred_class_id", "pred_class", "pred_conf", "pred_xywh", "reference_gt_class",
        "best_any_gt_iou", "best_same_class_iou", "reference_gt_index"]
    missed_fields = ["split", "image_id", "gt_index", "class_name",
        "best_same_class_prediction_iou", "interpretation"]
    with (out_dir / "prediction_candidates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=candidate_fields); writer.writeheader(); writer.writerows(candidates)
    with (out_dir / "gt_not_covered_by_model.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=missed_fields); writer.writeheader(); writer.writerows(missed_gt)
    summary = {
        "split": args.split, "images_scanned": len(images), "weights": str(args.weights),
        "confidence_floor": args.conf, "nms_iou": args.nms_iou,
        "candidate_iou": args.candidate_iou, "match_iou": args.match_iou,
        "prediction_candidate_rows": len(candidates), "candidate_types": dict(candidate_types),
        "prediction_candidate_classes": dict(candidate_classes),
        "ground_truth_not_covered_by_model_rows": len(missed_gt),
        "preview_images_saved": len(preview_ids), "label_files_modified": False,
        "warning": "All rows are unverified review cues. Unmatched predictions can be false positives or missing labels.",
        "split_warning": "val is diagnostic only; never edit val labels or use val for training." if args.split == "val"
            else "Only manually confirmed train-label changes may be applied in a versioned revision.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
