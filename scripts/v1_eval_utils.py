"""Read-only evaluation and inference helpers for V1 ExDark.

The local AP50 implementation is diagnostic only, not the official 3LC evaluator.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

CLASS_NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
               "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder, limit=None):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    images = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images found in: {folder}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        images = images[:limit]
    return images


def load_labels(folder, images):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Label directory not found: {folder}")
    output = {}
    for image in images:
        path = folder / f"{image.stem}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing label file: {path}")
        rows = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"{path}:{line_no}: expected 5 YOLO fields")
            try:
                raw_class = float(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: non-numeric value") from exc
            if not raw_class.is_integer() or not 0 <= int(raw_class) < len(CLASS_NAMES):
                raise ValueError(f"{path}:{line_no}: invalid class id")
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
                raise ValueError(f"{path}:{line_no}: coordinates must be finite and normalized")
            if coords[2] <= 0 or coords[3] <= 0:
                raise ValueError(f"{path}:{line_no}: width and height must be positive")
            rows.append({"class_id": int(raw_class), "xywh": coords})
        output[image.stem] = rows
    return output


def infer_directory(weights, images, *, imgsz=640, conf=0.001, iou=0.7,
                    max_det=300, device="0"):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Run with the project's v1-venv Python and install Ultralytics.") from exc
    model = YOLO(str(weights))
    output = {}
    results = model.predict(source=[str(p) for p in images], imgsz=imgsz,
                            conf=conf, iou=iou, max_det=max_det,
                            device=device, stream=True, verbose=False)
    for result in results:
        stem = Path(result.path).stem
        rows = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xywh = boxes.xywhn.cpu().numpy()
            classes = boxes.cls.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            rows = [{"class_id": int(c), "conf": float(s),
                     "xywh": [float(v) for v in box]}
                    for c, s, box in zip(classes, scores, xywh)]
        output[stem] = rows
    missing = [p.stem for p in images if p.stem not in output]
    if missing:
        raise RuntimeError(f"Inference omitted {len(missing)} images: {missing[:5]}")
    return output


def box_iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    inter = max(0.0, min(ax2, bx2)-max(ax1, bx1)) * max(0.0, min(ay2, by2)-max(ay1, by1))
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0


def image_operating_counts(gt_rows, pred_rows, *, conf_threshold, iou_threshold=0.5):
    """Per-class TP/FP/FN with score-ordered, one-to-one matching."""
    output = {}
    for class_id in range(len(CLASS_NAMES)):
        gt_boxes = [r["xywh"] for r in gt_rows if r["class_id"] == class_id]
        detections = sorted(
            (r for r in pred_rows if r["class_id"] == class_id and r["conf"] >= conf_threshold),
            key=lambda r: r["conf"], reverse=True)
        matched = set()
        tp = fp = 0
        for det in detections:
            overlaps = [(box_iou_xywh(det["xywh"], box), i)
                        for i, box in enumerate(gt_boxes) if i not in matched]
            best, index = max(overlaps, default=(0.0, -1))
            if best >= iou_threshold:
                tp += 1
                matched.add(index)
            else:
                fp += 1
        output[class_id] = (tp, fp, len(gt_boxes)-len(matched))
    return output


def _ap101(tp_flags, fp_flags, n_gt):
    if n_gt == 0:
        return float("nan")
    if not tp_flags:
        return 0.0
    tp = np.cumsum(np.asarray(tp_flags, dtype=float))
    fp = np.cumsum(np.asarray(fp_flags, dtype=float))
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    for i in range(len(precision)-2, -1, -1):
        precision[i] = max(precision[i], precision[i+1])
    samples = np.linspace(0.0, 1.0, 101)
    values = [np.max(precision[recall >= r]) if np.any(recall >= r) else 0.0 for r in samples]
    return float(np.mean(values))


def coco_style_map50(image_ids, gt, predictions, *, iou_threshold=0.5,
                     max_dets_per_image=100):
    """Local AP50 diagnostic with 101 recall points and top-100 detections/image.

    The 100-detection cap is applied across all classes per image, similar to
    COCO maxDets=100 at a high level. Exact official evaluator parity is not claimed.
    """
    by_class = {i: [] for i in range(len(CLASS_NAMES))}
    gt_by_slot = {}
    n_gt = {i: 0 for i in range(len(CLASS_NAMES))}
    for slot, image_id in enumerate(image_ids):
        gt_by_slot[slot] = {i: [] for i in range(len(CLASS_NAMES))}
        for row in gt[image_id]:
            gt_by_slot[slot][row["class_id"]].append(row["xywh"])
            n_gt[row["class_id"]] += 1
        detections = sorted(predictions[image_id], key=lambda r: r["conf"], reverse=True)
        for row in detections[:max_dets_per_image]:
            by_class[row["class_id"]].append((row["conf"], slot, row["xywh"]))

    per_class = {}
    for class_id, name in enumerate(CLASS_NAMES):
        detections = sorted(by_class[class_id], key=lambda r: r[0], reverse=True)
        matched = {slot: set() for slot in gt_by_slot}
        tp_flags, fp_flags = [], []
        for _score, slot, box in detections:
            available = [(box_iou_xywh(box, target), i)
                         for i, target in enumerate(gt_by_slot[slot][class_id])
                         if i not in matched[slot]]
            best, index = max(available, default=(0.0, -1))
            if best >= iou_threshold:
                tp_flags.append(1); fp_flags.append(0); matched[slot].add(index)
            else:
                tp_flags.append(0); fp_flags.append(1)
        per_class[name] = _ap101(tp_flags, fp_flags, n_gt[class_id])
    valid = [v for v in per_class.values() if math.isfinite(v)]
    return (float(np.mean(valid)) if valid else float("nan")), per_class
