"""Data quality audit for the V1 low-light detection starter kit.

Usage:
    python scripts/audit_dataset.py --data-dir /path/to/starter_kit --out results/audit_report.json
"""
import argparse
import collections
import csv
import json
import os
import statistics

NAMES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup',
         'Dog', 'Motorbike', 'People', 'Table']


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = a[2] * a[3] + b[2] * b[3] - inter
    return inter / ua if ua > 0 else 0.0


def audit_split(root, split):
    img_dir = os.path.join(root, 'images', split)
    lbl_dir = os.path.join(root, 'labels', split)
    imgs = sorted(os.listdir(img_dir))
    per_class = collections.Counter()
    boxes_per_img = []
    tiny, large, border, dup, bad_lines = [], [], [], [], []
    for f in imgs:
        stem = os.path.splitext(f)[0]
        lp = os.path.join(lbl_dir, stem + '.txt')
        boxes = []
        if os.path.exists(lp):
            with open(lp, encoding='utf-8') as fh:
                for line in fh:
                    p = line.split()
                    if not p:
                        continue
                    if len(p) != 5:
                        bad_lines.append(stem)
                        continue
                    c = int(float(p[0]))
                    xc, yc, w, h = map(float, p[1:])
                    boxes.append((c, xc, yc, w, h))
                    per_class[NAMES[c]] += 1
                    if w < 0.01 or h < 0.01:
                        tiny.append(stem)
                    if w * h > 0.5:
                        large.append(stem)
                    if xc - w / 2 < 0.001 or yc - h / 2 < 0.001 or xc + w / 2 > 0.999 or yc + h / 2 > 0.999:
                        border.append(stem)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i][0] == boxes[j][0] and iou(boxes[i][1:], boxes[j][1:]) >= 0.85:
                    dup.append(stem)
        boxes_per_img.append(len(boxes))
    return {
        'images': len(imgs),
        'label_files': len(os.listdir(lbl_dir)) if os.path.isdir(lbl_dir) else 0,
        'boxes': int(sum(per_class.values())),
        'images_without_boxes': int(sum(1 for n in boxes_per_img if n == 0)),
        'bad_label_lines': len(bad_lines),
        'boxes_per_image': {
            'mean': round(statistics.mean(boxes_per_img), 3),
            'median': statistics.median(boxes_per_img),
            'min': min(boxes_per_img),
            'max': max(boxes_per_img),
            'images_gt_20_boxes': int(sum(1 for n in boxes_per_img if n > 20)),
        },
        'per_class_boxes': {k: int(v) for k, v in sorted(per_class.items())},
        'tiny_boxes_w_or_h_lt_0.01': len(tiny),
        'large_boxes_area_gt_0.5': len(large),
        'boxes_touching_border': len(border),
        'same_class_overlap_iou_ge_0.85_pairs': len(dup),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', default='results/audit_report.json')
    args = ap.parse_args()
    report = {s: audit_split(args.data_dir, s) for s in ('train', 'val')}
    test_stems = [os.path.splitext(f)[0] for f in sorted(os.listdir(os.path.join(args.data_dir, 'images', 'test')))]
    with open(os.path.join(args.data_dir, 'sample_submission.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    sub_ids = [r['image_id'] for r in rows]
    report['test'] = {
        'images': len(test_stems),
        'sample_submission_rows': len(rows),
        'image_ids_match_sample_order': test_stems == sub_ids,
        'ground_truth_labels': 'hidden (not provided)',
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
