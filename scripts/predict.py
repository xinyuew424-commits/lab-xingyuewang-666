"""Run inference on the 715-image test split and build a submission CSV.

CSV follows sample_submission.csv: id,image_id,prediction_string where
prediction_string is space-separated (class conf xc yc w h) groups, YOLO
normalized values in [0, 1], or the literal 'no box'.
"""
import argparse
import csv
import os
import time
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data-dir', required=True, help='starter_kit folder')
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--conf', type=float, default=0.01)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--device', default='0')
    args = ap.parse_args()

    with open(os.path.join(args.data_dir, 'sample_submission.csv'), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    model = YOLO(args.weights)
    t0 = time.time()
    preds = {}
    src = os.path.join(args.data_dir, 'images', 'test')
    for r in model.predict(source=src, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                           max_det=100, device=args.device, verbose=False, stream=True):
        stem = os.path.splitext(os.path.basename(r.path))[0]
        parts = []
        if r.boxes is not None and len(r.boxes) > 0:
            for c, conf, b in zip(r.boxes.cls.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy(),
                                  r.boxes.xywhn.cpu().numpy()):
                parts.append(f'{int(c)} {float(conf):.4f} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}')
        preds[stem] = ' '.join(parts) if parts else 'no box'

    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'image_id', 'prediction_string'])
        for r in rows:
            w.writerow([r['id'], r['image_id'], preds.get(r['image_id'], 'no box')])
    print('wrote %s rows=%d elapsed_s=%.1f' % (args.out, len(rows), time.time() - t0))


if __name__ == '__main__':
    main()
