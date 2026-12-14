"""Train the V1 low-light detector (YOLO11n, 640 px, pinned COCO checkpoint).

Usage:
    python scripts/train.py --data /path/to/dataset.yaml \
        --weights /path/to/yolo11n.pt --project runs --name baseline_e10
"""
import argparse
import os
import time
from ultralytics import YOLO

PINNED_SHA256 = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dataset.yaml (absolute path recommended)')
    ap.add_argument('--weights', default='yolo11n.pt')
    ap.add_argument('--project', default='runs')
    ap.add_argument('--name', default='baseline_e10')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.project, exist_ok=True)
    model = YOLO(args.weights)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, seed=args.seed,
                project=args.project, name=args.name, exist_ok=True,
                pretrained=True, amp=True, plots=True, val=True, verbose=True)
    print('TRAIN_DONE elapsed_min=%.1f' % ((time.time() - t0) / 60.0))
    m = model.val(data=args.data, split='val', imgsz=args.imgsz, batch=args.batch,
                  device=args.device, workers=args.workers,
                  project=args.project, name=args.name + '_val', exist_ok=True, plots=True)
    print('mAP50=%.4f mAP50-95=%.4f' % (m.box.map50, m.box.map))


if __name__ == '__main__':
    main()
