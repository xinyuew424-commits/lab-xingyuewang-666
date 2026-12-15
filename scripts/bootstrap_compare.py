"""Paired image bootstrap for two checkpoints; local AP50 diagnostic only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from v1_eval_utils import CLASS_NAMES, coco_style_map50, infer_directory, list_images, load_labels


def main():
    parser=argparse.ArgumentParser(description="Paired image bootstrap on fixed val.")
    parser.add_argument("--data-dir",required=True); parser.add_argument("--weights-a",required=True)
    parser.add_argument("--weights-b",required=True); parser.add_argument("--out",default="results/bootstrap_compare.json")
    parser.add_argument("--imgsz",type=int,default=640); parser.add_argument("--min-conf",type=float,default=0.001)
    parser.add_argument("--nms-iou",type=float,default=0.7); parser.add_argument("--max-det",type=int,default=300)
    parser.add_argument("--bootstrap",type=int,default=1000); parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--device",default="0"); parser.add_argument("--limit",type=int,default=None)
    args=parser.parse_args()
    if args.bootstrap<100: parser.error("Use at least 100 replicates; 1000+ recommended")
    if not 0<=args.min_conf<=1: parser.error("--min-conf must be in [0,1]")
    root=Path(args.data_dir); images=list_images(root/"images"/"val",args.limit)
    ids=[p.stem for p in images]; gt=load_labels(root/"labels"/"val",images)
    pred_a=infer_directory(args.weights_a,images,imgsz=args.imgsz,conf=args.min_conf,
        iou=args.nms_iou,max_det=args.max_det,device=args.device)
    pred_b=infer_directory(args.weights_b,images,imgsz=args.imgsz,conf=args.min_conf,
        iou=args.nms_iou,max_det=args.max_det,device=args.device)
    point_a,class_a=coco_style_map50(ids,gt,pred_a); point_b,class_b=coco_style_map50(ids,gt,pred_b)
    rng=np.random.default_rng(args.seed); deltas=np.empty(args.bootstrap,dtype=float)
    for k in range(args.bootstrap):
        sampled=[ids[i] for i in rng.integers(0,len(ids),size=len(ids))]
        score_a,_=coco_style_map50(sampled,gt,pred_a)
        score_b,_=coco_style_map50(sampled,gt,pred_b)
        deltas[k]=score_b-score_a
        if (k+1)%100==0 or k+1==args.bootstrap: print(f"Bootstrap {k+1}/{args.bootstrap}")
    def num(value): return float(value) if np.isfinite(value) else None
    result={
        "split":"val","images":len(ids),"checkpoint_a":str(args.weights_a),"checkpoint_b":str(args.weights_b),
        "metric":"local COCO-style AP50 diagnostic; 101 recall points; IoU=0.50; top 100 detections/image across classes",
        "warning":"Not the 3LC official evaluator or Hub Run; do not report as an official competition score.",
        "inference":{"imgsz":args.imgsz,"min_conf":args.min_conf,"nms_iou":args.nms_iou,"max_det":args.max_det},
        "checkpoint_a_map50":num(point_a),"checkpoint_b_map50":num(point_b),"delta_b_minus_a":num(point_b-point_a),
        "bootstrap":{"replicates":args.bootstrap,"seed":args.seed,
            "delta_ci_95_percentile":[num(np.percentile(deltas,2.5)),num(np.percentile(deltas,97.5))],
            "empirical_fraction_delta_gt_0":num(np.mean(deltas>0))},
        "per_class_ap50":{name:{
            "checkpoint_a":num(class_a[name]),"checkpoint_b":num(class_b[name]),
            "delta":num(class_b[name]-class_a[name]) if np.isfinite(class_a[name]) and np.isfinite(class_b[name]) else None
        } for name in CLASS_NAMES},
        "resampling_unit":"image; same sampled IDs for both checkpoints","label_files_modified":False}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
