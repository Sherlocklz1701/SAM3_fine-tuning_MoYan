#!/usr/bin/env python3
"""Independent per-class / threshold metrics for SAM3FT-001 eval.

Inputs:
  --pred   dumped predictions JSON (COCO results: list of {image_id, category_id,
           bbox[x,y,w,h], score}) as produced by sam3.eval.coco_writer.PredictionDumper
  --gt     COCO ground-truth JSON (valid/test split _annotations.coco.json)
Outputs (JSON + optional markdown):
  - official per-class AP/AP50/AP75/AR@100 via pycocotools (locked version),
  - EVALUATION.md §3.1 matching (same-image same-class one-to-one, IoU>=0.50,
    score desc, stable candidate-id tiebreak, score >= threshold) per class at
    display thresholds,
  - per-image FP count, FP images, negative-image FP rate (images with no GT for
    the class, labelled clearly as reference), TP/FP/FN,
  - zero-denominator -> null with reason.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
# locked pycocotools version for AP/AR
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES = {1: "blackheads", 2: "pustules", 3: "whiteheads"}
MATCH_IOU = 0.50
DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.5, 0.7]
# scale buckets on GT box AREA in source pixel space (frozen for this eval;
# images are 640x640; model input resolution 1008)
SCALE_BUCKETS = {"small(<1024px²)": (0, 1024), "medium(1024-9216px²)": (1024, 9216),
                 "large(>9216px²)": (9216, float("inf"))}


def _norm_ap(v):
    """pycocotools returns -1.0 when a class has no GT -> null with reason."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, float) and v < 0:
        return None  # no GT for class
    return round(float(v), 4)


def iou(b1, b2):
    """bbox [x,y,w,h]."""
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = b1[2] * b1[3]; a2 = b2[2] * b2[3]
    union = a1 + a2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_one_image(preds, gts, cls, thr):
    """EVALUATION.md §3.1: same-image same-class 1-1, IoU>=0.50, score desc,
    stable tiebreak by (image_id, pred id, cat). Returns tp/fp/fn and matched."""
    # gts are all of class cls on this image
    # preds are all of class cls on this image
    gt_used = [False] * len(gts)
    tid = 0
    matched_gt = 0
    fp = 0
    # sort by score desc, then by stable candidate id (image_id,cat_id,bbox,score)
    preds_sorted = sorted(
        preds, key=lambda p: (-p["score"], p.get("_cand_id", ("0",)),
                              tuple(p["bbox"])))
    for p in preds_sorted:
        if p["score"] < thr:
            continue  # below display threshold -> not counted at this point
        best_i = -1
        best_iou = MATCH_IOU
        for gi, g in enumerate(gts):
            if gt_used[gi]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v >= best_iou:
                best_i = gi
                best_iou = v
        if best_i >= 0:
            gt_used[best_i] = True
            matched_gt += 1
            tid += 1
        else:
            fp += 1
    fn = len(gts) - matched_gt
    tp = matched_gt
    return {"tp": tp, "fp": fp, "fn": fn}


def compute_display_metrics(preds_by_img, gts_by_img, class_ids, thresholds):
    """Per class and threshold, with per-image FP and negative-image FP."""
    out = {}
    for cls in class_ids:
        cname = CLASSES.get(cls, f"class{cls}")
        row = {"class_id": cls, "class_name": cname}
        # scale stratification collects matched/unmatched per scale (thr-independent
        # matching uses IoU>=0.50 without score threshold at -inf for coverage)
        scale_stat = defaultdict(lambda: {"tp": 0, "fn": 0})
        for thr in thresholds:
            tp = fp = fn = 0
            fp_per_image = {}
            neg_img_fp = 0
            neg_img_n = 0
            pos_img_n = 0
            fp_img_ids = []
            for img_id in set(list(preds_by_img.keys()) + list(gts_by_img.keys())):
                gts_c = [g for g in gts_by_img.get(img_id, []) if g["category_id"] == cls]
                preds_c = [p for p in preds_by_img.get(img_id, []) if p["category_id"] == cls]
                pos_img_n += (1 if gts_c else 0)
                if not gts_c:
                    neg_img_n += 1
                    if any(p["score"] >= thr for p in preds_c):
                        neg_img_fp += 1
                m = match_one_image(preds_c, gts_c, cls, thr)
                tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
                fp_per_image[img_id] = m["fp"]
                if m["fp"] > 0:
                    fp_img_ids.append(img_id)
            n_images = len(set(list(preds_by_img.keys()) + list(gts_by_img.keys())))
            precision = tp / (tp + fp) if (tp + fp) > 0 else None
            recall = tp / (tp + fn) if (tp + fn) > 0 else None
            row[f"thr_{thr}"] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision,
                "recall": recall,
                "per_image_fp_mean": (fp / n_images if n_images > 0 else None),
                "fp_images": len(fp_img_ids),
                "fp_image_ids": sorted(fp_img_ids),
                "n_images": n_images,
                "pos_img_n": pos_img_n,
                "neg_img_n_reference": neg_img_n,
                "neg_img_fp_reference": neg_img_fp,
                "neg_img_fp_rate_reference": (
                    neg_img_fp / neg_img_n if neg_img_n > 0 else None),
                "note": ("reference_annotation_metrics; empty/absent label != confirmed negative"
                         if neg_img_n > 0 else "no negative-candidate images"),
            }
        # scale-stratified matched count (matching without score threshold)
        for img_id in gts_by_img:
            for g in gts_by_img[img_id]:
                if g["category_id"] != cls:
                    continue
                area = g["bbox"][2] * g["bbox"][3]
                key = None
                for bname, (lo, hi) in SCALE_BUCKETS.items():
                    if lo <= area < hi:
                        key = bname
                        break
                if key is None:
                    continue
                # matched if any prediction of class with IoU>=0.5 exists
                matched = any(
                    p["category_id"] == cls and iou(p["bbox"], g["bbox"]) >= MATCH_IOU
                    for p in preds_by_img.get(img_id, []))
                if matched:
                    scale_stat[key]["tp"] += 1
                else:
                    scale_stat[key]["fn"] += 1
        row["scale_stratified"] = {
            k: {"n_gt": v["tp"] + v["fn"], "matched": v["tp"], "unmatched": v["fn"],
                "recall_at_iou50": (v["tp"] / (v["tp"] + v["fn"])
                                    if (v["tp"] + v["fn"]) > 0 else None)}
            for k, v in scale_stat.items()
        }
        out[cls] = row
    return out


def compute_coco_per_class(pred_path, gt_path, class_ids):
    """Per-category AP/AP50/AP75/AR@100 with locked pycocotools."""
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(pred_path)
    res = {}
    for cid in class_ids:
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.catIds = [cid]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        stats = ev.stats  # [AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl]
        key_map = {}
        try:
            # per-class stats via precision/recall arrays
            detail = ev.eval
        except Exception:
            detail = None
        res[cid] = {
            "pycocotools_version": COCOeval.__module__,
            "AP": _norm_ap(stats[0]),
            "AP50": _norm_ap(stats[1]),
            "AP75": _norm_ap(stats[2]),
            "AR100": _norm_ap(stats[8]),
            "zero_denominator_reason": (
                "no GT boxes for this class in this split -> AP/AR are null"
                if (isinstance(stats[1], float) and stats[1] < 0) else None),
        }
    # overall
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    stats = ev.stats
    res["overall"] = {
        "AP": round(float(stats[0]), 4), "AP50": round(float(stats[1]), 4),
        "AP75": round(float(stats[2]), 4), "AR100": round(float(stats[8]), 4),
    }
    return res


def load_preds(path):
    with open(path) as f:
        data = json.load(f)
    preds_by_img = defaultdict(list)
    for i, p in enumerate(data):
        p = dict(p)
        p["_cand_id"] = f"p{i}"
        preds_by_img[p["image_id"]].append(p)
    return preds_by_img


def load_gts(path):
    d = json.load(open(path))
    gts_by_img = defaultdict(list)
    for a in d["annotations"]:
        if a.get("iscrowd", 0) != 0:
            continue
        gts_by_img[a["image_id"]].append(a)
    # image id -> width/height (not needed for bbox metrics here)
    return gts_by_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default=",".join(map(str, DEFAULT_THRESHOLDS)))
    ap.add_argument("--classes", default="1,2,3")
    args = ap.parse_args()

    class_ids = [int(x) for x in args.classes.split(",")]
    thresholds = [float(x) for x in args.thresholds.split(",")]
    # keep GT classes that are in our class map
    coco_gt = COCO(args.gt)
    class_ids = [c for c in class_ids if c in CLASSES]
    preds_by_img = load_preds(args.pred)
    gts_by_img = load_gts(args.gt)

    result = {
        "pred_file": args.pred,
        "gt_file": args.gt,
        "match_rule": "EVALUATION.md 3.1: same-image same-class one-to-one, "
                      "IoU>=0.50, score desc, stable candidate-id tiebreak, "
                      "score>=threshold (score==threshold counts)",
        "matching_iou_threshold": MATCH_IOU,
        "display_metrics": compute_display_metrics(preds_by_img, gts_by_img, class_ids, thresholds),
        "coco_official_per_class": compute_coco_per_class(args.pred, args.gt, class_ids),
        "n_pred_images": len(preds_by_img),
        "n_gt_images": len(gts_by_img),
        "n_pred_boxes": sum(len(v) for v in preds_by_img.values()),
        "n_gt_boxes": sum(len(v) for v in gts_by_img.values()),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("display_metrics", "coco_official_per_class")}, indent=1))
    print("coco_official_per_class:", json.dumps(result["coco_official_per_class"], indent=1))
    for cls, row in result["display_metrics"].items():
        print("\n", CLASSES.get(cls), "- thr 0.50:",
              json.dumps(result["display_metrics"][cls]["thr_0.5"], indent=1))


if __name__ == "__main__":
    main()
