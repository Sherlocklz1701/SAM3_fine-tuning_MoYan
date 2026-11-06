#!/usr/bin/env python3
"""round2 B1: blackheads FP / over-detection investigation on ft valid+test.

Uses round-1 ft bbox dumps. Quantifies:
  - at thr 0.3/0.4/0.5/0.7: TP/FP/FN, precision/recall, per-image FP mean,
    FP-image count, high-confidence FP (score>=thr),
  - FP composition on the positive-blackheads images: FP boxes vs other-class GT
    overlap (are they near pustules/whiteheads?), box area/size distribution,
    location (center vs border), whether FP overlaps any GT at lower IoU,
  - confirmed-negative FP: requires normal-images predictions (round-2 dumps);
    if provided dir exists, measures FP rate / FP imgs there.

EVALUATION.md 3.1 matching (same-img same-class 1-1, IoU>=0.5, score desc).
All metrics are reference_annotation unless stated confirmed-negative.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

CLASSES = {1: "blackheads", 2: "pustules", 3: "whiteheads"}
MATCH_IOU = 0.50
THRESHOLDS = [0.3, 0.4, 0.5, 0.7]


def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = b1[2] * b1[3]; a2 = b2[2] * b2[3]
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr):
    """1-1 same-class match; returns tp, fp_boxes(list), fp_gtid_near(list)."""
    gt_used = [False] * len(gts)
    preds_sorted = sorted(preds, key=lambda p: (-p["score"], p.get("_id", "")))
    tp = 0
    fp_boxes = []
    for p in preds_sorted:
        if p["score"] < thr:
            continue
        best_i, best_v = -1, MATCH_IOU
        for gi, g in enumerate(gts):
            if gt_used[gi]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v >= best_v:
                best_i, best_v = gi, v
        if best_i >= 0:
            gt_used[best_i] = True
            tp += 1
        else:
            fp_boxes.append(p)
    return tp, fp_boxes, gt_used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True, nargs="+")
    ap.add_argument("--gts", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split_tags", nargs="+", default=None)
    ap.add_argument("--neg_dumps", nargs="*", default="")  # round-2 confirmed-negative predictions
    args = ap.parse_args()
    tags = args.split_tags or [f"s{i}" for i in range(len(args.dumps))]

    all_preds = defaultdict(dict)  # ns image_id -> {catid: [boxes]}
    all_gt = defaultdict(dict)
    for dp, gp, tag in zip(args.dumps, args.gts, tags):
        d = json.load(open(dp))
        gt = json.load(open(gp))
        for i, p in enumerate(d):
            p = dict(p)
            p["_id"] = f"{dp}#{i}"
            ns = f"{tag}:{p['image_id']}"
            all_preds[ns][p["category_id"]] = all_preds[ns].get(
                p["category_id"], []) + [p]
            p["split"] = tag
        for a in gt["annotations"]:
            if a.get("iscrowd", 0) != 0:
                continue
            ns = f"{tag}:{a['image_id']}"
            all_gt[ns][a["category_id"]] = all_gt[ns].get(
                a["category_id"], []) + [a]

    img_ids = sorted(set(all_preds) | set(all_gt))
    out = {"splits": tags, "n_images": len(img_ids), "thresholds": THRESHOLDS}
    rows = {}
    for thr in THRESHOLDS:
        tp = fp = fn = 0
        fp_per_img = {}
        fp_descr = []  # quantitative description of FP boxes
        for iid in img_ids:
            gts = all_gt[iid].get(1, [])
            preds = all_preds[iid].get(1, [])
            m_tp, m_fp, gt_used = match(preds, gts, thr)
            tp += m_tp; fp += len(m_fp); fn += (len(gts) - m_tp)
            fp_per_img[iid] = len(m_fp)
            for b in m_fp:
                # overlap with other-class GT (pustules=2, whiteheads=3) at any IoU
                near_other = []
                bx = b["bbox"]
                for oc in (2, 3):
                    for g in all_gt[iid].get(oc, []):
                        v = iou(bx, g["bbox"])
                        if v > 0:
                            near_other.append((oc, round(v, 3)))
                # overlap with blackheads GT at sub-threshold IoU
                near_bh_low = max([iou(bx, g["bbox"]) for g in gts] or [0.0])
                w, h = bx[2], bx[3]
                area = w * h
                fp_descr.append({
                    "image_id": iid, "score": round(b["score"], 4),
                    "bbox": [round(x, 1) for x in bx], "area": round(area, 1),
                    "wh": round(max(w, h) / min(w, h), 2) if min(w, h) > 0 else None,
                    "overlap_other_gt": near_other,
                    "max_iou_bh_gt": round(near_bh_low, 3),
                    "in_neg_candidate_img": len(gts) == 0,
                })
        n = len(img_ids)
        rows[thr] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp > 0 else None,
            "recall": tp / (tp + fn) if tp + fn > 0 else None,
            "per_image_fp_mean": fp / n if n else None,
            "fp_images": sum(1 for v in fp_per_img.values() if v > 0),
            "fp_img_ids": sorted(iid for iid, v in fp_per_img.items() if v > 0),
            "high_score_fp_ge_05": sum(1 for d in fp_descr if d["score"] >= 0.5),
            "fp_bbox_area_p50": round(float(np.percentile([d["area"] for d in fp_descr], 50)), 1) if fp_descr else None,
            "fp_bbox_area_p90": round(float(np.percentile([d["area"] for d in fp_descr], 90)), 1) if fp_descr else None,
            "fp_overlap_pustules_or_whiteheads_cnt": sum(
                1 for d in fp_descr if d["overlap_other_gt"]),
            "fp_maxiou_bh_ge_02": sum(1 for d in fp_descr if d["max_iou_bh_gt"] >= 0.2),
            "fp_maxiou_bh_lt_02": sum(1 for d in fp_descr if d["max_iou_bh_gt"] < 0.2),
            "fp_descr_sample": sorted(fp_descr, key=lambda d: -d["score"])[:8],
        }
    out["blackheads"] = rows

    # confirmed-negative images (round-2): separate dir of prediction files
    if args.neg_dumps:
        neg_out = {}
        for np_ in args.neg_dumps:
            if not os.path.exists(np_):
                continue
            d = json.load(open(np_))
            byimg = defaultdict(list)
            for p in d:
                byimg[p["image_id"]].append(p)
            tag = os.path.basename(os.path.dirname(np_))
            fps = {iid: [p for p in ps if p["category_id"] == 1 and p["score"] >= 0.5]
                   for iid, ps in byimg.items()}
            neg_out[tag] = {
                "confirmed_neg_images": len(fps),
                "fp_img": sum(1 for v in fps.values() if v),
                "fp_boxes": sum(len(v) for v in fps.values()),
                "fp_rate_ref": (sum(1 for v in fps.values() if v) / len(fps)
                                if fps else None),
                "fp_boxes_by_img": {iid: [round(p["score"], 3) for p in ps]
                                    for iid, ps in fps.items() if ps},
            }
        out["confirmed_negative_fp"] = neg_out

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k in ("n_images",
        "blackheads", "confirmed_negative_fp")}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
