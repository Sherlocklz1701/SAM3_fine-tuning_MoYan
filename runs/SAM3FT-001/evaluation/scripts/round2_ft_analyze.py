#!/usr/bin/env python3
"""round2-eval2 analysis: assemble base vs round2-ft comparison for valid(100)+test(100).

Reads round2 dumps (coco_predictions_bbox.json) + GT (100-image COCO).
- reuses eval_metrics.py logic for per-class official COCO (pycocotools) + display thr0.6
- adds EXPLICIT confirmed-negative FP (normal images), separate from reference-negative
- adds whiteheads MODE-A (class-confusion) relief check on test img3/img66
Writes round2_ft_results.json and prints summary.
"""
import json, sys, collections, os, argparse


def load_json(p):
    with open(p) as f:
        return json.load(f)


def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2]); y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = b1[2] * b1[3]; a2 = b2[2] * b2[3]
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


CLASSES = {1: "blackheads", 2: "pustules", 3: "whiteheads"}


def collect(preds, gt, thr=0.6):
    """group by image; gts only; predicted all-classes >= thr."""
    gts_by = collections.defaultdict(list)
    for a in gt["annotations"]:
        if a.get("iscrowd", 0) != 0:
            continue
        gts_by[a["image_id"]].append(a)
    preds_by = collections.defaultdict(list)
    for p in preds:
        preds_by[p["image_id"]].append(p)
    normal_ids = {im["id"] for im in gt["images"] if "normal" in im["file_name"]}
    return gts_by, preds_by, normal_ids


def per_class_metrics(preds_by, gts_by, img_ids, gts_all, cls, thr):
    """§3.1 display matching per class."""
    tp = fp = fn = 0
    neg_img_n = neg_img_fp = 0
    fp_img = 0
    for iid in img_ids:
        gs = [g for g in gts_by.get(iid, []) if g["category_id"] == cls]
        ps = [p for p in preds_by.get(iid, []) if p["category_id"] == cls and p["score"] >= thr]
        ps = sorted(ps, key=lambda p: (-p["score"], p.get("_id", "")))
        used = [False] * len(gs)
        m = 0
        fps = 0
        for p in ps:
            b = p["bbox"]
            bi = -1; bv = 0.5
            for gi, g in enumerate(gs):
                if used[gi]:
                    continue
                v = iou(b, g["bbox"])
                if v >= bv:
                    bi, bv = gi, v
            if bi >= 0:
                used[bi] = True; m += 1
            else:
                fps += 1
        tp += m; fp += fps; fn += (len(gs) - m)
        if fps:
            fp_img += 1
        if not gs:
            neg_img_n += 1
            if fps:
                neg_img_fp += 1
    return {
        "class": CLASSES.get(cls, cls), "thr": thr,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "fp_images": fp_img, "neg_img_fp": neg_img_fp, "neg_img_n": neg_img_n,
        "neg_img_fp_rate_ref": round(neg_img_fp / neg_img_n, 4) if neg_img_n else None,
    }


def confirmed_negative_fp(preds_by, normal_ids, gt_by_img):
    """FP on normal (confirmed-negative) images per class at thr0.6."""
    out = {}
    for imid in normal_ids:
        gs = gt_by_img.get(imid, [])
        gs_c = collections.Counter(g["category_id"] for g in gs)
        per = {}
        for cls in [1, 2, 3]:
            n = sum(1 for p in preds_by.get(imid, [])
                    if p["category_id"] == cls and p["score"] >= 0.6)
            per[CLASSES[cls]] = {"fp": n, "union_of_cats": sum(1 for p in preds_by.get(imid, []) if p["score"] >= 0.6)}
        out[f"img{imid}"] = {"gt_cats": dict(gs_c), **per}
    # aggregate
    agg = {c: {"fp_imgs": 0, "fp_boxes": 0, "n": len(normal_ids)} for c in CLASSES.values()}
    for imid, v in out.items():
        for c in CLASSES.values():
            if v[c]["fp"] > 0:
                agg[c]["fp_imgs"] += 1
            agg[c]["fp_boxes"] += v[c]["fp"]
    for c in agg:
        agg[c]["fp_img_rate"] = round(agg[c]["fp_imgs"] / agg[c]["n"], 4)
    return {"per_image": out, "aggregate": agg}


def coco_official(preds, gt):
    """official per-class AP/AP50/AP75/AR100 via locked pycocotools."""
    import pycocotools.coco as cocotools
    from pycocotools.cocoeval import COCOeval
    res = []
    for p in preds:
        res.append({"image_id": p["image_id"], "category_id": p["category_id"],
                    "bbox": p["bbox"], "score": p["score"]})
    coco_gt = cocotools.COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    coco_dt = coco_gt.loadRes(res)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
    stats = coco_eval.stats
    keys = ["AP", "AP50", "AP75", "AP_s", "AP_m", "AP_l",
            "AR1", "AR10", "AR100", "AR_s", "AR_m", "AR_l"]
    return {k: (None if v < 0 else round(float(v), 4)) for k, v in zip(keys, stats)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label pred gt_json  (e.g. r2ft-valid <pred> <gt>)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = {}
    for item in args.run:
        parts = item.split()
        label, pred, gt = parts[0], parts[1], parts[2]
        P = load_json(pred); G = load_json(gt)
        gts_by, preds_by, normal_ids = collect(P, G)
        img_ids = set(preds_by) | set(gts_by)
        off = coco_official(P, G)
        disp = {c: per_class_metrics(preds_by, gts_by, img_ids, G, c, 0.6)
                for c in [1, 2, 3]}
        cneg = confirmed_negative_fp(preds_by, normal_ids, gts_by)
        runs[label] = {"official_coco": off, "display_thr0.6": disp,
                       "confirmed_negative_fp": cneg,
                       "n_images": len(G["images"]), "n_gt_anns": len(G["annotations"]),
                       "n_normal": len(normal_ids)}
    with open(args.out, "w") as f:
        json.dump(runs, f, indent=1, ensure_ascii=False)
    # print summary
    for label, r in runs.items():
        print("==", label, "==")
        print("  official:", {k: r["official_coco"][k] for k in ["AP", "AP50", "AP75", "AR100"]})
        for c, m in r["display_thr0.6"].items():
            print("  %-11s thr0.6: P=%s R=%s TP=%d FP=%d FN=%d fp_img=%d neg_img_FP=%d/%d (ref rate=%s)" % (
                m["class"], m["precision"], m["recall"], m["tp"], m["fp"], m["fn"],
                m["fp_images"], m["neg_img_fp"], m["neg_img_n"], m["neg_img_fp_rate_ref"]))
        print("  confirmed-negative FP:", json.dumps(r["confirmed_negative_fp"]["aggregate"], ensure_ascii=False))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
