import json, collections

def load(p):
    return json.load(open(p))

def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2]); y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    a1 = b1[2] * b1[3]; a2 = b2[2] * b2[3]
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.

# 1) user-observed images
preds = load("/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
gt = load("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")
gt_by_img = collections.defaultdict(list)
for a in gt["annotations"]:
    if a.get("iscrowd", 0) != 0:
        continue
    gt_by_img[a["image_id"]].append(a)
pred_by_img = collections.defaultdict(list)
for p in preds:
    pred_by_img[p["image_id"]].append(p)
for img in [58, 99]:
    psa = [p for p in pred_by_img.get(img, []) if p["category_id"] == 1 and p["score"] >= 0.4]
    g1 = [a for a in gt_by_img.get(img, []) if a["category_id"] == 1]
    g2 = [a for a in gt_by_img.get(img, []) if a["category_id"] == 2]
    g3 = [a for a in gt_by_img.get(img, []) if a["category_id"] == 3]
    sc = sorted(p["score"] for p in psa)
    print("img%d thr0.4 blackheads preds=%d GT bh=%d pu=%d wh=%d max_score=%.3f n_ge_0.7=%d" % (
        img, len(psa), len(g1), len(g2), len(g3), sc[-1] if sc else 0, sum(1 for s in sc if s >= 0.7)))

# 2) per-split blackheads P/R/FP
for split, dp, gp in [
    ("valid", "/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
     "/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json"),
    ("test", "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
     "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")]:
    P = load(dp); G = load(gp)
    gbi = collections.defaultdict(list); pbi = collections.defaultdict(list)
    n_imgs = len(G["images"])
    for a in G["annotations"]:
        if a.get("iscrowd", 0) != 0:
            continue
        if a["category_id"] == 1:
            gbi[a["image_id"]].append(a)
    for p in P:
        if p["category_id"] == 1:
            pbi[p["image_id"]].append(p)
    print("\n== %s blackheads (n_images=%d, GT img with bh=%d) ==" % (split, n_imgs, len(gbi)))
    for thr in [0.3, 0.4, 0.5, 0.7]:
        tp = fp_ = fn = 0; fpimg = set()
        for iid in set(list(gbi) + list(pbi)):
            gs = gbi.get(iid, []); ps = sorted(pbi.get(iid, []), key=lambda x: -x["score"])
            used = [False] * len(gs); tpp = 0; fps = 0
            for p in ps:
                if p["score"] < thr:
                    continue
                bi = -1; bv = 0.5
                for gi, g in enumerate(gs):
                    if used[gi]:
                        continue
                    v = iou(p["bbox"], g["bbox"])
                    if v >= bv:
                        bi, bv = gi, v
                if bi >= 0:
                    used[bi] = True; tpp += 1
                else:
                    fps += 1
            tp += tpp; fp_ += fps; fn += (len(gs) - tpp)
            if fps:
                fpimg.add(iid)
        print("  thr%s: P=%.4f R=%.4f TP=%d FP=%d FN=%d fp_img=%d/%d per_img_fp=%.3f" % (
            thr, tp / (tp + fp_) if tp + fp_ else float("nan"),
            tp / (tp + fn) if tp + fn else float("nan"),
            tp, fp_, fn, len(fpimg), n_imgs, fp_ / n_imgs))
