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

G = load("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")
P = load("/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
Pb = load("/root/runs/sam3ft-muntrungca-eval/test/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
gbi = collections.defaultdict(list); pbi = collections.defaultdict(list); pbbi = collections.defaultdict(list)
for a in G["annotations"]:
    if a.get("iscrowd", 0) != 0:
        continue
    gbi[a["image_id"]].append(a)
for p in P:
    pbi[p["image_id"]].append(p)
for p in Pb:
    pbbi[p["image_id"]].append(p)

# For each test image with >=1 FN at thr0.5, classify FN mode:
#  A) model has NO class-3 pred >=0.5 but has class-2 preds overlapping GT-wh>=0.5 with 
#     score>=0.4 (class confusion) — count GT-wh fn
#  B) model HAS class-3 preds >=0.5 but best IoU<0.5 (box precision) — fn count
#  C) neither (model silent or other-class overlap low)
modeA_fn = modeB_fn = modeC_fn = 0
modeA_imgs, modeB_imgs, modeC_imgs = [], [], []
for iid, gs in gbi.items():
    wh = [g for g in gs if g["category_id"] == 3]
    if not wh:
        continue
    ps = [p for p in pbi.get(iid, [])]
    # matched GT at thr0.5
    m3 = sorted([p for p in ps if p["category_id"] == 3 and p["score"] >= 0.5],
                key=lambda x: -x["score"])
    used = [False] * len(wh); tp = 0
    for p in m3:
        bi = -1; bv = 0.5
        for gi, g in enumerate(wh):
            if used[gi]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v >= bv:
                bi, bv = gi, v
        if bi >= 0:
            used[bi] = True; tp += 1
    fn = len(wh) - tp
    if fn == 0:
        continue
    n3_ge05 = len(m3)
    # class-2 preds overlapping unmatched wh
    unmatched_wh = [g for g, u in zip(wh, used) if not u]
    c2 = [p for p in ps if p["category_id"] == 2 and p["score"] >= 0.4]
    overlap2 = sum(1 for p in c2 if any(iou(p["bbox"], g["bbox"]) >= 0.5 for g in unmatched_wh))
    if n3_ge05 < 2 and overlap2 >= 2:
        modeA_fn += fn; modeA_imgs.append((iid, "wh=%d fn=%d" % (len(wh), fn)))
    elif n3_ge05 >= 2:
        modeB_fn += fn; modeB_imgs.append((iid, "wh=%d fn=%d cls3pred>=0.5=%d" % (len(wh), fn, n3_ge05)))
    else:
        modeC_fn += fn; modeC_imgs.append((iid, "wh=%d fn=%d" % (len(wh), fn)))

print("Mode A (class-confusion: CLS3 silent, CLS2 overlaps GT-wh): fn=%d imgs=%s" % (modeA_fn, modeA_imgs[:6]))
print("Mode B (CLS3 present but IoU<0.5): fn=%d imgs=%s" % (modeB_fn, modeB_imgs[:10]))
print("Mode C (other): fn=%d imgs=%s" % (modeC_fn, modeC_imgs[:10]))
print("sum =", modeA_fn + modeB_fn + modeC_fn, "(total FN at thr0.5 = 178)")

# base contrast on the 2 dominant images: base class-3 preds score distribution
print("\nbase on test img66/img3: class-3 pred count & max score")
for img in [66, 3]:
    c3 = [p for p in pbbi.get(img, []) if p["category_id"] == 3]
    sc = sorted(p["score"] for p in c3)
    print("  img%d: base cls-3 preds=%d max_score=%.4f n_ge_0.3=%d n_ge_0.5=%d" % (
        img, len(c3), sc[-1] if sc else 0, sum(1 for s in sc if s >= 0.3),
        sum(1 for s in sc if s >= 0.5)))
