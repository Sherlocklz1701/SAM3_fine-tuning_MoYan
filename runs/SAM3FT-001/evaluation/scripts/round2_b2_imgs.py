import json, collections

def load(p):
    return json.load(open(p))

P = load("/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
G = load("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")
pbi = collections.defaultdict(list)
for p in P:
    pbi[p["image_id"]].append(p)
gbi = collections.defaultdict(list)
for a in G["annotations"]:
    if a.get("iscrowd", 0) != 0:
        continue
    gbi[a["image_id"]].append(a)

for img in [66, 3, 87, 48, 24]:
    g = gbi.get(img, [])
    gcat = collections.Counter(a["category_id"] for a in g)
    garea = [a["bbox"][2]*a["bbox"][3] for a in g]
    pr = pbi.get(img, [])
    pcat = collections.Counter(p["category_id"] for p in pr)
    print("test img%d: GT total=%d by_class=%s (area p50=%.0f)  PRED total=%d by_class=%s" % (
        img, len(g), dict(gcat), sorted(garea)[len(garea)//2] if garea else None,
        len(pr), dict(pcat)))
    # predictions >=0.5 and >=0.3 by class
    for thr in [0.3, 0.5, 0.7]:
        cnt = collections.Counter(p["category_id"] for p in pr if p["score"] >= thr)
        print("   thr%s: preds>=thr by_class=%s" % (thr, dict(cnt)))
    # top-10 scores (any class)
    top = sorted(pr, key=lambda x: -x["score"])[:10]
    print("   top scores:", [(round(p["score"], 3), p["category_id"]) for p in top])
