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

for img in [66, 3]:
    gs = [a for a in gbi.get(img, []) if a["category_id"] == 3]
    ps2 = [p for p in pbi.get(img, []) if p["category_id"] == 2]  # model says pustules
    # how well do model's class-2 boxing match GT whiteheads?
    # greedy: for each class-2 pred (score>=0.4) find best GT whitehead overlap
    best_overlaps = []
    for p in ps2:
        if p["score"] < 0.4:
            continue
        ov = max(iou(p["bbox"], g["bbox"]) for g in gs) if gs else 0.0
        best_overlaps.append((round(p["score"], 3), round(ov, 3)))
    best_overlaps.sort(key=lambda x: -x[1])
    ge50 = sum(1 for _, ov in best_overlaps if ov >= 0.5)
    ge30 = sum(1 for _, ov in best_overlaps if ov >= 0.3)
    print("test img%d: model class-2 preds(>=0.4)=%d, GT whiteheads=%d" % (img, len(best_overlaps), len(gs)))
    print("   class-2 preds with IoU>=0.5 vs any GT-wh: %d (%d%%)" % (ge50, 100*ge50//max(1,len(best_overlaps))))
    print("   class-2 preds with IoU>=0.3: %d" % ge30)
    print("   sample (score, iou):", best_overlaps[:10])

# Also: what does base predict on img66? (base test dump)
Pb = load("/root/runs/sam3ft-muntrungca-eval/test/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
pbb = collections.defaultdict(list)
for p in Pb:
    pbb[p["image_id"]].append(p)
for img in [66, 3]:
    pr = pbb.get(img, [])
    cnt = collections.Counter(p["category_id"] for p in pr)
    print("base test img%d: pred total=%d by_class=%s" % (img, len(pr), dict(cnt)))
