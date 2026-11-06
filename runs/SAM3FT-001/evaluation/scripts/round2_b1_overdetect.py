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

# test FT: high-density over-detection per image
P = load("/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json")
G = load("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")
pbi = collections.defaultdict(list); gbi = collections.defaultdict(list)
for p in P:
    pbi[p["image_id"]].append(p)
for a in G["annotations"]:
    if a.get("iscrowd", 0) != 0:
        continue
    gbi[a["image_id"]].append(a)

# per-image: GT bh count, preds (score desc), matched at thr0.4/0.5, FP, FP-IoU-with-GT
for thr in [0.4, 0.5]:
    print("=== test blackheads thr %.1f : per-image over-detection (GT img only, sorted by density) ===" % thr)
    rows = []
    for iid, gs in gbi.items():
        bh = [g for g in gs if g["category_id"] == 1]
        if not bh:
            continue
        ps = sorted([p for p in pbi.get(iid, []) if p["category_id"] == 1 and p["score"] >= thr],
                    key=lambda x: -x["score"])
        used = [False] * len(bh)
        matched = 0
        fp_boxes = []
        for p in ps:
            bi = -1; bv = 0.5
            for gi, g in enumerate(bh):
                if used[gi]:
                    continue
                v = iou(p["bbox"], g["bbox"])
                if v >= bv:
                    bi, bv = gi, v
            if bi >= 0:
                used[bi] = True; matched += 1
            else:
                fp_boxes.append(p)
        # how many FP overlap GT at <0.5 IoU (fragment near real blackheads)?
        near = sum(1 for p in fp_boxes if max(iou(p["bbox"], g["bbox"]) for g in bh) >= 0.2)
        rows.append((iid, len(bh), len(ps), matched, len(ps) - matched, near))
    rows.sort(key=lambda r: -r[1])
    print("img  GT  preds  matched  FP  FP_nearGT(>=0.2)")
    for r in rows:
        print("img%3d %3d  %4d   %4d   %3d   %3d" % r)

# user-observed images deep dive at thr0.4
print("\n=== user-observed img58/img99 @thr0.4 ===")
for img in [58, 99]:
    bh = [g for g in gbi.get(img, []) if g["category_id"] == 1]
    ps = sorted([p for p in pbi.get(img, []) if p["category_id"] == 1 and p["score"] >= 0.4],
                key=lambda x: -x["score"])
    used = [False] * len(bh); matched = 0; fplist = []
    for p in ps:
        bi = -1; bv = 0.5
        for gi, g in enumerate(bh):
            if used[gi]:
                continue
            v = iou(p["bbox"], g["bbox"])
            if v >= bv:
                bi, bv = gi, v
        if bi >= 0:
            used[bi] = True; matched += 1
        else:
            fplist.append(p)
    fp_area = sorted(p["bbox"][2]*p["bbox"][3] for p in fplist)
    fp_scr = sorted(p["score"] for p in fplist)
    print("img%d: GT=%d preds>=0.4=%d matched=%d FP=%d  FP area p50=%.0f p90=%.0f  FP score med=%.3f" % (
        img, len(bh), len(ps), matched, len(fplist),
        fp_area[len(fp_area)//2] if fp_area else -1,
        fp_area[int(len(fp_area)*0.9)] if fp_area else -1,
        fp_scr[len(fp_scr)//2] if fp_scr else -1))
