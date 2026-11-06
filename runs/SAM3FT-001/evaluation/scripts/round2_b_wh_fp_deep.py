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

def analyze_wh(split, dp, gp, thr=0.5):
    P = load(dp); G = load(gp)
    gbi = collections.defaultdict(list); pbi = collections.defaultdict(list)
    for a in G["annotations"]:
        if a.get("iscrowd", 0) != 0:
            continue
        if a["category_id"] == 3:
            gbi[a["image_id"]].append(a)
    for p in P:
        if p["category_id"] == 3:
            pbi[p["image_id"]].append(p)
    per_img = {}
    for iid in set(list(gbi) + list(pbi)):
        gs = gbi.get(iid, []); ps = sorted(pbi.get(iid, []), key=lambda x: -x["score"])
        used = [False] * len(gs)
        tp_overall = 0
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
                used[bi] = True; tp_overall += 1
        fn_count = len(gs) - tp_overall
        fp_count = sum(1 for p in ps if p["score"] >= thr) - tp_overall
        per_img[iid] = {"n_gt": len(gs), "tp": tp_overall, "fn": fn_count, "fp": fp_count,
                        "gt_box_areas": [round(g["bbox"][2]*g["bbox"][3], 1) for g in gs]}
    # sort by FN
    ranked = sorted(per_img.items(), key=lambda kv: -kv[1]["fn"])
    print("== %s whiteheads thr%s: images sorted by FN ==" % (split, thr))
    for iid, v in ranked[:12]:
        print("  img%d: n_gt=%d tp=%d fn=%d fp=%d" % (iid, v["n_gt"], v["tp"], v["fn"], v["fp"]))
    # overall
    tg = sum(v["n_gt"] for v in per_img.values())
    tf = sum(v["tp"] for v in per_img.values())
    print("  TOTAL gt=%d tp=%d fn=%d (R=%.4f)" % (tg, tf, tg - tf, tf/tg if tg else None))
    return per_img

# whiteheads: test vs valid failures
analyze_wh("test",
    "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
    "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json", 0.5)
analyze_wh("valid",
    "/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
    "/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json", 0.5)

# blackheads high-score FP: region/size characterisation on valid+test
print("\n== blackheads high-score FP (score>=0.5) composition ==")
for split, dp, gp in [
    ("valid", "/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
     "/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json"),
    ("test", "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
     "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")]:
    P = load(dp); G = load(gp)
    gbi = collections.defaultdict(list); pbi = collections.defaultdict(list)
    for a in G["annotations"]:
        if a.get("iscrowd", 0) != 0:
            continue
        gbi[a["image_id"]].append(a)
    for p in P:
        pbi[p["image_id"]].append(p)
    fp_bh = []
    for iid in set(list(gbi) + list(pbi)):
        gs = gbi.get(iid, []); ps = sorted(pbi.get(iid, []), key=lambda x: -x["score"])
        used = [False] * len(gs)
        for p in ps:
            if p["score"] < 0.5:
                continue
            bi = -1; bv = 0.5; matched = False
            if p["category_id"] == 1:
                for gi, g in enumerate(gs):
                    if used[gi]:
                        continue
                    v = iou(p["bbox"], g["bbox"])
                    if g["category_id"] == 1 and v >= bv:
                        bi, bv = gi, v
                        matched = True
                if bi >= 0:
                    used[bi] = True
                if not matched and p["category_id"] == 1:
                    fp_bh.append(p)
    # characterise
    areas = [p["bbox"][2]*p["bbox"][3] for p in fp_bh]
    scores = [p["score"] for p in fp_bh]
    print("%s: fp_bh(n>=0.5)=%d area_p50=%.0f p90=%.0f score_p50=%.3f p90=%.3f" % (
        split, len(fp_bh),
        sorted(areas)[len(areas)//2] if areas else -1,
        sorted(areas)[int(len(areas)*0.9)] if areas else -1,
        sorted(scores)[len(scores)//2] if scores else -1,
        sorted(scores)[int(len(scores)*0.9)] if scores else -1))
