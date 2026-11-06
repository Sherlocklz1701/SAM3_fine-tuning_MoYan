import json, collections
import math

def load(p):
    return json.load(open(p))

def iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2]); y2 = min(b1[1] + b1[3], b2[1] + b2[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    a1 = b1[2] * b1[3]; a2 = b2[2] * b2[3]
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.

# whiteheads GT distribution: valid vs test
for split, gp in [("valid", "/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json"),
                  ("test", "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")]:
    G = load(gp)
    imgs = {im["id"]: im for im in G["images"]}
    wh = [a for a in G["annotations"] if a["category_id"] == 3]
    per_img = collections.defaultdict(list)
    for a in wh:
        per_img[a["image_id"]].append(a)
    areas = [a["bbox"][2] * a["bbox"][3] for a in wh]
    side = [max(a["bbox"][2], a["bbox"][3]) for a in wh]
    imgs_with = [k for k, v in per_img.items() if v]
    print("== %s whiteheads: n_boxes=%d n_img_with=%d/%d" % (split, len(wh), len(imgs_with), len(imgs)))
    print("   per-img box counts: min=%d med=%d max=%d  top:" % (
        min(len(v) for v in per_img.values()), 
        sorted(len(v) for v in per_img.values())[len(per_img)//2],
        max(len(v) for v in per_img.values())))
    print("   box area px: min=%.0f p25=%.0f p50=%.0f p75=%.0f max=%.0f" % (
        min(areas), sorted(areas)[len(areas)//4], sorted(areas)[len(areas)//2],
        sorted(areas)[3*len(areas)//4], max(areas)))
    print("   box max-side px: p50=%.0f p90=%.0f" % (
        sorted(side)[len(side)//2], sorted(side)[int(len(side)*0.9)]))
    print("   top-density images:", sorted(per_img.items(), key=lambda kv: -len(kv[1]))[:5])

# ft whiteheads FN/FP on test
def analyze(split, dp, gp):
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
    thr = 0.5
    fn_list = []  # (image_id, gt_area, gt_maxside, why) 
    fp_list = []
    tp = fp_ = fn = 0
    for iid in set(list(gbi) + list(pbi)):
        gs = gbi.get(iid, []); ps = sorted(pbi.get(iid, []), key=lambda x: -x["score"])
        used = [False] * len(gs)
        fps = []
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
                used[bi] = True
            else:
                fps.append(p)
        for gi, g in enumerate(gs):
            if not used[gi]:
                fn_list.append((iid, round(g["bbox"][2]*g["bbox"][3], 1),
                                round(max(g["bbox"][2], g["bbox"][3]), 1)))
        fp_list += fps
        tp += sum(used); fn += len(gs) - sum(used); fp_ += len(fps)
    n_img = len(G["images"])
    print("\n== %s whiteheads thr0.5: TP=%d FP=%d FN=%d P=%.4f R=%.4f per_img_fp=%.3f" % (
        split, tp, fp_, fn, tp/(tp+fp_) if tp+fp_ else float("nan"),
        tp/(tp+fn) if tp+fn else float("nan"), fp_/n_img))
    print("   FN: %d boxes across %d images" % (len(fn_list), len(set(x[0] for x in fn_list))))
    fn_by_img = collections.defaultdict(list)
    for f in fn_list:
        fn_by_img[f[0]].append(f)
    print("   FN top images by count:", sorted(fn_by_img.items(), key=lambda kv: -len(kv[1]))[:8])
    if fn_list:
        fn_area = [f[1] for f in fn_list]
        fn_side = [f[2] for f in fn_list]
        print("   FN box area px: p50=%.0f p90=%.0f | maxside p50=%.1f p90=%.1f" % (
            sorted(fn_area)[len(fn_area)//2], sorted(fn_area)[int(len(fn_area)*0.9)],
            sorted(fn_side)[len(fn_side)//2], sorted(fn_side)[int(len(fn_side)*0.9)]))
    fp_by_img = collections.defaultdict(list)
    for f in fp_list:
        fp_by_img[f["image_id"]].append(f)
    print("   FP: %d boxes across %d test images; top:" % (len(fp_list), len(fp_by_img)))
    for iid, v in sorted(fp_by_img.items(), key=lambda kv: -len(kv[1]))[:8]:
        print("     img%d: %d fp boxes, max score %.3f" % (iid, len(v), max(x["score"] for x in v)))
    return {"split": split, "tp": tp, "fp": fp_, "fn": fn, "fn_img": len(fn_by_img)}

analyze("test", "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
        "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json")
analyze("valid", "/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
        "/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json")
