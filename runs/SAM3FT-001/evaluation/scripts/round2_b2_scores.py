import json, collections

def load(p):
    return json.load(open(p))

# Whiteheads prediction score distribution, valid vs test (ft)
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
        if a["category_id"] == 3:
            gbi[a["image_id"]].append(a)
    for p in P:
        if p["category_id"] == 3:
            pbi[p["image_id"]].append(p)
    n_img = len(G["images"])
    n_gt = sum(len(v) for v in gbi.values())
    n_img_gt = len(gbi)
    scores_all = sorted(p["score"] for p in [pp for v in pbi.values() for pp in v])
    n_pred = len(scores_all)
    def frac(th):
        return sum(1 for s in scores_all if s >= th) / n_pred if n_pred else None
    print("== %s whiteheads: n_img=%d n_img_gt=%d n_gt=%d n_pred=%d" % (split, n_img, n_img_gt, n_gt, n_pred))
    if scores_all:
        print("   score: med=%.4f p90=%.4f max=%.4f | frac>=0.3=%.3f >=0.4=%.3f >=0.5=%.3f >=0.7=%.3f" % (
            scores_all[len(scores_all)//2], scores_all[int(len(scores_all)*0.9)], scores_all[-1],
            frac(0.3), frac(0.4), frac(0.5), frac(0.7)))
    # per-image pred counts on GT images (density of model output)
    cnt = [len(pbi.get(iid, [])) for iid in gbi]
    if cnt:
        print("   model cls-3 preds on GT images: p25=%d med=%d p90=%d max=%d" % (
            sorted(cnt)[len(cnt)//4], sorted(cnt)[len(cnt)//2],
            sorted(cnt)[int(len(cnt)*0.9)], max(cnt)))
