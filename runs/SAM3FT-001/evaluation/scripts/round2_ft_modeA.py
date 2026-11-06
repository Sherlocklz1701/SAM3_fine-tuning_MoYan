#!/usr/bin/env python3
"""MODE-A relief check for round2-ft vs round1-ft on test img3/img66 (whiteheads).
Also per-image decomposition of whiteheads FN for test_ft at thr0.6 (round1: 178 FN, 140 = class-confusion).
Also blackheads/pustules per-image recall deltas round1 vs round2.
"""
import json, collections

def load(p): return json.load(open(p))
def iou(b1,b2):
    x1=max(b1[0],b2[0]);y1=max(b1[1],b2[1]);x2=min(b1[0]+b1[2],b2[0]+b2[2]);y2=min(b1[1]+b1[3],b2[1]+b2[3]);inter=max(0.,x2-x1)*max(0.,y2-y1);a1=b1[2]*b1[3];a2=b2[2]*b2[3];u=a1+a2-inter;return inter/u if u>0 else 0.

TEST_GT = "/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json"
R1 = "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json"
R2 = "/root/runs/sam3ft-muntrungca-eval/round2/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json"

G = load(TEST_GT)
gby = collections.defaultdict(list)
for a in G["annotations"]:
    gby[a["image_id"]].append(a)

for label, P in [("round1_ft", load(R1)), ("round2_ft", load(R2))]:
    pby = collections.defaultdict(list)
    for p in P:
        pby[p["image_id"]].append(p)
    print("=", label, "=")
    for img in [3, 66]:
        gs_wh = [g for g in gby.get(img, []) if g["category_id"] == 3]
        ps = pby.get(img, [])
        c = collections.Counter(p["category_id"] for p in ps if p["score"] >= 0.6)
        # how many class-3 preds >=0.6 ; how many class-2 preds >=0.6 overlap wh GT
        pred3 = sorted([p for p in ps if p["category_id"] == 3 and p["score"] >= 0.6], key=lambda p:-p["score"])
        pred2 = [p for p in ps if p["category_id"] == 2 and p["score"] >= 0.6]
        matched3 = 0; used=[False]*len(gs_wh)
        for p in pred3:
            bi=-1;bv=0.5
            for gi,g in enumerate(gs_wh):
                if used[gi]: continue
                v=iou(p["bbox"],g["bbox"])
                if v>=bv: bi,bv=gi,v
            if bi>=0: used[bi]=True;matched3+=1
        cls2_overlap_wh = sum(1 for p in pred2 if any(iou(p["bbox"],g["bbox"])>=0.5 for g in gs_wh))
        print("  img%-3d GT_wh=%-3d pred>=0.6 bycat=%s  CLS3_match=%-2d  CLS2(=pustules)>=0.6 overlap wh-ioU0.5: %d  CLS3 maxscore>=0.6: %d" % (
            img, len(gs_wh), dict(c), matched3, cls2_overlap_wh,
            sum(1 for p in ps if p["category_id"]==3 and p["score"]>=0.6)))

# Whiteheads FN per-image decomposition (test_ft round2) at thr0.6
print("=", "test_ft whiteheads FN @thr0.6 per image", "=")
pby = collections.defaultdict(list)
for p in load(R2):
    pby[p["image_id"]].append(p)
rows=[]
for img, gs in gby.items():
    gs_wh=[g for g in gs if g["category_id"]==3]
    if not gs_wh: continue
    ps=pby.get(img,[])
    pred3=sorted([p for p in ps if p["category_id"]==3 and p["score"]>=0.6],key=lambda p:-p["score"])
    used=[False]*len(gs_wh); matched=0; fps=[]
    for p in pred3:
        bi=-1;bv=0.5
        for gi,g in enumerate(gs_wh):
            if used[gi]:continue
            v=iou(p["bbox"],g["bbox"])
            if v>=bv: bi,bv=gi,v
        if bi>=0: used[bi]=True;matched+=1
        else: fps.append(p)
    fn=len(gs_wh)-matched
    cls2_overlap=sum(1 for p in ps if p["category_id"]==2 and p["score"]>=0.6 and any(iou(p["bbox"],g["bbox"])>=0.5 for g in gs_wh))
    rows.append((img,len(gs_wh),matched,fn,cls2_overlap,len(fps)))
rows.sort(key=lambda r:-r[3])
print("img  GT  tp  fn  cls2_overlap(wh) fuel  cls3_fp")
for r in rows:
    print("%4d %3d %3d %3d  %3d  %3d" % r)
