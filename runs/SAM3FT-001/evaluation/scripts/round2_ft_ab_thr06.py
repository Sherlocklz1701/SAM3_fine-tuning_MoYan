#!/usr/bin/env python3
"""Same-threshold(0.6) A/B: round1_ft vs round2_ft on valid and test dumps.
NOTE: round1 valid dump = 98-image COCO (no normal), round2 = 100 (normal imgs have no GT,
so per-class P/R on shared GT images are comparable; only negative-image counts differ -> we
report both). round1 test dump = 99-img, round2 test = 100-img, shared GT identical.
"""
import json, collections

def load(p): return json.load(open(p))
def iou(b1,b2):
    x1=max(b1[0],b2[0]);y1=max(b1[1],b2[1]);x2=min(b1[0]+b1[2],b2[0]+b2[2]);y2=min(b1[1]+b1[3],b2[1]+b2[3]);inter=max(0.,x2-x1)*max(0.,y2-y1);a1=b1[2]*b1[3];a2=b2[2]*b2[3];u=a1+a2-inter;return inter/u if u>0 else 0.
N={1:"blackheads",2:"pustules",3:"whiteheads"}

SPLITS = {
 "valid": ("/root/data/sam3_vl/mun-trung-ca/valid/_annotations.coco.json",
           "/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
           "/root/runs/sam3ft-muntrungca-eval/round2/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json"),
 "test":  ("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json",
           "/root/runs/sam3ft-muntrungca-eval/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json",
           "/root/runs/sam3ft-muntrungca-eval/round2/test_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json"),
}
THR=0.6
for split,(gtp,r1p,r2p) in SPLITS.items():
    G=load(gtp); gby=collections.defaultdict(list)
    for a in G["annotations"]: gby[a["image_id"]].append(a)
    print("="*20, split, "thr0.6", "="*20)
    for label, Pp in [("round1_ft",load(r1p)),("round2_ft",load(r2p))]:
        pby=collections.defaultdict(list)
        for p in Pp: pby[p["image_id"]].append(p)
        line=[]
        for cls in [1,2,3]:
            tp=fp=fn=0; fps_img=0; negfp=negn=0
            for img in set(list(pby)+list(gby)):
                gs=[g for g in gby.get(img,[]) if g["category_id"]==cls]
                ps=[p for p in pby.get(img,[]) if p["category_id"]==cls and p["score"]>=THR]
                ps=sorted(ps,key=lambda p:-p["score"])
                used=[False]*len(gs);m=0;f=0
                for p in ps:
                    bi=-1;bv=0.5
                    for gi,g in enumerate(gs):
                        if used[gi]:continue
                        v=iou(p["bbox"],g["bbox"])
                        if v>=bv:bi,bv=gi,v
                    if bi>=0:used[bi]=True;m+=1
                    else:f+=1
                tp+=m;fp+=f;fn+=(len(gs)-m)
                if f: fps_img+=1
                if not gs:
                    negn+=1
                    if f: negfp+=1
            P=tp/(tp+fp) if tp+fp else None; R=tp/(tp+fn) if tp+fn else None
            line.append("%s: P=%s R=%s TP=%d FP=%d FN=%d fp_img=%d negimg_FP=%d/%d" % (
                N[cls], None if P is None else round(P,3), None if R is None else round(R,3),
                tp,fp,fn,fps_img,negfp,negn))
        print(label, " | ".join(line))
        # per-GT-image denominators for info
