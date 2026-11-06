import json, collections

G = json.load(open("/root/data/sam3_vl/mun-trung-ca/train/_annotations.coco.json"))
an = G["annotations"]
per_img = collections.defaultdict(collections.Counter)
for a in an:
    if a.get("iscrowd", 0) != 0:
        continue
    per_img[a["image_id"]][a["category_id"]] += 1

# images with many whiteheads (cat 3) boxes
wh_dense = [(iid, c[3], c[2], c[1], len(G["images"])) for iid, c in per_img.items()
            if c.get(3, 0) >= 20]
wh_dense.sort(key=lambda x: -x[1])
print("train images with >=20 whiteheads boxes: %d" % len(wh_dense))
for iid, wh, pu, bh, _ in wh_dense[:30]:
    print("  train img%d: wh=%d pu=%d bh=%d" % (iid, wh, pu, bh))

# average box size of whiteheads in train vs the high-density ones
import statistics
def area_stats(iid):
    aa = [a["bbox"][2]*a["bbox"][3] for a in an if a["image_id"] == iid and a["category_id"] == 3]
    if not aa:
        return None
    aa.sort()
    return round(aa[len(aa)//2], 1), round(aa[int(len(aa)*0.9)], 1)

print("\narea p50/p90 for top dense-wh train images:")
for iid, wh, pu, bh, _ in wh_dense[:15]:
    s = area_stats(iid)
    print("  train img%d wh=%d pu=%d bh=%d area_p50/p90=%s" % (iid, wh, pu, bh, s))

# global distribution: whiteheads density across train
dens = [c.get(3, 0) for c in per_img.values()]
import numpy as np
arr = np.array(dens)
print("\ntrain whiteheads/img: n_img_with_wh=%d  max=%d  p99=%d p95=%d med=%d" % (
    (arr > 0).sum(), arr.max(), int(np.percentile(arr, 99)), int(np.percentile(arr, 95)), int(np.median(arr))))
