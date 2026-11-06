#!/usr/bin/env python3
"""
round2 whiteheads oversampling for anti class-confusion (whiteheads<->pustules).

Rationale (H1/R1 of round2_whiteheads_regression, Lead-approved minimal & supported):
only global weight_dict/pos_weight exist in IABCEMdetr (no per-class switch) -> use the
data-side oversampling path. Duplicate the top-1/4 whiteheads-dense train images x2:
  - top 27 images by whiteheads box count (>=19)
  - each gets a NEW image id (703..729) + NEW filename whiteheads_oversample_<srcid>.jpg
  - the image FILE is copied too (loader reads by new id independently)
  - that image's annotations are DUPLICATED with the new image_id (new ann ids) so the
    copy is still a whiteheads-positive example (not silently a negative)
Snapshot before/after hashes for traceability.
"""
import os, json, shutil, hashlib, collections

COCO = "/root/data/sam3_vl/mun-trung-ca/train/_annotations.coco.json"
IMG_DIR = "/root/data/sam3_vl/mun-trung-ca/train"
MANIFEST = "/root/data/sam3_vl/manifest.json"
WORK = "/root/sam3work/round2_oversample"
os.makedirs(WORK, exist_ok=True)

def sha(p, c=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(c), b""):
            h.update(b)
    return h.hexdigest()

d = json.load(open(COCO))
cat = {c["id"]: c["name"] for c in d["categories"]}
wh = [cid for cid, n in cat.items() if n == "whiteheads"][0]
img_by_id = {i["id"]: i for i in d["images"]}
anns_by_img = collections.defaultdict(list)
for a in d["annotations"]:
    anns_by_img[a["image_id"]].append(a)

# whiteheads count per image
wh_count = {}
for a in d["annotations"]:
    if a["category_id"] == wh:
        wh_count[a["image_id"]] = wh_count.get(a["image_id"], 0) + 1
whpos = sorted(wh_count.items(), key=lambda kv: (-kv[1], kv[0]))  # desc count, asc id
top = whpos[:27]  # top quartile of 108 wh-positive images (>=19 boxes)
print("oversampling", len(top), "images:", [i for i, _ in top])

before = {"coco": sha(COCO), "manifest": sha(MANIFEST),
          "selected_src_ids": [i for i, _ in top]}
json.dump(before, open(os.path.join(WORK, "before.json"), "w"), indent=1)

max_img_id = max(i["id"] for i in d["images"])
max_ann_id = max(a["id"] for a in d["annotations"])
new_entries = []
new_anns = []
file_hashes = {}
next_img, next_ann = max_img_id + 1, max_ann_id + 1
for src_id, cnt in top:
    src = img_by_id[src_id]
    new_fname = f"whiteheads_oversample_{src_id}.jpg"
    # copy image file
    shutil.copyfile(os.path.join(IMG_DIR, src["file_name"]), os.path.join(IMG_DIR, new_fname))
    file_hashes[new_fname] = sha(os.path.join(IMG_DIR, new_fname))
    new_img = {"id": next_img, "file_name": new_fname,
               "width": src["width"], "height": src["height"]}
    new_entries.append(new_img)
    for a in anns_by_img[src_id]:
        na = dict(a)
        na["id"] = next_ann
        na["image_id"] = next_img
        new_anns.append(na)
        next_ann += 1
    next_img += 1

d["images"].extend(new_entries)
d["annotations"].extend(new_anns)
# integrity
assert len(set(i["id"] for i in d["images"])) == len(d["images"])
assert len(set(a["id"] for a in d["annotations"])) == len(d["annotations"])
json.dump(d, open(COCO, "w"), indent=2, ensure_ascii=False)

# update manifest: totals + file records + v2 section
m = json.load(open(MANIFEST))
m["splits"]["train"]["images"] = len(d["images"])
m["total_images"] = sum(m["splits"][s]["images"] for s in ("train", "valid", "test"))
for e, src_id in zip(new_entries, [i for i, _ in top]):
    m["files"]["train"].append({
        "split": "train", "file": e["file_name"], "width": e["width"],
        "height": e["height"], "sha256": file_hashes[e["file_name"]],
        "num_boxes": sum(1 for a in new_anns if a["image_id"] == e["id"]),
        "oversample_source_id": src_id, "oversample_factor": 2,
    })
m["v2_round2_oversample_whiteheads"] = {
    "description": "top 27 whiteheads-dense train images duplicated x2 (anti whiteheads<->pustules confusion; no per-class loss switch in IABCEMdetr). image + its annotations duplicated with new ids.",
    "selected_src_ids": [i for i, _ in top], "top_count": len(top),
    "new_image_ids": [e["id"] for e in new_entries],
    "threshold": min(c for _, c in top), "total_new_annotations": len(new_anns),
    "method": "data-side oversampling",
}
json.dump(m, open(MANIFEST, "w"), indent=2, ensure_ascii=False)

after = {"coco": sha(COCO), "manifest": sha(MANIFEST),
         "new_image_ids": [e["id"] for e in new_entries],
         "file_hashes": file_hashes}
json.dump(after, open(os.path.join(WORK, "after.json"), "w"), indent=1)
json.dump({"before": before, "after": after,
           "top27_src": [{"id": i, "wh": c} for i, c in top]},
          open(os.path.join(WORK, "oversample_summary.json"), "w"), indent=1)

print("== RESULT ==")
print("new image ids:", [e["id"] for e in new_entries])
print("new anns added:", len(new_anns))
print("train images now:", len(d["images"]), "| anns now:", len(d["annotations"]))
print("before:", json.dumps(before))
print("after:", json.dumps(after))
print("file_hashes:", json.dumps(file_hashes, indent=1))
