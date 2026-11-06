#!/usr/bin/env python3
"""round2 train loader smoke: verify dataset length and negative/oversample entries.

1) COCO_FROM_JSON on updated train json: total images, the 8 confirmed-negative
   normal_* images must yield 3 queries w/ 0 targets; the 27 whiteheads_oversample_*
   copies (ids 703-729) must yield targets (be positive whiteheads examples).
2) Sam3ImageDataset (the actual train dataset class) instantiated exactly as the
   round2 config does -> print/assert Raw dataset length == 729.
"""
import os
from collections import defaultdict
from sam3.train.data.coco_json_loaders import COCO_FROM_JSON
from sam3.train.data.sam3_image_dataset import Sam3ImageDataset

TRAIN_JSON = "/root/data/sam3_vl/mun-trung-ca/train/_annotations.coco.json"
IMG_FOLDER = "/root/data/sam3_vl/mun-trung-ca/train"

# ---- 1. COCO_FROM_JSON ----
loader = COCO_FROM_JSON(annotation_file=TRAIN_JSON, include_negatives=True)
print("images in train json:", len(loader._raw_data))
normal_ids = []
oversample = []
for row in loader._raw_data:
    fn = row["image"]["file_name"]
    if fn.startswith("normal_"):
        normal_ids.append(row["image"]["id"])
    if fn.startswith("whiteheads_oversample_"):
        oversample.append(row["image"]["id"])
print("confirmed-negative (normal_*) ids:", sorted(normal_ids), "count:", len(normal_ids))
print("oversample ids:", sorted(oversample), "count:", len(oversample))
assert len(normal_ids) == 8
assert len(oversample) == 27

# verify negatives: 3 queries, 0 targets
neg_ok = 0
for iid in normal_ids:
    idx = [r["image"]["id"] for r in loader._raw_data].index(iid)
    qs, anns = loader.loadQueriesAndAnnotationsFromDatapoint(idx)
    qtexts = sorted(q["query_text"] for q in qs)
    n_t = sum(len(q["object_ids_output"]) for q in qs)
    ok = (set(qtexts) == {"blackheads", "pustules", "whiteheads"}) and n_t == 0 and len(anns) == 0
    neg_ok += ok
    print(f"  neg img_id={iid} queries={qtexts} n_targets={n_t} ok={ok}")
assert neg_ok == 8, f"negatives not all ok: {neg_ok}/8"

# verify oversample copies: positive targets present (>=1), and specifically whiteheads
pos_ok = 0
for iid in oversample:
    idx = [r["image"]["id"] for r in loader._raw_data].index(iid)
    qs, anns = loader.loadQueriesAndAnnotationsFromDatapoint(idx)
    wh_n = 0
    for q in qs:
        if q["query_text"] == "whiteheads":
            wh_n = len(q["object_ids_output"])
    ok = (len(anns) > 0) and (wh_n > 0)
    pos_ok += ok
    print(f"  oversample img_id={iid} total_anns={len(anns)} whiteheads_targets={wh_n} ok={ok}")
assert pos_ok == 27, f"oversamples not all ok: {pos_ok}/27"

# ---- 2. Sam3ImageDataset length ----
# config: max_ann_per_img=500000, multiplier=1, training=true, use_caching=False, limit_ids=null
ds = Sam3ImageDataset(
    img_folder=IMG_FOLDER, ann_file=TRAIN_JSON,
    transforms=None, max_ann_per_img=500000, multiplier=1, training=True,
    load_segmentation=False, max_train_queries=50000, max_val_queries=50000,
    use_caching=False, limit_ids=None,
)
print("Sam3ImageDataset len (train):", len(ds))
assert len(ds) == 729, f"expected 729, got {len(ds)}"

print("\nALL ROUND2 TRAIN LOADER CHECKS PASS: 729 entries "
      "(694 orig + 8 cnf-neg + 27 oversample); negatives 0-target, oversamples positive.")
