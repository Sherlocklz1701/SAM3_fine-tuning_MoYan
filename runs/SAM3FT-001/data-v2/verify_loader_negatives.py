#!/usr/bin/env python3
"""Smoke-verify COCO_FROM_JSON loads the 11 newly-added negative images in each split.

Two checks per split:
 A) default chunk size (None -> one chunk of all 3 categories): each negative
    image is one datapoint returning exactly 3 queries (blackheads/pustules/
    whiteheads) each with 0 targets and 0 annotations.
 B) category_chunk_size=2 (matches the val config): queries are split across
    chunks; sum over an image's chunks to confirm 3 category queries total with
    0 targets.
"""
import os, sys
from sam3.train.data.coco_json_loaders import COCO_FROM_JSON

BASE = "/root/data/sam3_vl/mun-trung-ca"
EXPECT_QUERIES = {"blackheads", "pustules", "whiteheads"}

def image_idx_map(loader):
    # map image_id -> first datapoint idx (chunks share same image block)
    n_chunks = len(loader.category_chunks)
    out = {}
    for idx in loader.getDatapointIds():
        img_idx = idx // n_chunks
        iid = loader._raw_data[img_idx]["image"]["id"]
        out.setdefault(iid, (img_idx, []))
        out[iid][1].append(idx)
    return out

def id_to_raw_idx(loader):
    return {row["image"]["id"]: i for i, row in enumerate(loader._raw_data)}

def check_A(loader, neg_ids):
    print("  [A: chunk=None, 1 datapoint/image]")
    i2r = id_to_raw_idx(loader)
    for iid in neg_ids:
        qi = i2r[iid]
        qs, anns = loader.loadQueriesAndAnnotationsFromDatapoint(qi)
        img = loader._raw_data[qi]["image"]
        qtexts = sorted(q["query_text"] for q in qs)
        n_t = sum(len(q["object_ids_output"]) for q in qs)
        ok = (set(qtexts) == EXPECT_QUERIES) and n_t == 0 and len(anns) == 0
        print(f"    {'OK ' if ok else 'FAIL'} img_id={iid} file={img['file_name']} "
              f"{img['width']}x{img['height']} queries={qtexts} n_targets={n_t}")
        if not ok:
            sys.exit(1)

def check_B(loader, neg_ids):
    print("  [B: chunk_size=2, sum over chunks/image)]")
    imap = image_idx_map(loader)
    for iid in neg_ids:
        img_idx, idxs = imap[iid]
        img = loader._raw_data[img_idx]["image"]
        all_q, all_a = [], []
        for ix in idxs:
            qs, anns = loader.loadQueriesAndAnnotationsFromDatapoint(ix)
            all_q += qs
            all_a += anns
        qtexts = sorted(q["query_text"] for q in all_q)
        n_t = sum(len(q["object_ids_output"]) for q in all_q)
        ok = (set(qtexts) == EXPECT_QUERIES) and n_t == 0 and len(all_a) == 0
        print(f"    {'OK ' if ok else 'FAIL'} img_id={iid} file={img['file_name']} "
              f"{img['width']}x{img['height']} queries={qtexts} n_targets={n_t} (across {len(idxs)} chunks)")
        if not ok:
            sys.exit(1)

for split in ("train", "valid", "test"):
    ann = os.path.join(BASE, split, "_annotations.coco.json")
    print(f"\n===== split={split} =====")
    # default chunk
    loader_a = COCO_FROM_JSON(annotation_file=ann, include_negatives=True,
                              category_chunk_size=None)
    print("cat_id_to_text:", loader_a._cat_idx_to_text, "| chunks:", loader_a.category_chunks)
    neg_ids = sorted(i["image"]["id"] for i in loader_a._raw_data
                     if i["image"]["file_name"].startswith("normal_"))
    print("negative image ids:", neg_ids)
    assert len(neg_ids) == {"train": 8, "valid": 2, "test": 1}[split]
    check_A(loader_a, neg_ids)
    check_B(COCO_FROM_JSON(annotation_file=ann, include_negatives=True,
                           category_chunk_size=2), neg_ids)

print("\nALL SPLITS PASS: each added negative image yields exactly the 3 category "
      "queries with 0 target annotations (not dropped, not treated as positive).")
