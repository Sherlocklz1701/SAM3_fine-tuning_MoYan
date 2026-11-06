#!/usr/bin/env python3
"""
round2-data merge: append 11 confirmed-negative face photos into mun-trung-ca splits.
Deterministic split (seed=123, fixed by Lead):
  train: normal (594)(604)(608)(721)(780)(804)(809)(810).jpg
  valid: normal (545)(606).jpg
  test : normal (418).jpg
Target layout: <out>/mun-trung-ca/{train,valid,test}/normal_<n>.jpg
  + append images entry in _annotations.coco.json (no annotations entries).
Also snapshot before/after sha256 for traceability.
"""
import os, json, hashlib, shutil, copy, sys

NORMAL_DIR = "/root/normal"
OUT_BASE = "/root/data/sam3_vl"
DATA_ROOT = os.path.join(OUT_BASE, "mun-trung-ca")
MANIFEST = os.path.join(OUT_BASE, "manifest.json")
WORK = "/root/sam3work/round2_backup"
os.makedirs(WORK, exist_ok=True)

# (source_n, target_split) in Lead order
PLAN = {
    "train": [594, 604, 608, 721, 780, 804, 809, 810],
    "valid": [545, 606],
    "test": [418],
}

def sha256_of(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()

def src_path(n):
    return os.path.join(NORMAL_DIR, f"normal ({n}).jpg")

# ---------- 0. source hashes ----------
src_hashes = {}
for split, ns in PLAN.items():
    for n in ns:
        p = src_path(n)
        assert os.path.isfile(p), f"missing {p}"
        src_hashes[n] = sha256_of(p)

# ---------- 1. snapshot before-hashes of coco jsons + manifest ----------
before = {}
for split in ("train", "valid", "test"):
    cj = os.path.join(DATA_ROOT, split, "_annotations.coco.json")
    before[f"{split}_coco"] = sha256_of(cj)
before["manifest"] = sha256_of(MANIFEST)
with open(os.path.join(WORK, "before_hashes.json"), "w") as f:
    json.dump(before, f, indent=1, ensure_ascii=False)

# ---------- 2. load coco jsons ----------
cocos = {}
for split in ("train", "valid", "test"):
    with open(os.path.join(DATA_ROOT, split, "_annotations.coco.json")) as f:
        cocos[split] = json.load(f)

added_images = {}  # split -> list of new image dicts
new_id_by_img = {}
for split, ns in PLAN.items():
    old = cocos[split]
    max_id = max(i["id"] for i in old["images"])
    image_ids = [i["id"] for i in old["images"]]
    assert len(image_ids) == len(set(image_ids)), "dup ids in original"
    next_id = max_id + 1
    added = []
    for n in ns:
        src = src_path(n)
        dst = os.path.join(DATA_ROOT, split, f"normal_{n}.jpg")
        # copy only if content differs (idempotent-ish); still record hash
        shutil.copyfile(src, dst)
        im = __import__("PIL.Image", fromlist=["Image"]).open(dst)
        w, h = im.size
        entry = {"id": next_id, "file_name": f"normal_{n}.jpg", "width": w, "height": h}
        added.append(entry)
        new_id_by_img[n] = next_id
        next_id += 1
    old["images"].extend(added)
    added_images[split] = added
    # sanity: ids unique, no annotation entries added for new images
    assert len(set(i["id"] for i in old["images"])) == len(old["images"])

# ---------- 3. write coco jsons ----------
for split in ("train", "valid", "test"):
    with open(os.path.join(DATA_ROOT, split, "_annotations.coco.json"), "w") as f:
        json.dump(cocos[split], f, indent=2)
        f.write("\n")

# ---------- 4. update manifest ----------
with open(MANIFEST) as f:
    manifest = json.load(f)
# refresh totals with new counts
for split in ("train", "valid", "test"):
    manifest["splits"][split]["images"] = len(cocos[split]["images"])
manifest["total_images"] = sum(manifest["splits"][s]["images"] for s in ("train", "valid", "test"))
# append file records (keep old ones)
new_files = []
for split, ns in PLAN.items():
    for n in ns:
        dst = os.path.join(DATA_ROOT, split, f"normal_{n}.jpg")
        im = __import__("PIL.Image", fromlist=["Image"]).open(dst)
        new_files.append({
            "split": split,
            "file": f"normal_{n}.jpg",
            "width": im.size[0],
            "height": im.size[1],
            "sha256": sha256_of(dst),
            "num_boxes": 0,
            "confirmed_negative": True,
        })
manifest.setdefault("files", {})
for split in ("train", "valid", "test"):
    manifest["files"].setdefault(split, [])
# note: manifest.files is keyed by split in original; append
for rec in new_files:
    manifest["files"][rec["split"]].append(rec)

# v2 metadata section
manifest["v2_round2_confirmed_negatives"] = {
    "description": "11 user-confirmed no-blackhead face photos, merged 8/2/1 (seed=123). "
                   "0 annotations = all-category empty targets via COCO_FROM_JSON include_negatives=True.",
    "date_utc": "2026-11-06",
    "source_dir": "/root/normal (read-only)",
    "counts": {s: len(PLAN[s]) for s in PLAN},
    "new_image_ids": {s: [i["id"] for i in added_images[s]] for s in added_images},
    "image_size": "604=236x236, 606=236x314, others=640x640 (RGB)",
    "annotations_added": 0,
}
with open(MANIFEST, "w") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
    f.write("\n")

# ---------- 5. after-hashes ----------
after = {"src_hashes": {str(k): v for k, v in src_hashes.items()},
         "copied_file_hashes": {},
         "coco": {}, "manifest": None}
for split, ns in PLAN.items():
    for n in ns:
        after["copied_file_hashes"][f"{split}/normal_{n}.jpg"] = sha256_of(
            os.path.join(DATA_ROOT, split, f"normal_{n}.jpg"))
for split in ("train", "valid", "test"):
    after["coco"][split] = sha256_of(os.path.join(DATA_ROOT, split, "_annotations.coco.json"))
after["manifest"] = sha256_of(MANIFEST)
with open(os.path.join(WORK, "after_hashes.json"), "w") as f:
    json.dump(after, f, indent=1, ensure_ascii=False)

with open(os.path.join(WORK, "added_images_summary.json"), "w") as f:
    json.dump({"new_image_ids": new_id_by_img,
               "per_split_added": {s: added_images[s] for s in added_images},
               "src_hashes": {str(k): v for k, v in src_hashes.items()}},
              f, indent=1, ensure_ascii=False)

print("== RESULT ==")
print("before_hashes:", json.dumps(before))
print("after_hashes:", json.dumps(after))
for split, added in added_images.items():
    print(split, "added:", [(str(i["id"]), i["file_name"], i["width"], i["height"]) for i in added])
print("new_train_totals:", {s: len(cocos[s]["images"]) for s in cocos}, "anns_unchanged_TRAIN:", len(cocos["train"]["annotations"]))
