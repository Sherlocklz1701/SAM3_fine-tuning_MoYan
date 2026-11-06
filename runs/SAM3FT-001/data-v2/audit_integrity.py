#!/usr/bin/env python3
import json, os, hashlib
BASE = "/root/data/sam3_vl/mun-trung-ca"
for split in ("train", "valid", "test"):
    d = json.load(open(f"{BASE}/{split}/_annotations.coco.json"))
    ids = [i["id"] for i in d["images"]]
    fnames = [i["file_name"] for i in d["images"]]
    ann_img_ids = set(a["image_id"] for a in d["annotations"])
    normals = [i for i in d["images"] if i["file_name"].startswith("normal_")]
    dup_ids = len(ids) != len(set(ids))
    dup_fn = len(fnames) != len(set(fnames))
    zero_ann_normals = all(i["id"] not in ann_img_ids for i in normals)
    print(f"{split}: images={len(ids)} anns={len(d['annotations'])} max_img_id={max(ids)} "
          f"dup_ids={dup_ids} dup_fnames={dup_fn} normals={len(normals)} all_normal_zero_ann={zero_ann_normals}")
    for i in normals:
        p = f"{BASE}/{split}/{i['file_name']}"
        h = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else "MISSING"
        print(f"   id={i['id']} {i['file_name']} {i['width']}x{i['height']} sha256={h[:16]}...")
nfiles = sorted(os.listdir("/root/normal"))
exp = sorted([f"normal ({n}).jpg" for n in [418, 545, 594, 604, 606, 608, 721, 780, 804, 809, 810]])
print("normal dir count:", len(nfiles), "unchanged:", nfiles == exp)
