#!/usr/bin/env python3
import json, hashlib
M = "/root/data/sam3_vl/manifest.json"
d = json.load(open(M))
print("splits images:", {k: v["images"] for k, v in d["splits"].items()})
print("total_images:", d["total_images"])
print("v2 present:", "v2_round2_confirmed_negatives" in d)
v2 = d.get("v2_round2_confirmed_negatives", {})
print("v2:", json.dumps(v2, ensure_ascii=False, indent=1))
# count normal_ entries in files
import collections
cnt = collections.Counter(r["split"] for split in ("train", "valid", "test") for r in d["files"].get(split, []) if r["file"].startswith("normal_"))
print("normal_ records in files:", dict(cnt))
h = hashlib.sha256(open(M, "rb").read()).hexdigest()
print("manifest sha256:", h)
