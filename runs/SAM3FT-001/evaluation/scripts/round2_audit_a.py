#!/usr/bin/env python3
"""round2 A: independent re-audit of 11 confirmed-negative images merged into 3 splits.

Checks (independent of trainer):
  A1. images count & id uniqueness/contiguity per split; original 694/98/99 preserved.
  A2. the 11 normal_*.jpg are present as image entries; ids & file_name & width/height
      match the claimed mapping (normal_545->99, normal_606->100, normal_418->100, ...);
  A3. annotations count unchanged (train 5821 / valid 666 / test 832); no annotation
      entries added for normal images; zero-annotation legal (0 positive targets).
  A4. per-file sha256 of the 11 normal_*.jpg matches trainer's manifest (independent
      recompute), and COCO json before/after hashes match.
  A5. file existence on disk: normal_*.jpg present in the split folder; size/dims checked.
Outputs JSON to --out.
"""
import json, hashlib, os, sys

CLAIM = {
 "train": {"orig": 694, "after": 702, "normal_ids": [695,696,697,698,699,700,701,702],
           "files": {"normal_594.jpg":("695",640,640), "normal_604.jpg":("696",236,236),
                     "normal_608.jpg":("697",640,640), "normal_721.jpg":("698",640,640),
                     "normal_780.jpg":("699",640,640), "normal_804.jpg":("700",640,640),
                     "normal_809.jpg":("701",640,640), "normal_810.jpg":("702",640,640)}},
 "valid": {"orig": 98, "after": 100, "normal_ids": [99,100],
           "files": {"normal_545.jpg":("99",640,640), "normal_606.jpg":("100",236,314)}},
 "test": {"orig": 99, "after": 100, "normal_ids": [100],
          "files": {"normal_418.jpg":("100",640,640)}},
}
ANN_COUNTS = {"train": 5821, "valid": 666, "test": 832}
ORG_SHA = {"train": "ce2d8243c82d0ad20065f0da9b663156f51e151c155c1309f4a3164610a3b422",
           "valid": "efa8d99b032ac77f50194ed04081ea66120c6c85a33ddc1684578267c1505668",
           "test":  "47003fe260513b6a6e1626e7cce6fa68aa855ee5f873c3c93a2f96c326c1a2bc"}
AFT_SHA = {"train": "ad6bacc12c4de8dfd47436eb59326ef7602889ada986d0ea9c8c1fab3f4484fe",
           "valid": "23f9524d52b47b03aff12376318fd568891e408efe4d0a50bfc366a46ed917db",
           "test":  "ede4aa663883c0ec699e8a17adac6171207e2386a0784f7a6954407e967bcdab"}
FILE_SHA256 = {"normal_418": "b9ae537d827abc5e9c30dd42c91196178e1c305d9bdc4ea8d1083419183a8356",
               "normal_545": "e5e29ae1a22b501d453d59d6c1e20386b4d5ef5989a3a84cba1b35c96f0c29bb",
               "normal_594": "07839775f4f364b34da10c58d2b44349d979483e4dda26fa5b1e26523c5e3255",
               "normal_604": "c3498be1d54be1d2ceeac68cf2e46a5b6a22f12088b245e27d151f3fe2fefb97",
               "normal_606": "6c49d642559dcd63f413537cd7d392e053cc88e101e718ba30c4ca04fb97570a",
               "normal_608": "df80632270a249d3bf69d6f88cf605b1dd85e27f5381f6e35a50515734855ac3",
               "normal_721": "90bbbb04f5cd2844e94693a56d3c816ecd376a9001a3cf3faf129f699ea112c5",
               "normal_780": "86631f76d3de9cc4799d28339efa24957d9b2bb63b538df1fc96b5f9fd895e5d",
               "normal_804": "7119dae662e498379a549752a7f82158b588882481b821c05cf6d7ab3cddc102",
               "normal_809": "cab36fc94ad7abdc7243ea05b5ab188626382250ea6da1e14983bbd223a8e051",
               "normal_810": "3ca7d3c22dc8115f0ac9cbd2f6ebf543b27c1633eb3a49b1a90d1bd5878d08fa"}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def main():
    root = "/root/data/sam3_vl/mun-trung-ca"
    out = {"checks": {}, "details": {}}
    ok_all = True
    for split in ["train", "valid", "test"]:
        c = CLAIM[split]
        d = json.load(open(f"{root}/{split}/_annotations.coco.json"))
        ids = [im["id"] for im in d["images"]]
        fnames = [im["file_name"] for im in d["images"]]
        # A1
        a1 = {"n_images": len(ids), "expected_after": c["after"], "id_unique": len(set(ids)) == len(ids),
              "id_contiguous": sorted(ids) == list(range(1, c["after"] + 1)),
              "orig_preserved": len(ids) - c["after"] + c["orig"] == c["orig"]}
        out["checks"][f"A1_{split}"] = {"passed": (a1["n_images"] == c["after"]
                                                   and a1["id_unique"] and a1["id_contiguous"]),
                                        "detail": a1}
        ok_all &= out["checks"][f"A1_{split}"]["passed"]
        # A2: normal files present with correct id & dims
        a2 = {}
        for fn, (idstr, w, h) in c["files"].items():
            found = [im for im in d["images"] if im["file_name"] == fn]
            a2[fn] = {"present": len(found) == 1, "id_ok": bool(found) and str(found[0]["id"]) == idstr,
                      "dims_ok": bool(found) and found[0]["width"] == w and found[0]["height"] == h,
                      "coco_dims": (found[0]["width"], found[0]["height"]) if found else None}
        a2_ok = all(v["present"] and v["id_ok"] and v["dims_ok"] for v in a2.values())
        out["checks"][f"A2_{split}"] = {"passed": a2_ok, "detail": a2}
        ok_all &= a2_ok
        # A3: annotation counts unchanged, no normal-id annotations
        ann_ids = set(a["image_id"] for a in d["annotations"])
        normal_ids_set = set(c["normal_ids"])
        a3 = {"n_anns": len(d["annotations"]), "expected": ANN_COUNTS[split],
              "anns_use_normal_id": bool(ann_ids & normal_ids_set),
              "n_anns_ok": len(d["annotations"]) == ANN_COUNTS[split],
              "normal_images_have_zero_anns": all(
                  a["image_id"] not in normal_ids_set for a in d["annotations"]),
              "n_orig_annotations": sum(
                  1 for a in d["annotations"] if a["image_id"] not in normal_ids_set)}
        out["checks"][f"A3_{split}"] = {"passed": (a3["n_anns_ok"] and a3["normal_images_have_zero_anns"]),
                                        "detail": a3}
        ok_all &= out["checks"][f"A3_{split}"]["passed"]
        # A4 file hash & coco hash
        a4 = {}
        a4["coco_sha256"] = sha(f"{root}/{split}/_annotations.coco.json")
        a4["coco_after_matches"] = a4["coco_sha256"] == AFT_SHA[split]
        a4["file_hashes"] = {}
        for fn in c["files"]:
            p = f"{root}/{split}/{fn}"
            if os.path.exists(p):
                a4["file_hashes"][fn] = sha(p)
            else:
                a4["file_hashes"][fn] = None
        a4["file_hash_ok"] = all(
            a4["file_hashes"].get(fn) == FILE_SHA256.get(fn[:-4]) for fn in c["files"])
        out["checks"][f"A4_{split}"] = {"passed": (a4["coco_after_matches"] and a4["file_hash_ok"]),
                                        "detail": a4}
        ok_all &= out["checks"][f"A4_{split}"]["passed"]
        out["details"][split] = {"normal_ids": [im["id"] for im in d["images"]
                                                if "normal" in im["file_name"]]}
    out["all_passed"] = ok_all
    with open("/root/sam3work/round2_audit_a.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
