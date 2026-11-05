#!/usr/bin/env python3
"""Convert YOLO-detect (mun-trung-ca) export to SAM3 official COCO JSON layout.

Layout produced (mirrors Roboflow-100-VL used by sam3/train):
  <out_root>/mun-trung-ca/{train,valid,test}/
      *.jpg|*.png                 (all image files, flattened)
      _annotations.coco.json      (COCO: images / annotations / categories)

YOLO label (`cls cx cy w h`, normalized 0..1) -> COCO bbox [x,y,w,h] in
absolute pixels, clamped to image bounds. Empty-label images are kept as
annotated-negative images (official loader uses include_negatives).

Class mapping (documented in data.yaml / EVALUATION.md):
  0 -> id 1 "blackheads"  1 -> id 2 "pustules"  2 -> id 3 "whiteheads"

Run:  python convert_yolo_to_coco.py <src_root> <out_root> [--splits train,val,test]
"""
import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict

from PIL import Image

SRC_SUBDIRS = {"train": "train", "val": "valid", "test": "test"}

CAT_MAP = {0: (1, "blackheads"), 1: (2, "pustules"), 2: (3, "whiteheads")}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def convert_split(src_split_dir_img, src_split_dir_lbl, out_dir, split_name, manifest):
    os.makedirs(out_dir, exist_ok=True)
    img_files = sorted(
        f for f in os.listdir(src_split_dir_img)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )
    images, annotations, cat_ids = [], [], []
    ann_id = 1
    for idx, fname in enumerate(img_files, start=1):
        src_img = os.path.join(src_split_dir_img, fname)
        with Image.open(src_img) as im:
            w, h = im.size
        rel = os.path.join(split_name, fname)
        # copy image into output dir (flattened)
        dst_img = os.path.join(out_dir, fname)
        if not os.path.exists(dst_img):
            # hardlink/copy
            try:
                os.link(src_img, dst_img)
            except OSError:
                import shutil

                shutil.copy2(src_img, dst_img)
        file_hash = sha256(src_img)

        lbl_path = os.path.join(src_split_dir_lbl, os.path.splitext(fname)[0] + ".txt")
        boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cls = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    if cls not in CAT_MAP:
                        raise ValueError(f"split={split_name} unknown class {cls}")
                    x = (cx - bw / 2.0) * w
                    y = (cy - bh / 2.0) * h
                    bw_px, bh_px = bw * w, bh * h
                    # clamp to image bounds (COCO bbox x,y,w,h absolute)
                    x = max(0.0, min(x, w - 0.5))
                    y = max(0.0, min(y, h - 0.5))
                    bw_px = max(0.5, min(bw_px, w - x))
                    bh_px = max(0.5, min(bh_px, h - y))
                    boxes.append((cls, x, y, bw_px, bh_px))

        img_id = idx
        images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
                "hash": file_hash,
                "split": split_name,
            }
        )
        for cls, bx, by, bw_, bh_ in boxes:
            cid, cname = CAT_MAP[cls]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(bx, 2), round(by, 2), round(bw_, 2), round(bh_, 2)],
                    "area": round(bw_ * bh_, 2),
                    "iscrowd": 0,
                    "source": "yolov8_export",
                }
            )
            ann_id += 1
            if cid not in cat_ids:
                cat_ids.append(cid)

        manifest.append(
            {
                "split": split_name,
                "file": fname,
                "width": w,
                "height": h,
                "sha256": file_hash,
                "num_boxes": len(boxes),
            }
        )

    categories = [
        {"id": cid, "name": CAT_MAP[cls][1]}
        for cls, (cid, _) in sorted(CAT_MAP.items())
    ]
    # keep only categories that appear (or all 3)
    coco = {
        "images": [{"id": i["id"], "file_name": i["file_name"],
                    "width": i["width"], "height": i["height"]} for i in images],
        "annotations": annotations,
        "categories": categories,
    }
    with open(os.path.join(out_dir, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f, indent=1)
    return (
        len(images),
        {c["name"]: sum(1 for a in annotations if a["category_id"] == c["id"])
         for c in categories},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_root", help="dataset export root containing images/ and labels/")
    ap.add_argument("out_root", help="output root for <out_root>/mun-trung-ca/...")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--supercat", default="mun-trung-ca")
    args = ap.parse_args()

    out_root = os.path.join(args.out_root, args.supercat)
    os.makedirs(out_root, exist_ok=True)
    manifest = OrderedDict()
    summary = {}
    total_imgs = 0
    for s in args.splits.split(","):
        s = s.strip()
        src_img = os.path.join(args.src_root, "images", s)
        src_lbl = os.path.join(args.src_root, "labels", s)
        if not os.path.isdir(src_img):
            print(f"[warn] missing split dir: {src_img}", file=sys.stderr)
            continue
        out_dir = os.path.join(out_root, SRC_SUBDIRS[s] if SRC_SUBDIRS.get(s) else s)
        manifest[SRC_SUBDIRS.get(s, s)] = []
        n, per_cat = convert_split(
            src_img, src_lbl, out_dir, SRC_SUBDIRS.get(s, s), manifest[SRC_SUBDIRS.get(s, s)]
        )
        total_imgs += n
        summary[SRC_SUBDIRS.get(s, s)] = {"images": n, "boxes_by_category": per_cat}
        print(f"[{s}] images={n} boxes_by_cat={per_cat}")

    manifest_path = os.path.join(args.out_root, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(
            {"out_root": out_root, "splits": summary, "total_images": total_imgs,
             "files": manifest},
            f, indent=1,
        )
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
