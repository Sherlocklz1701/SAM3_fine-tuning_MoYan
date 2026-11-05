#!/usr/bin/env python3
"""Independent data audit for SAM3FT-001 (mun-trung-ca COCO conversion).

GPU-free. Re-checks the YOLO->COCO conversion (D01-D06) WITHOUT trusting the
conversion script's own output:
  1. recompute per-class box counts from RAW YOLO label txt files,
  2. validate COCO JSON structure / bbox / category mapping / iscrowd,
  3. independently hash converted images and compare to manifest,
  4. detect exact-duplicate content across splits (leakage signal),
  5. screen for region-level / oversized boxes (D02 candidates),
  6. count empty-label images (annotated negatives, D05).

Outputs JSON + markdown summary. Writes only into the given out_dir.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

RAW_ROOT = "/root/datasets/mun-trung-ca-iv8iyolov8-33ecda98"
COCO_ROOT = "/root/data/sam3_vl/mun-trung-ca"
MANIFEST = "/root/data/sam3_vl/manifest.json"
# EVALUATION.md/EXPERIMENT.md class map: raw 0/1/2 -> coco 1/2/3
RAW_TO_COCO = {0: 1, 1: 2, 2: 3}
COCO_TO_NAME = {1: "blackheads", 2: "pustules", 3: "whiteheads"}
# region-box screening threshold (screening only, not automatic exclusion):
# box area >= 20% of image area OR max(bw,bh) >= 40% of min(w,h)
REGION_AREA_FRAC = 0.20
REGION_DIM_FRAC = 0.40


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_yolo_label(path):
    """Return list of (raw_cls, cx, cy, bw, bh) validated."""
    out = []
    line_no = 0
    with open(path) as f:
        for line in f:
            line_no += 1
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"{path}:{line_no} expected 5 fields, got {len(parts)}")
            try:
                cls = round(float(parts[0]))
                vals = [float(v) for v in parts[1:5]]
            except ValueError:
                raise ValueError(f"{path}:{line_no} non-numeric field")
            if not all(0.0 <= v <= 1.0 for v in vals):
                raise ValueError(f"{path}:{line_no} normalized coord out of [0,1]: {vals}")
            out.append((cls, *vals))
    return out


def scale_bucket(area_px):
    """area-based bucket (COCO-ish, in original/input pixel space 640x640)."""
    if area_px < 32 * 32:
        return "small(<1024px²)"
    if area_px <= 96 * 96:
        return "medium(1024-9216px²)"
    return "large(>9216px²)"


def audit():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output dir (defaults to ./audit_out)")
    args = ap.parse_args()
    out_dir = args.out or "./audit_out"
    os.makedirs(out_dir, exist_ok=True)

    report = {"schema_version": "1.0", "experiment_id": "SKIN-E001",
              "task_id": "SAM3FT-001-E-AUDIT", "kind": "dataset_audit"}
    issues = []
    split_rows = []
    per_split_detail = {}
    all_hashes = defaultdict(list)  # sha256 -> [(split, file)]
    duplicate_cross_split = []
    region_candidates = defaultdict(list)
    neg_candidates = {}  # split -> count images with 0 boxes

    # ---- RAW independent counts ----
    raw_counts = {}
    raw_box_count = 0
    raw_label_files = 0
    for raw_s, coco_s in [("train", "train"), ("val", "valid"), ("test", "test")]:
        lbl_dir = os.path.join(RAW_ROOT, "labels", raw_s)
        img_dir = os.path.join(RAW_ROOT, "images", raw_s)
        n_imgs = len([f for f in os.listdir(img_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))])
        n_lbls = len(os.listdir(lbl_dir))
        per_cat = Counter()
        img_with_cat = Counter()
        total_boxes = 0
        n_empty = 0
        for fname in sorted(os.listdir(lbl_dir)):
            if not fname.endswith(".txt"):
                continue
            raw_label_files += 1
            boxes = parse_yolo_label(os.path.join(lbl_dir, fname))
            if not boxes:
                n_empty += 1
            cats = set()
            for cls, *_ in boxes:
                per_cat[COCO_TO_NAME[RAW_TO_COCO[cls]]] += 1
                cats.add(COCO_TO_NAME[RAW_TO_COCO[cls]])
                total_boxes += 1
            for c in cats:
                img_with_cat[c] += 1
        raw_box_count += total_boxes
        raw_counts[coco_s] = {"images_on_disk": n_imgs, "labels_on_disk": n_lbls,
                              "raw_boxes_total": total_boxes,
                              "raw_boxes_by_cat": dict(per_cat),
                              "raw_images_with_cat": dict(img_with_cat),
                              "raw_empty_label_images": n_empty}
    report["raw_yolo"] = raw_counts
    report["raw_total_boxes"] = raw_box_count

    # ---- COCO JSON validation ----
    coco_states = {}
    for split in ["train", "valid", "test"]:
        jp = os.path.join(COCO_ROOT, split, "_annotations.coco.json")
        try:
            with open(jp) as f:
                d = json.load(f)
        except Exception as e:
            issues.append({"code": "COCO_LOAD_FAIL", "split": split, "detail": str(e)})
            continue
        state = {"path": jp, "load": "ok"}
        # structure
        for key in ("images", "annotations", "categories"):
            if key not in d or not isinstance(d[key], list):
                issues.append({"code": "COCO_MISSING_KEY", "split": split, "key": key})
            else:
                state[key + "_n"] = len(d[key])
        state["cat_map"] = {c["id"]: c.get("name") for c in d.get("categories", [])}
        img_ids = set()
        ann_ids = set()
        cat_ids = {c["id"] for c in d.get("categories", [])}
        names = set(d.get("categories", []) and n for n in [])
        per_cat = Counter()
        img_with_cat = Counter()
        img_records = {}
        box_total = 0
        issues_bbox = []
        scale_stat = defaultdict(Counter)  # cat -> scale bucket -> count
        # per-image per-class box collection for scale stats
        img_boxes = defaultdict(list)  # iid -> list of (cat, bbox)
        for im in d.get("images", []):
            iid = im["id"]
            if iid in img_ids:
                issues.append({"code": "DUP_IMAGE_ID", "split": split, "id": iid})
            img_ids.add(iid)
            w, h = im["width"], im["height"]
            fn = im["file_name"]
            img_records[iid] = {"file_name": fn, "width": w, "height": h}
            # verify file exists in converted dir
            fp = os.path.join(COCO_ROOT, split, fn)
            if not os.path.exists(fp):
                issues.append({"code": "IMG_FILE_MISSING", "split": split, "file": fn})
        for a in d.get("annotations", []):
            aid = a.get("id")
            if aid in ann_ids:
                issues.append({"code": "DUP_ANN_ID", "split": split, "id": aid})
            ann_ids.add(aid)
            iid = a.get("image_id")
            if iid not in img_ids:
                issues.append({"code": "ANN_ORPHAN_IMAGE", "split": split,
                               "ann": aid, "image_id": iid})
                continue
            cid = a.get("category_id")
            if cid not in cat_ids:
                issues.append({"code": "ANN_BAD_CATEGORY", "split": split,
                               "ann": aid, "category_id": cid})
            cat = COCO_TO_NAME.get(cid, "?")
            per_cat[cat] += 1
            box_total += 1
            if a.get("iscrowd") != 0:
                issues.append({"code": "ANN_ISCROWD_NONZERO", "split": split,
                               "ann": aid, "iscrowd": a.get("iscrowd")})
            bbox = a.get("bbox")
            W, H = img_records[iid]["width"], img_records[iid]["height"]
            if not isinstance(bbox, list) or len(bbox) != 4:
                issues_bbox.append({"ann": aid, "code": "BBOX_MALFORMED", "bbox": bbox})
                continue
            x, y, bw, bh = bbox
            ok_num = all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf")
                         for v in bbox)
            if not ok_num:
                issues_bbox.append({"ann": aid, "code": "BBOX_NONFINITE", "bbox": bbox})
            if bw < 0 or bh < 0:
                issues_bbox.append({"ann": aid, "code": "BBOX_NEGATIVE_SIZE",
                                    "bbox": bbox, "w": bw, "h": bh})
            if x < 0 or y < 0 or x + bw > W + 1e-6 or y + bh > H + 1e-6:
                issues_bbox.append({"ann": aid, "code": "BBOX_OUT_OF_IMAGE",
                                    "bbox": bbox, "img": (W, H)})
            # area consistency (bbox is rounded to 2dp by converter; area is
            # computed from unrounded values -> allow a rounding tolerance)
            if a.get("area") is not None:
                a_computed = bw * bh
                if abs(a["area"] - a_computed) > max(1.0, 0.01 * a_computed):
                    issues_bbox.append({"ann": aid, "code": "AREA_MISMATCH",
                                        "area": a.get("area"), "computed": round(a_computed, 2)})
            # region-box screening (per-image, only currently counted once per image)
            img_area = W * H
            if img_area > 0:
                frac = (bw * bh) / img_area
                dimfrac = max(bw, bh) / min(W, H) if min(W, H) else 0
                if frac >= REGION_AREA_FRAC or dimfrac >= REGION_DIM_FRAC:
                    region_candidates[split].append({
                        "image_id": iid, "file": img_records[iid]["file_name"],
                        "ann": aid, "category": cat, "bbox": bbox,
                        "area_frac": round(frac, 4), "dim_frac": round(dimfrac, 4)})
            img_boxes[iid].append((cat, bbox))
        # per-image class presence + box-size scale statistics
        # scale buckets in model-input pixel space (input resolution 1008):
        # small < 32^2 area, medium 32^2..96^2, large > 96^2 (COCO-ish, area-based)
        for iid, boxes in img_boxes.items():
            cats_img = {c for c, _ in boxes}
            for c in cats_img:
                img_with_cat[c] += 1
            for c, bbox in boxes:
                scale_key = scale_bucket(bbox[2] * bbox[3])
                scale_stat[c][scale_key] += 1
        state["boxes_by_cat"] = dict(per_cat)
        state["images_with_cat"] = dict(img_with_cat)
        state["scale_by_cat"] = {c: dict(scale_stat[c]) for c in scale_stat}
        state["boxes_total"] = box_total
        state["bbox_issues"] = issues_bbox
        state["images_n"] = len(img_ids)
        neg_candidates[split] = len(img_ids) - len(set(
            a["image_id"] for a in d.get("annotations", [])))
        coco_states[split] = state
        report["coco_" + split] = state
        if issues_bbox:
            issues.append({"code": "BBOX_ISSUES_FOUND", "split": split,
                           "n": len(issues_bbox),
                           "sample": issues_bbox[:10]})

    # ---- hash all converted images independently, compare to manifest ----
    man = json.load(open(MANIFEST))
    man_files = {s: {f["file"]: f for f in man["files"].get(s, [])} for s in ["train", "valid", "test"]}
    hash_mismatch = []
    missing_in_manifest = []
    for split in ["train", "valid", "test"]:
        for fn in sorted(os.listdir(os.path.join(COCO_ROOT, split))):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            fp = os.path.join(COCO_ROOT, split, fn)
            h = sha256_file(fp)
            all_hashes[h].append((split, fn))
            mrec = man_files.get(split, {}).get(fn)
            if mrec is None:
                missing_in_manifest.append((split, fn))
            elif mrec.get("sha256") != h:
                hash_mismatch.append({"split": split, "file": fn,
                                      "manifest_hash": mrec.get("sha256"),
                                      "actual_hash": h})
    report["hash_manifest_mismatch"] = hash_mismatch
    report["files_missing_from_manifest"] = missing_in_manifest

    # exact duplicate content across splits
    for h, occ in all_hashes.items():
        splits = {o[0] for o in occ}
        if len(splits) > 1:
            duplicate_cross_split.append({"sha256": h, "occurrences": occ})
    report["exact_duplicates_across_splits"] = duplicate_cross_split
    report["unique_content_hashes"] = len(all_hashes)
    report["n_files_hashed"] = sum(len(v) for v in all_hashes.values())

    report["region_box_candidates_per_split"] = {k: v for k, v in region_candidates.items()}
    report["region_box_candidates_counts"] = {k: len(v) for k, v in region_candidates.items()}
    # images containing any region candidate
    region_img_counts = {s: len({r["image_id"] for r in v}) for s, v in region_candidates.items()}
    report["region_box_images_counts"] = region_img_counts
    report["annotated_negative_images_per_split"] = neg_candidates
    report["issues"] = issues

    # sanity: image row counts vs COCO images_n
    for split in ["train", "valid", "test"]:
        st = coco_states.get(split, {})
        want = {"train": 694, "valid": 98, "test": 99}[split]
        if st.get("images_n") != want:
            issues.append({"code": "SPLIT_SIZE_UNEXPECTED", "split": split,
                           "coco": st.get("images_n"), "expected": want,
                           "expected_source": "raw data.yaml/image dirs"})
    report["final_issues"] = issues

    with open(os.path.join(out_dir, "data_audit.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=str)

    # ---- markdown summary ----
    md = []
    md.append("# 数据集独立核查 (data_audit) — SAM3FT-001 / SKIN-E001")
    md.append("")
    md.append("核查方式：独立重读 raw YOLO labels + COCO JSON + 独立重算文件哈希，"
              "不直接采信转换脚本输出。")
    md.append("")
    md.append("## 1. Raw YOLO 独立统计（重读 labels/*.txt）")
    md.append("")
    md.append("| split | images(磁盘) | labels文件 | 框总数 | blackheads | pustules | whiteheads | 空label图片(应为0) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for s in ["train", "valid", "test"]:
        r = raw_counts[s]
        md.append(f"| {s} | {r['images_on_disk']} | {r['labels_on_disk']} | "
                  f"{r['raw_boxes_total']} | {r['raw_boxes_by_cat'].get('blackheads',0)} | "
                  f"{r['raw_boxes_by_cat'].get('pustules',0)} | "
                  f"{r['raw_boxes_by_cat'].get('whiteheads',0)} | {r['raw_empty_label_images']} |")
    md.append(f"\nRaw 框总数（三切割独立重读）= {raw_box_count}。")
    md.append("")
    md.append("## 2. COCO JSON 校验（train/valid/test）")
    md.append("")
    for s in ["train", "valid", "test"]:
        st = coco_states.get(s, {})
        if not st:
            continue
        md.append(f"### {s}: images={st.get('images_n')} annotations={st.get('annotations_n')} "
                  f"categories={st.get('categories_n')}")
        md.append(f"- category map: `{json.dumps(st.get('cat_map'))}`")
        md.append(f"- 框数 per class: `{json.dumps(st.get('boxes_by_cat'))}`")
        md.append(f"- 含类图片数: `{json.dumps(st.get('images_with_cat'))}`")
        md.append(f"- 目标尺度分层(框数, 面积): `{json.dumps(st.get('scale_by_cat'))}`")
        md.append(f"- bbox 问题数: {len(st.get('bbox_issues', []))}")
    md.append("")
    md.append("## 3. 哈希与 manifest 对比 + 跨划分重复内容（D03/D06）")
    md.append("")
    md.append(f"- 独立重算文件哈希数: {report['n_files_hashed']}, 唯一内容哈希: {report['unique_content_hashes']}")
    md.append(f"- manifest 哈希不匹配: {len(hash_mismatch)} 条"
              + (f"（示例: {hash_mismatch[:3]}）" if hash_mismatch else ""))
    md.append(f"- 不在 manifest 中的文件: {len(missing_in_manifest)} 条")
    md.append(f"- **跨划分精确重复内容（泄漏信号）: {len(duplicate_cross_split)} 组**")
    for dup in duplicate_cross_split:
        md.append(f"  - {dup['sha256'][:12]}… → {dup['occurrences']}")
    md.append("")
    md.append("## 4. 区域框筛查候选（D02，仅筛查非结论）")
    md.append("")
    md.append(f"筛查规则：box 面积 ≥ {REGION_AREA_FRAC:.0%} 图面积 或 "
              f"max(bw,bh) ≥ {REGION_DIM_FRAC:.0%} min(w,h)。用于发现区域框候选，"
              "粒度的最终确认需看图像内容。")
    md.append("")
    md.append("| split | 候选框数 | 涉及图片数 |")
    md.append("|---|---|---|")
    for s in ["train", "valid", "test"]:
        md.append(f"| {s} | {len(region_candidates.get(s, []))} | "
                  f"{region_img_counts.get(s, 0)} |")
    for s in ["train", "valid", "test"]:
        for r in region_candidates.get(s, []):
            md.append(f"- {s} 图{json.dumps(r)}")
    md.append("")
    md.append("## 5. 标注阴性（空标签）图片（D05 负例资格）")
    md.append("")
    for s in ["train", "valid", "test"]:
        md.append(f"- {s}: 无任何 annotation 的图片 = {neg_candidates.get(s, '?')} 张"
                  "（仅可作“无该类标注”，不等同确认阴性/正常皮肤）")
    md.append("")
    md.append("## 6. Issues 汇总")
    md.append("")
    if issues:
        for it in issues:
            md.append(f"- `{it['code']}` split={it.get('split','-')} detail={json.dumps(it, ensure_ascii=False)}")
    else:
        md.append("- 无 issues")
    md.append("")
    with open(os.path.join(out_dir, "data_audit.md"), "w") as f:
        f.write("\n".join(md))
    print("WROTE", out_dir)
    print(json.dumps({"raw_total_boxes": raw_box_count,
                      "cross_split_dups": len(duplicate_cross_split),
                      "region_counts": report["region_box_candidates_counts"],
                      "neg_per_split": neg_candidates,
                      "issues_n": len(issues),
                      "hash_mismatch": len(hash_mismatch)}, indent=1))


if __name__ == "__main__":
    audit()
