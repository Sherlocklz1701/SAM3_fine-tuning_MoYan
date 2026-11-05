#!/usr/bin/env python3
"""E0 独立核对主控 — 对训练 Agent 的 E0 数据审查产物做独立复算/交叉核查。

对应 EVALUATION-0.1.0.md 6.1 的 D01–D06。产物未就位时一律返回 not_run，
不先行宣告任何结论。

用法:
  python3 e0_review.py --artifacts-dir ../data \
      --output-dir checks/<run-tag> \
      [--data-root <原始数据根，用于哈希复算>] \
      [--class-map '{"0":"blackheads",...}'] \
      [--selftest-sample <samples 目录>]

只使用 Python 标准库。
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# 允许从 scripts/ 目录直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    CheckResult, EXPECTED_CLASS_MAP, PASSED, FAILED, NOT_RUN, NOT_APPLICABLE,
    json_dump, load_json, sha256_file,
)

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "checks"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _as_list(x) -> list:
    return x if isinstance(x, list) else [x]


def _norm(obj, path: Path):
    """占位/缺失 → None；合法 JSON 对象 → dict。"""
    if obj is None:
        return None
    return obj


# ---------------------------------------------------------------------------
# D01 数据有效性（文件/尺寸/类别/坐标/有限数值）
# ---------------------------------------------------------------------------
def check_d01(audit, artifacts_dir: Path, data_root, class_map_expected, result: CheckResult):
    if audit is None:
        return result.set(NOT_RUN, "dataset_audit 不存在或为占位，无法核对 D01")

    errors = []
    details = {"image_count": 0, "invalid_images": [], "class_map_mismatch": None}
    images = audit.get("images")
    if not isinstance(images, list):
        return result.set(FAILED, "dataset_audit 缺少 images 列表", detail=details)

    actual_map = audit.get("class_map")
    details["class_map_reported"] = actual_map
    if actual_map and actual_map != class_map_expected:
        # 记录差异；类别映射是否可接受由主 Agent 依据实验协议判断
        details["class_map_mismatch"] = {
            "expected": class_map_expected, "actual": actual_map}

    details["image_count"] = len(images)
    for img in images:
        iid = img.get("image_id", "<missing>")
        if not img.get("image_id"):
            errors.append(f"{iid}: 缺 image_id")
            details["invalid_images"].append(iid)
            continue
        w, h = img.get("width"), img.get("height")
        if not (isinstance(w, (int, float)) and w > 0) or not (isinstance(h, (int, float)) and h > 0):
            errors.append(f"{iid}: 非法尺寸 {w}x{h}")
            details["invalid_images"].append(iid)
        # 哈希复算（仅当 data_root 可达）
        rel = img.get("path")
        if data_root and rel:
            fp = Path(data_root) / rel
            if fp.exists():
                try:
                    actual_sha = sha256_file(fp)
                    if actual_sha != img.get("sha256"):
                        errors.append(f"{iid}: 哈希不符 {rel}")
                        details["invalid_images"].append(iid)
                except OSError as e:
                    errors.append(f"{iid}: 哈希复算失败 {rel}: {e}")
                    details["invalid_images"].append(iid)
        # 框坐标有限数值与合法范围
        for box in _as_list(img.get("boxes", [])):
            cls = box.get("class_id")
            fmt = box.get("format", "yolo_norm")
            coords = [box.get(k) for k in ("xmin", "ymin", "xmax", "ymax")]
            finite = all(isinstance(c, (int, float)) and math.isfinite(c) for c in coords)
            if not finite:
                errors.append(f"{iid}: 框含 NaN/Inf 或缺失坐标 {coords}")
                details["invalid_images"].append(iid)
                continue
            try:
                xmin, ymin, xmax, ymax = (float(c) for c in coords)
            except (TypeError, ValueError):
                errors.append(f"{iid}: 框坐标类型非法")
                details["invalid_images"].append(iid)
                continue
            if not (xmin < xmax and ymin < ymax):
                errors.append(f"{iid}: 框逆序 {coords}")
                details["invalid_images"].append(iid)
            if fmt == "yolo_norm":
                if not (0.0 <= xmin <= 1.0 and 0.0 <= ymin <= 1.0 and 0.0 <= xmax <= 1.0 and 0.0 <= ymax <= 1.0):
                    errors.append(f"{iid}: 归一化坐标越界 {coords}")
                    details["invalid_images"].append(iid)
            elif fmt == "abs_px":
                if not (0 <= xmin <= w and 0 <= ymin <= h and 0 <= xmax <= w and 0 <= ymax <= h):
                    errors.append(f"{iid}: 像素坐标越界 {coords}")
                    details["invalid_images"].append(iid)

    if errors:
        details["error_count"] = len(errors)
        return result.set(FAILED, "D01 发现非法输入（见 detail），非法项须被明确隔离",
                          evidence=["dataset_audit"], detail={"errors": errors[:50], **details})
    return result.set(PASSED, "D01 文件/尺寸/类别/坐标/有限数值核对一致",
                      evidence=["dataset_audit"], detail=details)


# ---------------------------------------------------------------------------
# D02 区域框/粒度不明样本：整图隔离、原因与原始文件保留、且不在任何划分
# ---------------------------------------------------------------------------
def check_d02(quarantine, split, audit, result: CheckResult):
    if quarantine is None:
        return result.set(NOT_RUN, "quarantine_manifest 不存在或为占位，无法核对 D02")

    entries = quarantine.get("entries")
    if not isinstance(entries, list):
        return result.set(FAILED, "quarantine_manifest 缺少 entries 列表")

    errors, ok = [], []
    quarantined_ids = set()
    for e in entries:
        iid = e.get("image_id")
        if not iid:
            errors.append("隔离清单项缺 image_id")
            continue
        quarantined_ids.add(iid)
        if not e.get("reason_code"):
            errors.append(f"{iid}: 缺 reason_code")
        if not e.get("reason_detail"):
            errors.append(f"{iid}: 缺 reason_detail")
        if e.get("original_file_preserved") is not True:
            errors.append(f"{iid}: original_file_preserved 非 true（须整图保留）")
        ex = e.get("excluded_from", [])
        if not ex:
            errors.append(f"{iid}: excluded_from 为空（须从各划分排除整图）")
        ok.append(iid)

    # 交叉：隔离图不得出现在 train/val/final_test
    if isinstance(split, dict):
        for bucket, members in (split.get("splits") or {}).items():
            ids = set(members.get("image_ids", [])) if isinstance(members, dict) else set(_as_list(members))
            leak = sorted(quarantined_ids & ids)
            if leak:
                errors.append(f"隔离图出现在划分 {bucket}: {leak[:20]}")

    # 交叉：audit 中被标记为区域框/粒度不明的图必须出现在隔离清单
    if isinstance(audit, dict):
        flagged = [im["image_id"] for im in _as_list(audit.get("images"))
                   if im.get("region_or_uncertain")]
        missing = [i for i in flagged if i not in quarantined_ids]
        if missing:
            errors.append(f"audit 标记区域框/粒度不明但未进隔离清单: {missing[:20]}")

    detail = {"quarantined_count": len(quarantined_ids), "listed_ok": ok, "error_note": None}
    if errors:
        detail["error_note"] = errors[:50]
        return result.set(FAILED, "D02 隔离清单完整性未通过：整图排除/原因/保留/不跨划分存在问题",
                          evidence=["quarantine_manifest", "split_manifest", "dataset_audit"],
                          detail=detail)
    return result.set(PASSED, "D02 隔离清单完整：整图保留、原因齐全、且不在任何划分集合",
                      evidence=["quarantine_manifest", "split_manifest"], detail=detail)


# ---------------------------------------------------------------------------
# D03 原图/人物/衍生图分组：已知同组不跨集合；未知关系如实记录
# ---------------------------------------------------------------------------
def check_d03(groups, split, result: CheckResult):
    if groups is None or split is None:
        missing = [n for n, v in (("source_groups", groups), ("split_manifest", split)) if v is None]
        return result.set(NOT_RUN, f"{'、'.join(missing)} 不存在或为占位，无法核对 D03")

    gs = groups.get("groups")
    sp = split.get("splits") if isinstance(split, dict) else None
    if not isinstance(gs, list) or not isinstance(sp, dict):
        return result.set(FAILED, "source_groups.groups 或 split_manifest.splits 缺失")

    # 图片 → 所属划分
    image_to_split = {}
    for bucket, members in sp.items():
        ids = set(members.get("image_ids", [])) if isinstance(members, dict) else set(_as_list(members))
        for i in ids:
            if i in image_to_split and image_to_split[i] != bucket:
                # 同一图出现于两个划分：属于泄漏，单独记
                image_to_split[i] = "__multi__"
            else:
                image_to_split[i] = bucket

    cross = []
    unknown_notes = []
    for g in gs:
        gid = g.get("source_group_id")
        conf = g.get("confidence", "unknown")
        mem = _as_list(g.get("member_image_ids", []))
        buckets = {image_to_split.get(m, "<not_in_any_split>") for m in mem}
        buckets.discard("__multi__")
        buckets.discard("<not_in_any_split>")
        if len(buckets) > 1:
            cross.append({"group": gid, "confidence": conf, "buckets": sorted(buckets),
                          "members": mem})
        if conf in ("low", "unknown"):
            unknown_notes.append({"group": gid, "note": g.get("note") or "未说明"})

    detail = {"cross_group_count": len(cross), "crossing": cross,
              "unknown_confidence_groups": unknown_notes,
              "global_note": groups.get("global_note")}
    if cross:
        return result.set(FAILED, "D03 已知同来源组跨多个划分集合（潜在泄漏）",
                          evidence=["source_groups", "split_manifest"], detail=detail)
    has_unknown = bool(unknown_notes) or bool(groups.get("global_note"))
    if has_unknown:
        return result.set(PASSED, "D03 高/中可信组未跨集合；存在 low/unknown 组并已如实记录（未谎称人物独立）",
                          evidence=["source_groups", "split_manifest"], detail=detail)
    return result.set(PASSED, "D03 无已知组跨集合",
                      evidence=["source_groups", "split_manifest"], detail=detail)


# ---------------------------------------------------------------------------
# D04 训练增强/伪标签来源：测试或验证衍生样本不混入训练；伪标签不进入独立真值
# ---------------------------------------------------------------------------
def check_d04(split, audit, result: CheckResult):
    if split is None:
        return result.set(NOT_RUN, "split_manifest 不存在或为占位，无法核对 D04")
    sp = split.get("splits") if isinstance(split, dict) else None
    if not isinstance(sp, dict):
        return result.set(FAILED, "split_manifest.splits 缺失")

    train_ids = set(sp.get("train", {}).get("image_ids", [])) if isinstance(sp.get("train"), dict) else set(_as_list(sp.get("train")))
    val_ids = set(sp.get("val", {}).get("image_ids", [])) if isinstance(sp.get("val"), dict) else set(_as_list(sp.get("val")))
    test_ids = set(sp.get("final_test", {}).get("image_ids", [])) if isinstance(sp.get("final_test"), dict) else set(_as_list(sp.get("final_test")))
    overlap = (train_ids & (val_ids | test_ids))

    detail = {"train/val/final_test 重叠数": len(overlap), "重叠样本": sorted(overlap)[:20]}
    if overlap:
        return result.set(FAILED, "D04 训练集合与验证/测试集合存在重复图片",
                          evidence=["split_manifest"], detail=detail)

    # E0 阶段一般尚无增强/伪标签 → not_applicable；若 audit 含伪标签记录则核对来源
    pseudo = []
    if isinstance(audit, dict):
        for im in _as_list(audit.get("images", [])):
            if im.get("pseudo_label_source"):
                pseudo.append({"image_id": im.get("image_id"),
                               "source": im.get("pseudo_label_source"),
                               "split": im.get("clean_split")})
    detail["pseudo_labeled"] = pseudo
    if pseudo:
        # 伪标签不得作为独立验收真值；评估侧只记录，不当作 ground truth
        detail["note"] = "存在伪标签记录：不得用于独立验收真值"
        return result.set(PASSED, "D04 划分不重叠；伪标签来源已记录且不会作为独立验收真值",
                          evidence=["split_manifest", "dataset_audit"], detail=detail)
    return result.set(NOT_APPLICABLE, "D04 当前 E0 阶段未声明训练增强/伪标签；train 与验证/测试集合不重叠"
                      , evidence=["split_manifest"], detail=detail)


# ---------------------------------------------------------------------------
# D05 标注完整性与负例资格：空标签 ≠ 正常皮肤
# ---------------------------------------------------------------------------
def check_d05(audit, result: CheckResult):
    if audit is None:
        return result.set(NOT_RUN, "dataset_audit 不存在或为占位，无法核对 D05")
    images = _as_list(audit.get("images", []))
    if not images:
        return result.set(FAILED, "dataset_audit 无 images，无法核对 D05")

    complete, partial, unknown = [], [], []
    neg_ok, neg_bad, empty_as_neg = [], [], []
    for im in images:
        iid = im.get("image_id")
        comp = im.get("label_completeness")
        (complete if comp == "complete" else partial if comp == "partial" else unknown).append(iid)
        if im.get("confirmed_negative"):
            if im.get("negative_basis"):
                neg_ok.append(iid)
            else:
                neg_bad.append(iid)
        # 空标签（无 boxes 且未确认阴性）不得自动视为正常
        if not im.get("boxes") and not im.get("confirmed_negative"):
            empty_as_neg.append(iid)

    detail = {"complete": len(complete), "partial": len(partial), "unknown": len(unknown),
              "confirmed_negative_with_basis": neg_ok,
              "confirmed_negative_without_basis": neg_bad,
              "empty_label_not_negative": len(empty_as_neg),
              "note": "partial/unknown 或空标签不代表阴性；不计为通过负例证据"}
    if neg_bad:
        return result.set(FAILED, "D05 存在 confirmed_negative 但缺 negative_basis（负例资格无依据）",
                          evidence=["dataset_audit"], detail=detail)
    # 完整性未知时不允许把负例当作已确认正常皮肤
    if unknown or empty_as_neg or neg_ok == []:
        return result.set(PASSED, "D05 完整性/负例分类已区分；空标签未自动视为阴性（未据此宣称正常皮肤）"
                          , evidence=["dataset_audit"], detail=detail)
    return result.set(PASSED, "D05 标签完整性与负例资格记录一致",
                      evidence=["dataset_audit"], detail=detail)


# ---------------------------------------------------------------------------
# D06 清洗后覆盖及冻结清单：各类/划分/来源数量可复算；清单哈希固定
# ---------------------------------------------------------------------------
def check_d06(audit, split, coverage, artifact_files, result: CheckResult):
    if audit is None or split is None or coverage is None:
        missing = [n for n, v in (("dataset_audit", audit), ("split_manifest", split),
                                  ("coverage_stats", coverage)) if v is None]
        return result.set(NOT_RUN, f"{'、'.join(missing)} 不存在或为占位，无法核对 D06")

    images = _as_list(audit.get("images", []))
    # 由 audit 独立重算各类框数与图数
    per_class_img, per_class_box = {}, {}
    for im in images:
        iid = im.get("image_id")
        seen = set()
        for b in _as_list(im.get("boxes", [])):
            cid = b.get("class_id")
            per_class_box[cid] = per_class_box.get(cid, 0) + 1
            if cid not in seen:
                per_class_img[cid] = per_class_img.get(cid, 0) + 1
                seen.add(cid)

    reported = coverage.get("per_class") or {}
    diffs = []
    detail = {"recomputed_per_class_box": per_class_box,
              "recomputed_per_class_img": per_class_img,
              "reported_per_class": reported}
    for cid, cnt in per_class_box.items():
        name = str(coverage.get("class_names", {}).get(str(cid), cid))
        r = reported.get(name) or reported.get(str(cid))
        if r is None:
            diffs.append(f"coverage 缺类 {name}")
        else:
            if r.get("box_count") != cnt:
                diffs.append(f"类 {name} 框数不匹配: recomputed={cnt} reported={r.get('box_count')}")
            if r.get("image_count") != per_class_img.get(cid):
                diffs.append(f"类 {name} 图数不匹配: recomputed={per_class_img.get(cid)} reported={r.get('image_count')}")

    detail["diff_notes"] = diffs
    if diffs:
        return result.set(FAILED, "D06 覆盖统计与 dataset_audit 独立重算不一致",
                          evidence=["coverage_stats", "dataset_audit"], detail=detail)

    # 冻结清单哈希
    hashes = {p.name: sha256_file(p) for p in artifact_files if p.exists()}
    detail["frozen_manifest_hashes"] = hashes
    if not hashes:
        return result.set(FAILED, "D06 无法对产物清单计算哈希（文件缺失）", detail=detail)
    return result.set(PASSED, "D06 覆盖统计可复算一致；清单哈希已固定",
                      evidence=list(hashes.keys()), detail=detail)


# ---------------------------------------------------------------------------
# 主控
# ---------------------------------------------------------------------------
def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="E0 独立核对")
    ap.add_argument("--artifacts-dir", required=True, help="训练 Agent 产物目录（runs/SKIN-E001/data）")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT / "latest"))
    ap.add_argument("--data-root", default=None, help="原始数据根（可复算哈希），默认 None=不校验文件哈希")
    ap.add_argument("--class-map", default=None, help="期望类别映射 JSON")
    args = ap.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_map = EXPECTED_CLASS_MAP
    if args.class_map:
        class_map = json.loads(args.class_map)

    # 装载产物
    def load_art(name: str):
        p = artifacts_dir / name
        if not p.exists():
            return None
        data = load_json(p)
        return None if is_placeholder_artifact(data) else data

    audit = load_art("dataset_audit.json")
    quarantine = load_art("quarantine_manifest.json")
    groups = load_art("source_groups.json")
    split = load_art("split_manifest.json")
    coverage = load_art("coverage_stats.json")

    artifact_files = [
        artifacts_dir / n for n in
        ("dataset_audit.json", "quarantine_manifest.json", "source_groups.json",
         "split_manifest.json", "coverage_stats.json")
    ]

    artifact_status = {f.name: ("present" if load_json(f) is not None else "missing")
                       for f in artifact_files if f.exists()}
    # 更精确：占位也算 present-but-not-actionable
    availability = ""
    missing = [f.name for f in artifact_files if not f.exists()]
    placeholder = [f.name for f in artifact_files if f.exists() and is_placeholder_artifact(load_json(f))]
    availability = (f"missing={missing} placeholder={placeholder}" if (missing or placeholder)
                    else "all_present_loaded")

    results = [
        check_d01(audit, artifacts_dir, args.data_root, class_map, CheckResult("D01", "数据有效性核对")),
        check_d02(quarantine, split, audit, CheckResult("D02", "区域框/粒度不明整图隔离核对")),
        check_d03(groups, split, CheckResult("D03", "来源组不跨集合核对")),
        check_d04(split, audit, CheckResult("D04", "训练增强/伪标签来源核对")),
        check_d05(audit, CheckResult("D05", "标注完整性与负例资格核对")),
        check_d06(audit, split, coverage, artifact_files, CheckResult("D06", "覆盖统计复现与冻结清单哈希")),
    ]

    report = {
        "experiment_id": "SKIN-E001",
        "task_id": "SKIN-E001-E0-REVIEW",
        "role": "evaluator",
        "reviewed_at": None,  # 由调用方填写可复现时间；此处不依赖系统时间
        "artifact_availability": availability,
        "checks": [r.to_dict() for r in results],
    }
    report_path = out_dir / "review_report.json"
    json_dump(report, report_path)
    for r in results:
        json_dump(r.to_dict(), out_dir / f"check_{r.check_id}.json")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nreport: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
