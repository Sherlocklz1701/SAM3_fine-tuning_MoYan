#!/usr/bin/env python3
"""Assemble base-vs-finetuned comparison for SAM3FT-001.

Reads, for each run (base/valid, ft/valid, and optionally held-out test):
  - the independent per-class/threshold JSON from eval_metrics.py
  - the official pipeline val_stats.json (CocoEvaluatorOffline output)
and writes a markdown comparison + a compact JSON into the evaluation dir.

Usage:
  python summarize_eval.py --out <dir> [--label base --json <file> --valstats <file>] ...
"""
import argparse
import json
import os

CLASSES = {1: "blackheads", 2: "pustules", 3: "whiteheads"}


def load(path):
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def summarize_run(label, j, v):
    d = {"label": label}
    if j:
        d["official_coco"] = j.get("coco_official_per_class", {})
        d["display"] = j.get("display_metrics", {})
        d["n_pred_boxes"] = j.get("n_pred_boxes")
        d["n_gt_boxes"] = j.get("n_gt_boxes")
    if v:
        # official val_stats.json -> dict of Meter keys
        d["val_stats"] = {k: val for k, val in v.items()}
    return d


def valstats_summary(v):
    """Extract the official offline-COCO metrics from val_stats.json."""
    if not v:
        return {}
    out = {}
    for k, val in v.items():
        if "coco_eval_bbox" in str(k):
            out[str(k).split("/")[-1]] = val
    return out


def fmt(x, nd=4):
    if x is None:
        return "null"
    return f"{x:.{nd}f}"


def render(runs):
    lines = []
    lines.append("# SAM3FT-001 评估汇总（base vs 微调）")
    lines.append("")
    lines.append("> 匹配规则：EVALUATION.md §3.1（同图同类一对一，IoU≥0.50，分数降序，"
                 "稳定候选 ID 决胜，score >= 阈值计入）。官方 AP/AP50/AP75/AR@100 用锁定版 "
                 "pycocotools。所有指标为 `reference_annotation_metrics`（相对现有标注）。")
    lines.append("")

    # Official COCO table per run
    lines.append("## 1. 官方 COCO 指标（bbox，来自各 run）")
    lines.append("")
    lines.append("| run | AP | AP50 | AP75 | AR@100 |")
    lines.append("|---|---|---|---|---|")
    for r in runs:
        o = r.get("official_coco", {}).get("overall", {})
        lines.append(f"| {r['label']} | {fmt(o.get('AP'))} | {fmt(o.get('AP50'))} | "
                     f"{fmt(o.get('AP75'))} | {fmt(o.get('AR100'))} |")
    lines.append("")

    # Per-class official COCO
    lines.append("## 2. 每类官方 COCO 指标（bbox）")
    lines.append("")
    lines.append("| class | run | AP | AP50 | AP75 | AR@100 |")
    lines.append("|---|---|---|---|---|---|")
    for r in runs:
        o = r.get("official_coco", {})
        for cid in [1, 2, 3]:
            c = o.get(str(cid), {})
            if not c:
                continue
            lines.append(f"| {CLASSES.get(cid)} | {r['label']} | {fmt(c.get('AP'))} | "
                         f"{fmt(c.get('AP50'))} | {fmt(c.get('AP75'))} | {fmt(c.get('AR100'))} |")
    lines.append("")

    # Per-class display threshold 0.5 (primary blackhead focus)
    lines.append("## 3. 展示阈值 0.50 处每类 P/R / 误检（reference_annotation）")
    lines.append("")
    lines.append("| class | run | TP | FP | FN | Precision | Recall | 每图FP均值 | FP图数 | 阴性候选图FP率(ref) | 阴性候选图数 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        dm = r.get("display", {})
        for cid in [1, 2, 3]:
            c = dm.get(str(cid), {})
            t = c.get("thr_0.5")
            if not t:
                continue
            lines.append(f"| {CLASSES.get(cid)} | {r['label']} | {t.get('tp')} | {t.get('fp')} | "
                         f"{t.get('fn')} | {fmt(t.get('precision'))} | {fmt(t.get('recall'))} | "
                         f"{fmt(t.get('per_image_fp_mean'))} | {t.get('fp_images')} | "
                         f"{fmt(t.get('neg_img_fp_rate_reference')) if t.get('neg_img_n_reference',0)>0 else 'n/a'}"
                         f" | {t.get('neg_img_n_reference')} |")
    lines.append("")

    # Threshold sweep for blackheads (focus class)
    lines.append("## 4. blackheads 阈值扫描（valid，reference_annotation）")
    lines.append("")
    lines.append("| run | thr | Precision | Recall | 每图FP均值 | FP图数 | 阴性候选图FP率(ref) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in runs:
        b = r.get("display", {}).get("1", {})
        if not b:
            continue
        for key in sorted([k for k in b if k.startswith("thr_")]):
            t = b[key]
            thr = key.replace("thr_", "")
            neg = t.get('neg_img_fp_rate_reference')
            lines.append(f"| {r['label']} | {thr} | {fmt(t.get('precision'))} | "
                         f"{fmt(t.get('recall'))} | {fmt(t.get('per_image_fp_mean'))} | "
                         f"{t.get('fp_images')} | {fmt(neg) if t.get('neg_img_n_reference',0)>0 else 'n/a'} |")
    lines.append("")

    # Scale stratification per class on blackheads
    lines.append("## 5. blackheads 尺度分层（valid，recall@IoU0.5，无阈值）")
    lines.append("")
    lines.append("| run | scale | GT数 | matched | unmatched | recall |")
    lines.append("|---|---|---|---|---|---|")
    for r in runs:
        b = r.get("display", {}).get("1", {})
        sc = b.get("scale_stratified", {})
        for sname, sv in sc.items():
            lines.append(f"| {r['label']} | {sname} | {sv.get('n_gt')} | {sv.get('matched')} | "
                         f"{sv.get('unmatched')} | {fmt(sv.get('recall_at_iou50'))} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output dir")
    ap.add_argument("--run", action="append", nargs=3, metavar=("LABEL", "JSON", "VALSTATS"),
                    help="repeatable: label, eval_metrics.json path, val_stats.json path ('' if none)")
    args = ap.parse_args()

    runs = []
    for label, jp, vp in args.run:
        j = load(jp)
        v = load(vp)
        # flatten val_stats if it is a dict of Scalars etc.
        if v:
            vflat = {}
            for k, val in v.items():
                if isinstance(val, dict) and len(val) == 1:
                    vflat[k] = list(val.values())[0]
                else:
                    vflat[k] = val
            v = vflat
        runs.append(summarize_run(label, j, v))

    os.makedirs(args.out, exist_ok=True)
    md = render(runs)
    with open(os.path.join(args.out, "comparison_report.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.out, "comparison_report.json"), "w") as f:
        json.dump({"runs": runs}, f, indent=1, ensure_ascii=False, default=str)
    print(md)


if __name__ == "__main__":
    main()
