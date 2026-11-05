# E0 产物期望 Schema（评估方核对合约）

版本：`0.1.0` · 状态：`draft_contract`（供训练 Agent 对齐产物字段；评估方据此独立复算）

> 本合约是**评估方独立复算的输入约定**。训练 Agent 产物必须至少包含下方关键字段，
> 否则评估方无法进行哈希复算/交叉核查，相应检查记为 `not_run` 或 `failed`（视缺失程度）。
> 本合约不新增验收标准，仅把 EVALUATION.md D01–D06 落到可机检的字段。

## 0. 通用字段（每个产物）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "dataset_audit | quarantine_manifest | source_groups | split_manifest | coverage_stats",
  "producer_task_id": "SKIN-E001-E0-AUDIT",
  "generated_at": "ISO8601",
  "source_step": "E0",
  "data_version_ref": "指向绑定 raw_manifest_sha256 / 数据版本"
}
```

## 1. dataset_audit（D01、D05 主对象）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "dataset_audit",
  "class_map": {"0": "blackheads", "1": "pustules", "2": "whiteheads"},
  "images": [
    {
      "image_id": "稳定 ID",
      "path": "相对/绝对路径",
      "sha256": "64hex",
      "width": 1920,
      "height": 1080,
      "original_split": "train | val | test | unknown",
      "source_group_id": "g_xxx | unknown",
      "source_group_confidence": "high | medium | low | unknown",
      "person_id": "p_xxx | null",
      "label_completeness": "complete | partial | unknown",
      "confirmed_negative": false,
      "negative_basis": "string | null",     // 确认阴性的依据，如“用户核对/整图确认”
      "region_or_uncertain": false,           // 是否区域框/粒度不明（将隔离）
      "scene": "local_crop | full_face | unknown",
      "site": "nose | other | unknown",
      "boxes": [
        {"class_id": 0, "xmin": 0.12, "ymin": 0.1, "xmax": 0.14, "ymax": 0.11,
         "format": "yolo_norm | abs_px", "source": "original_label" }
      ]
    }
  ]
}
```

`label_completeness` 与 `confirmed_negative` 是独立复算 D05 的必要输入；缺失时
D05 记 `insufficient_evidence` 相关状态。

## 2. quarantine_manifest（D02 主对象）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "quarantine_manifest",
  "entries": [
    {
      "image_id": "稳定 ID（与 dataset_audit 一致）",
      "path": "原图路径（保留，只隔离）",
      "sha256": "64hex",
      "reason_code": "region_box | uncertain_granularity | corrupted | duplicate | other",
      "reason_detail": "human readable",
      "excluded_from": ["train", "val", "final_test"],  // 隔离范围
      "original_file_preserved": true
    }
  ]
}
```

D02 重点核对：隔离对象是**整图**（`image_id`），不是单个框；原文件保留；该图不在
任何划分集合内。

## 3. source_groups（D03 主对象）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "source_groups",
  "groups": [
    {
      "source_group_id": "g_001",
      "confidence": "high | medium | low | unknown",
      "basis": "同人物 | 同原图衍生(裁剪/旋转/增强) | 感知哈希候选 | 来源包目录 | 未知",
      "person_id": "p_001 | null",
      "member_image_ids": ["img_001", "img_002"],
      "note": "无法保证独立人物时说明"
    }
  ],
  "global_note": "人物信息不可得时的整体限制说明"
}
```

## 4. split_manifest（D03、D04、D06 主对象）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "split_manifest",
  "splits": {
    "train":      {"image_ids": ["..."], "source_group_ids": ["..."]},
    "val":        {"image_ids": ["..."], "source_group_ids": ["..."]},
    "final_test": {"image_ids": ["..."], "source_group_ids": ["..."]}
  },
  "use_original_source_split": false,   // 是否继承源仓库默认划分
  "split_basis_note": "划分依据（来源组/人物），不依据模型分数",
  "excluded_quarantined_ids": ["隔离图 ID 全量（应与 quarantine_manifest 一致）"]
}
```

D04 额外需要：`train_augmentation`（若有）标记为“只由 train 内生成”，以及伪标签
来源说明；E0 阶段通常无伪标签 → `not_applicable`。

## 5. coverage_stats（D06 主对象）

```jsonc
{
  "schema_version": "1.0",
  "artifact_id": "coverage_stats",
  "per_class":   {"blackheads": {"image_count": 0, "box_count": 0}, "pustules": {...}, "whiteheads": {...}},
  "per_split":   {"train": {"image_count": 0, "box_count": 0}, "val": {...}, "final_test": {...}},
  "per_source_group": {"g_001": {"image_count": 0, "box_count": 0}},
  "per_scale_bin":   {"small": {"image_count": 0, "box_count": 0}, "medium": {...}, "large": {...}},
  "per_site":        {"nose": {...}, "other": {...}, "unknown": {...}},
  "quarantined":     {"image_count": 0},
  "recalc_formula_ref": "stats 由 audit+split 的哪个脚本/字段派生",
  "completeness_unknown_images": 0,
  "confirmed_negative_images": 0
}
```

## 6. 对齐与缺口处理

- 训练 Agent 产物若缺失上述关键字段或字段命名不同，评估方先记录“合约偏差”，
  再判断能否基于现有字段完成对应复算；无法复算的检查记 `not_run` + 原因。
- 合约偏差本身不是验收失败，但会阻止对应 `passed` 结论。
