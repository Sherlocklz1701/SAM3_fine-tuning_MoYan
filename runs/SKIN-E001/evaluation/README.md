# E0 独立核对框架（评估 Agent）

实验：`SKIN-E001` · 阶段：`E0 数据审查独立核对` · 任务：`SKIN-E001-E0-REVIEW`
评估协议版本：`EVALUATION-0.1.0`（冻结副本：`../spec/EVALUATION-0.1.0.md`）

## 1. 目的与边界

本目录是**评估 Agent 的独立核对框架**，用于在训练 Agent 交付 E0 数据审查产物后，
逐项复算/交叉核查，给出 `D01–D06` 的检查状态与证据引用。评估 Agent 不修改训练 Agent
的代码或产物，不调低验收标准，未经真实数据核对不得宣布任何“通过”。

> **状态声明（本轮 scaffold）**：截至本框架建立时，原始数据包尚未上传、训练 Agent 的
> E0 产物尚未交付（`round-freeze.json` 中 `raw_dataset = PENDING_USER_UPLOAD_TO_4090`）。
> 因此本目录仅提供**复算/核对脚本骨架与检查合约**；所有检查当前实际状态为
> `not_run`（原因：`ARTIFACT_NOT_AVAILABLE`），**不**对任何数据产物先行宣告结论。

## 2. 检查 ID 与执行映射（EVALUATION.md 6.1）

| 检查 ID | 核对对象 | 独立复算思路（本框架实现） |
|---|---|---|
| D01 | `dataset_audit` | 逐图/逐框重校验：哈希复算（数据根可达时）、尺寸>0、类别映射、坐标有限数值与合法范围（xmin<xmax、ymin<ymax、不越界、无 NaN/Inf）、记录实际类别映射 |
| D02 | `quarantine_manifest` | 隔离清单完整性：每条清单项有原因与原始文件保留标记；隔离为整图排除，非“只删框保留图”；隔离图**不在**任何划分（train/val/final_test）中 |
| D03 | `source_groups` × `split_manifest` | 来源组不跨集合：高/中可信组内所有图只能落在一个划分桶；低/未知可信组必须如实记录且不把“无法保证人物独立”写成独立；人员级独立性未证实则保留限制 |
| D04 | `split_manifest` | 训练增强与伪标签来源：train 不得混入 val/final_test 来源图；增强/生成样本不得进入独立验收真值；E0 阶段无增强/伪标签时记 `not_applicable`，但先验满 train 与 val/final_test 不相交 |
| D05 | `dataset_audit`（完整性字段） | 标注完整性与负例资格：逐图区分 complete/partial/unknown 与确认阴性；空标签不得自动视为正常皮肤；确认阴性须有明确范围依据 |
| D06 | `coverage_stats` + 冻结清单 | 覆盖统计复现：从 `dataset_audit`+`split_manifest` 独立重算各类/各划分/各来源组图片与框数，与 `coverage_stats` 逐项比对；对全部清单与统计文件复算 SHA-256 并固定 |

## 3. 目录结构

```text
runs/SKIN-E001/evaluation/
  README.md                  # 本文件
  expected_schemas/
    CONTRACT.md              # 期望产物 schemas（评估方与训练方对齐的合约）
    samples/                 # (可选) 极小合成样例，用于在数据到达前自测脚本
  scripts/
    common.py                # 公共工具：哈希、JSON 加载、占位检测、状态词汇
    e0_review.py             # 主控：对每项产物执行对应检查，输出逐项结果与证据 JSON
  checks/                    # 每次核对运行的输出证据目录（不覆盖，按时间戳分目录）
    README.md
```

## 4. 运行方式

```bash
# 数据根（原始/清洗图片文件）可达时传入，用于哈希复算；不可达时该项自动 not_run
python3 scripts/e0_review.py \
  --artifacts-dir ../data \
  --data-root <原始数据根(可选)> \
  --output-dir checks/<run-tag> \
  --class-map '{"0":"blackheads","1":"pustules","2":"whiteheads"}'
```

运行产物：`checks/<run-tag>/review_report.json`（逐项状态+证据）+ 每项独立 JSON。
脚本只使用 Python 标准库，保证可复现。

## 5. 状态词汇与不做的事

- 允许状态：`passed` / `failed` / `not_run` / `not_applicable`。
- `not_run`：产物缺失、数据根不可达、检查尚未执行——**不算通过**。
- `not_applicable`：当前阶段确实无适用对象（如 E0 无伪标签）——同样**不算通过**。
- 产品数值门槛未冻结（见 EVALUATION.md 第 5 节）时，相关结论一律不写 `passed`，
  产品状态为 `not_ready`；`mask_quality_status`、`target_domain_status` 等保持
  `not_assessed / insufficient_evidence`。
- 只有真实产物存在且独立复算一致时才给 `passed`，且每个 `passed` 都附证据引用。
