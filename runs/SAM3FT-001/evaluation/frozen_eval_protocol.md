# SAM3FT-001 评估协议冻结快照（frozen_eval_protocol）

日期：2026-11-05（UTC，训练期间冻结；评估开始前不修改）
作者：evaluator（task-2）
实验：SKIN-E001 / 本轮 SAM3FT-001（官方 SAM3 原生微调 vs base zero-shot）

> 本文件在评估执行前冻结。评估期间不得一边看结果一边改评分规则。
> EVALUATION.md 0.1.0 为评分规则唯一维护位置。

## 1. 数据与划分（冻结）

| 项 | 值 |
|---|---|
| raw data | `/root/datasets/mun-trung-ca-iv8iyolov8-33ecda98`（data.yaml hash `e4993abf...ddcbe6`） |
| 类映射 | raw 0/1/2 → COCO id 1/2/3 = blackheads/pustules/whiteheads（转换脚本 CAT_MAP，与 data.yaml 一致） |
| COCO 转换输出 | `/root/data/sam3_vl/mun-trung-ca/{train,valid,test}/` |
| COCO json hashes | train `ce2d8243...a3b422`；valid `efa8d99b...c1505668`；test `47003fe2...c1a2bc` |
| manifest | `/root/data/sam3_vl/manifest.json` hash `246b72af...cd11c9b8` |
| 独立审批结果 | 见 `data_audit.md/json`；0 结构问题、0 哈希失配、0 跨划分精确重复、无空标签图 |

实际规模（独立重读 raw labels）：
- train 694 图 / 5821 框（blackheads 2548, pustules 1644, whiteheads 1629）
- valid 98 图 / 666 框（blackheads 83, pustules 222, whiteheads 361）
- test  99 图 / 832 框（blackheads 325, pustules 274, whiteheads 233）
- raw 总数 7319 框（与平台页面一致）

区域框筛查候选：仅 train 22 条（valid/test 0 条）。筛查规则见 data_audit.md；
仅作筛查，逐条确认需看图像内容。valid/test 无候选，不影响评估划分。

负例资格：valid/test/train 均无空标签图；所有图都有至少一个 annotation。
因此本数据上没有“确认无目标的阴性图”可作为真实阴性验证集；
`neg_img_*_reference` 指标（无该类 GT 的图上的 FP）仅是参考标注口径，
**不等同确认正常皮肤误报**（EVALUATION.md §2.2 / M05）。产品级阴性误报
需额外确认阴性样本（当前数据不足）。

## 2. 评估运行点（冻结）

| 运行 | 配置 | 数据 | 权重 | log_dir |
|---|---|---|---|---|
| base-valid | `mun_trung_ca_eval_val.yaml` | valid/ | `/root/models/sam3/sam3.pt`（base, hash `9999e234...cf8c9e`） | `/root/runs/sam3ft-muntrungca-eval/valid` |
| ft-valid | 同 config（CLI 覆写 checkpoint_path） | valid/ | 微调 `checkpoints/checkpoint.pt` | `/root/runs/sam3ft-muntrungca-eval/valid`（或按 run 分开子目录） |
| test（held-out） | `mun_trung_ca_eval_test.yaml` | test/ | base 与 ft 各一次（仅最终判断用） | `/root/runs/sam3ft-muntrungca-eval/test` |

配置 hashes（remote）：
- `mun_trung_ca_eval_val.yaml` `bbc2031b...1fc08`
- `mun_trung_ca_eval_test.yaml` `a6e0c2ed...30867`
- 训练配置 `mun_trung_ca.yaml` `2c8a315b...6d8b`（评估侧不改）
- BPE `924691ac...d6804a`；sam3.pt `9999e234...cf8c9e`

trainer.mode = val；模型 `build_sam3_image_model`；`enable_segmentation: False`
（纯框估计）；`original_box_postprocessor`（use_original_ids, use_original_sizes_box,
use_presence=True, max_dets=-1 → dumper maxdets=100）。输入 1008×1008（val_transforms）。

## 3. 匹配与指标规则（冻结，EVALUATION.md §3.1）

- 同图同类、一对一匹配；IoU ≥ 0.50 记为定位匹配。
- 按预测分数降序匹配尚未使用的最佳 IoU GT；分数相同按稳定候选 ID。
- 错误类别不算正确匹配；已匹配目标上的多余预测为重复预测。
- 阈值边界 `score >= threshold`（M03）。
- AP50 / AP50–95 用锁定版 pycocotools 2.0.11（`coco_eval_offline.COCOevalCustom` + 自算 per-cat pycocotools.COCOeval）；记录实现与匹配细节。
- 零分母 → null 并说明原因（M02）。无预测时 Precision = null，不填 100%。
- 展示阈值（预定义扫描点，valid 上报告候选关系，不擅自当产品阈值）：0.1/0.2/0.3/0.5/0.7。
- 所有标“reference_annotation_metrics”（相对现有标注），不当作真实阴性/全召回证据。

## 4. 会冻结锁定的版本

- pycocotools 2.0.11；torch 2.9.1+cu128；sam3 0.1.0（editable /root/sam3-main，无 git）
- 评估脚本：`runs/SAM3FT-001/evaluation/scripts/eval_metrics.py`（独立逐类/阈值指标）、
  `summary_eval.py`（对比表）。官方 COCO eval 由 sam3.eval.coco_eval_offline 提供。

## 6. 【冻结】final test（held-out）最终裁决协议

追加时间：2026-11-05（Lead 裁决冻结；行文由 evaluator 记录）。test(99 图, held-out)
此前未用于任何选择，本次为唯一一次运行；不反向调参、不在 test 上做阈值扫描。

| 冻结项 | 值 |
|---|---|
| 匹配 | EVALUATION.md §3.1（同图同类一对一、IoU≥0.50、分数降序、score>=threshold） |
| 显示阈值 | **0.50**（在 valid 上按“误报优先”取向给定 P/R 与 FP 权衡；冻结前已看过 valid，非看 test 后选） |
| 模型 A | base = 官方 `/root/models/sam3/sam3.pt`（sha256 `9999e234…cf8c9e`） |
| 模型 B | ft = `/root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only.pth`（sha256 `ab0dc02f…38055b`；本次评估沿用 ckpt_load_fix 的同权重复制 `…_detectorized.pth` sha256 `2a0a2f0d…0c514f4` 加载，不改评分） |
| 配置 | `mun_trung_ca_eval_test.yaml`（base）/ `mun_trung_ca_eval_test_ft.yaml`（ft），哈希见第2节 |
| 输出 | 官方 AP/AP50/AP75/AR@100（总体+逐类）、thr0.5 处 P/R/每图FP/阴性候选图FP率(ref)、尺度分层 recall |
| GPU | 仅 GPU0（空闲再上），GPU1 禁用 |

状态边界（test 上同样适用）：mask=insufficient_evidence、target_domain=insufficient_evidence、
product=not_ready（无用户门槛+无确认阴性，test 亦不做负面通过/不通过产品判定）；
detection 只报基线/候选事实，不自行转 passed。

## 7. 预期的部分状态约束（写入最终交接）

- detection_status：取决于实际证据，任何“通过”需冻结门槛；当前门槛未冻结 → 默认
  `baseline_only` 或 `inconclusive`，不自行转 `passed`。
- mask_quality_status：无像素真值 → `insufficient_evidence`。
- target_domain_status：本数据为局部放大，非高清全脸 → `insufficient_evidence`。
- product_status：门槛未冻结 → `not_ready`。
- comparison_to_baseline：按实测差值写（improved / regressed / mixed / inconclusive）。
