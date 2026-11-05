# SAM3FT-001 正式评估总结（evaluator · task-2）

日期：2026-11-05 · 实验 SKIN-E001 · 作者：evaluator
范围：本总结覆盖数据核查（D01–D06）与 base/微调 在 valid 上的独立评估。
test 为 held-out，本次未运行，仅最后裁决使用。

## 0. 结论速览

- **微调相对 base 显著提升**（valid，官方 COCO bbox）：AP 0.109→0.355（+0.245）、
  AP50 0.222→0.724（+0.501）、AP75 0.088→0.338（+0.251）、AR@100 0.417→0.578（+0.161）。
- 独立评估与训练侧自 val/参考基准交叉吻合（见 §4），验证了管线一致性与微调权重加载正确。
- 关键限定：全部指标为 `reference_annotation_metrics`（相对现有标注）；**无像素真值，
  mask 质量不可判定**；产品阈值未冻结，**不得据此判定产品通过**。
- **held-out test（99 张，仅跑一次，阈值冻结 0.50）**：总体 AP 0.273 / AP50 0.554 /
  AP75 0.228 / AR@100 0.470。类别间外推不一致：**blackheads 外推良好（AP50 0.657→0.763、
  thr0.5 R 0.880→0.757、P 0.518→0.764），pustules 基本持平（AP50 0.655→0.661），
  whiteheads 明显退化（AP50 0.859→0.240、thr0.5 R 0.903→0.236）**。

## 1. 数据核查结论（EVALUATION.md 6.1 D01–D06）

- 三份 COCO JSON（train/valid/test）结构合法：images/annotations/categories 完整，
  bbox 非负且在 640×640 图内，iscrowd=0，类别映射 0/1/2→class1/2/3 与 data.yaml 一致。
- 各划分独立重读 raw labels 与实际 COCO 计数一致：
  train 694 图/5821 框、valid 98 图/666 框、test 99 图/832 框；总计 7319 框（与平台页面一致）。
- 891 张图内容哈希与 data.yaml 侧 manifest 一致（0 失配）；跨划分无内容精确重复。
- **无空标签（确认阴性）图**：train/valid/test 均 0 → 本数据不存在“确认正常皮肤”阴性图，
  阴性候选（无该类 GT 的图）上的 FP 只能按 reference 口径报告，不能当作真实阴性误报证据。
- D02 区域框候选：train 22 条（pustules 15、blackheads 7），valid/test 0 条 →
  valid/test 的 GT 不受任何整图隔离影响（详见 d02_sensitivity.md）。

## 2. 评估运行点（全部 valid，仅 GPU0）

| run | 权重 | 说明 |
|---|---|---|
| base-valid | `/root/models/sam3/sam3.pt`（官方，sha256 9999e234…） | zero-shot |
| ft-valid | `/root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only_detectorized.pth`（从 trainer 校验的 model-only 派生，仅加 detector. 前缀，张量全等） | 微调 |

- 评估管线 = 官方（train.py → trainer → 离线 CocoEvaluatorOffline），未改评分实现；
  仅新增“评估专用配置”（trainer.mode=val、数据指 valid、独立 log/dump 目录）。
- 匹配规则 EVALUATION.md §3.1；零分母→null。详见 frozen_eval_protocol.md。

## 3. 指标对比

### 3.1 官方 COCO（bbox，valid）

| 类别 | run | AP | AP50 | AP75 | AR@100 |
|---|---|---|---|---|---|
| overall | base | 0.1093 | 0.2225 | 0.0878 | 0.4168 |
| overall | **ft** | **0.3551** | **0.7235** | **0.3384** | **0.5780** |
| blackheads | base | 0.2642 | 0.5197 | 0.2135 | 0.5337 |
| blackheads | **ft** | **0.3857** | **0.6574** | **0.4284** | **0.6349** |
| pustules | base | 0.0208 | 0.0592 | 0.0113 | 0.2414 |
| pustules | **ft** | **0.2416** | **0.6546** | **0.1626** | **0.4788** |
| whiteheads | base | 0.0430 | 0.0885 | 0.0386 | 0.4753 |
| whiteheads | **ft** | **0.4382** | **0.8587** | **0.4241** | **0.6202** |

### 3.2 展示阈值 0.50（reference_annotation，valid）

| 类别 | run | TP | FP | FN | Precision | Recall | FP图数/98 | 阴性候选图FP率(ref) |
|---|---|---|---|---|---|---|---|---|
| blackheads | base | 0 | 0 | 83 | null* | 0.0000 | 0 | 0.0000 |
| blackheads | **ft** | **73** | **68** | **10** | **0.5177** | **0.8795** | **14** | **0.0353** |
| pustules | base | 0 | 3 | 222 | 0.0000 | 0.0000 | 3 | 0.0244 |
| pustules | **ft** | **173** | **219** | **49** | **0.4413** | **0.7793** | **34** | **0.0000** |
| whiteheads | base | 0 | 2 | 361 | 0.0000 | 0.0000 | 2 | 0.0290 |
| whiteheads | **ft** | **326** | **135** | **35** | **0.7072** | **0.9030** | **21** | **0.0290** |

\* null = 该阈值下无 blackheads 预测（无分子分母），按 EVALUATION.md/M02 不得填 100%。

### 3.3 blackheads 阈值扫描（valid；本次为参考扫描，不冻结产品阈值）

| run | thr | Precision | Recall | 每图FP均值 | FP图数 | 阴性候选图FP率(ref) |
|---|---|---|---|---|---|---|
| base | 0.1 | 0.3333 | 0.0120 | 0.0204 | 2 | 0.0118 |
| base | 0.2 | 1.0000 | 0.0120 | 0.0000 | 0 | 0.0000 |
| base | 0.3–0.7 | null | 0.0000 | 0.0000 | 0 | 0.0000 |
| ft | 0.1 | 0.1331 | 0.9157 | 5.0510 | 16 | 0.0471 |
| ft | 0.2 | 0.3318 | 0.8795 | 1.5000 | 14 | 0.0353 |
| ft | 0.3 | 0.4056 | 0.8795 | 1.0918 | 14 | 0.0353 |
| ft | 0.5 | 0.5177 | 0.8795 | 0.6939 | 14 | 0.0353 |
| ft | 0.7 | 0.6813 | 0.7470 | 0.2959 | 11 | 0.0353 |

### 3.4 结论性解读（重要）

- **base 的“阈值下召回=0”主要是置信度校准问题，不=定位能力为 0**：
  不用阈值时（只按 IoU≥0.5 匹配）base 对 blackheads 小目标的覆盖
  recall@IoU0.5≈0.91（valid，65 个小目标中 59 命中），但其 score 中位数≈0.016、
  最大仅≈0.26 → 任何实用展示阈值（≥0.3）下都无可用候选。
  → base 校准严重不足、不可直接产品化。
- **微调把它拉回可用区间**：ft score 中位数≈0.048、最大 0.926、≥0.5 的框从 5 条增到 994 条；
  阈值 0.5 下 blackheads P=0.518 / R=0.880。
- 不足与不确定：
  - valid 的 blackheads 只有 13 张正例图 / 83 框，AP/P/R 的样本支撑较弱（图级成组不确定）。
  - ft blackheads 阈值0.5 的 FP 分布在 14 张图（68 框），其中 3 个落在“无 blackheads GT”
    候选图上（ref 率 3.5%）→ 需人工看图确认是否真误报。
  - 每类带尺度分层见 comparison_report.md 第5节（小/中目标为主）。

## 4. 交叉核验与数据可信度

- 独立指标 vs 训练侧自 val(valid)：ft AP/AP50/AP75/AR 与 trainer 上报逐项一致（0.355/0.724/0.338/0.578）。
- base：我的 0.109/0.223 vs 训练侧参考 0.112/0.227，差约 0.003–0.004，属容许差异（记录备注）。
- 微调权重加载修复：见 ckpt_load_fix.md（trainer 产物键无 detector. 前缀 → _load_checkpoint
  过滤后为空 → 初版 ft 评估为随机初始化退化；已用派生副本重跑并纳入本总结）。

## 5. 失败/边界样本清单（valid，thr 0.5）

- blackheads: FP 图 14 张；FN 框 10 条；阳性候选图 13 张、阴性候选图 85 张中 3 张有箱。
- pustules:   FP 图 34 张；FN 框 49 条；阴性候选 41 张中 0 张有箱。
- whiteheads: FP 图 21 张；FN 框 35 条；阴性候选 69 张中 2 张有箱。
- 具体图 id 见 results/*.json 与失败清单脚本；逐图人工复核建议由主 Agent 按需发起。

## 6. 明确的不可判定项

- **mask_quality_status = insufficient_evidence**：无像素级真值，不能给出掩码质量结论。
- **target_domain_status = insufficient_evidence**：未见高清全脸/非鼻部目标场景验证证据。
- **product_status = not_ready**：产品阈值（阴性误报上界、最低精度/召回、可评估比例）均未冻结
  （EVALUATION 相关门槛现为“待确定”），本报告不构成通过判定。
- **detection_status（本轮）**：基线（base）与候选（微调）在 valid 的表现已如实给出；
  是否“通过”需先冻结阈值与验收线，本轮不作通过结论。

## 6. held-out test 最终裁决（冻结阈值 0.50，仅跑一次）

test(99 张 / 832 框)此前未用于任何选择；本次为唯一一次 base/微调各一次 forward+求值。
**未在 test 上做阈值扫描、未反向调参。**（frozen_eval_protocol.md §6）

### 6.1 test 官方 COCO（bbox）

| 类别 | run | AP | AP50 | AP75 | AR@100 |
|---|---|---|---|---|---|
| overall | base | 0.0446 | 0.0775 | 0.0492 | 0.2807 |
| overall | **ft** | **0.2733** | **0.5545** | **0.2276** | **0.4700** |
| blackheads | base | 0.0418 | 0.0629 | 0.0471 | 0.0991 |
| blackheads | **ft** | **0.3675** | **0.7634** | **0.2811** | **0.5517** |
| pustules | base | 0.0255 | 0.0603 | 0.0193 | 0.2803 |
| pustules | **ft** | **0.3334** | **0.6605** | **0.2843** | **0.6215** |
| whiteheads | base | 0.0666 | 0.1094 | 0.0810 | 0.4627 |
| whiteheads | **ft** | **0.1189** | **0.2395** | **0.1174** | **0.2369** |

### 6.2 test 阈值 0.50（reference_annotation）

| 类别 | run | TP | FP | FN | Precision | Recall | FP图数/99 | 阴性候选图FP率(ref) |
|---|---|---|---|---|---|---|---|---|
| blackheads | base | 0 | 0 | 325 | null | 0.0000 | 0 | 0.0000 |
| blackheads | **ft** | **246** | **76** | **79** | **0.7640** | **0.7569** | **14** | **0.0000** |
| pustules | base | 1 | 3 | 273 | 0.2500 | 0.0036 | 2 | 0.0625 |
| pustules | **ft** | **204** | **241** | **70** | **0.4584** | **0.7445** | **29** | **0.0625** |
| whiteheads | base | 0 | 17 | 233 | 0.0000 | 0.0000 | 5 | 0.0610 |
| whiteheads | **ft** | **55** | **126** | **178** | **0.3039** | **0.2361** | **13** | **0.0000** |

### 6.3 valid→test 一致性 / 外推观察（按冻结协议第3点）

- **blackheads（关注类）：外推良好，甚至不降反升**。
  ft AP50 0.657→0.763、AP 0.386→0.368；thr0.5 P 0.518→0.764、R 0.880→0.757；
  阴性候选图 FP 率(ref) 0.035→0.000。test blackheads 样本量更大（17 图/325 框 vs
  valid 13 图/83 框 → 图片级基准更稳），结果在 valid 估计区间内且略优。
- **pustules：基本持平**。ft AP50 0.655→0.661、AP 0.242→0.333；thr0.5 P 0.441→0.458、
  R 0.779→0.745（略降，属小幅漂移）。
- **whiteheads：明显退化，存在正漂移风险**。ft AP50 0.859→0.240、AP 0.438→0.119；
  thr0.5 R 0.903→0.236、P 0.707→0.304。test whiteheads 17 图/233 框（valid 29 图/361 框），
  且小尺度 130 框中仅 55 命中（valid 小尺度 361 命中 326）。**说明 valid 上 whiteheads 的
  高分表现不具代表性，可能存在该分类的域外分布或类别负迁移；需更多样本/人工复核确认。**
- **base 在 test 上全部类别无效**：thr0.5 下无可用候选（blackheads null、whiteheads R=0、
  pustules R=0.004）；官方 AP50 0.078。base 无校准、不可产品化（与 valid 结论一致，外推稳定）。
- 总体：ft 相对 base 的优势在 held-out test 上成立（AP 0.273 vs 0.045、AP50 0.554 vs 0.078）；
  但优势不均衡，whiteheads 是明确的退化项。样本量限制下不做跨类“平均通过”断言。

### 6.4 test 后的状态边界（不变）

mask=insufficient_evidence、target_domain=insufficient_evidence、product=not_ready
（无用户门槛 + 无确认阴性，test 亦不做负面通过/不通过产品判定）；detection 只报基线/候选
事实，不自行转 passed。

## 7. 产物

见 runs/SAM3FT-001/evaluation/ 目录：frozen_eval_protocol.md、data_audit.{md,json}、
d02_sensitivity.md、ckpt_load_fix.md、comparison_report.{md,json}、split_manifest.json、
configs/（4 个 eval 配置副本）、scripts/、results/（valid 与 final_test/ 指标 json、
val_stats、预测 dump、日志）。远程原始：
/root/runs/sam3ft-muntrungca-eval/{valid,valid_ft,test,test_ft}/
