# SAM3FT-001 决策记录（Lead）

日期：2026-11-05 · 实验：SAM3FT-001（在 SKIN-E001 框架下的 SAM3 原生微调轮）

## 1. 现象与证据
- 现象：现有 mun-trung-ca 皮肤检测数据为 bbox 标注（YOLO detect，无像素真值、无确认阴性图）；目标是用官方 SAM3 原生训练流程（README_TRAIN.md）在该数据上微调，提升皮肤场景检测/分割质量。
- 证据链：数据 COCO 转换（0 结构问题/0 哈希失配/0 跨划分重复）；8 epoch 官方全参微调（纯框，enable_segmentation=False，res 1008、bs1、bf16、seed123）；trainer 固化权重并双侧哈希；evaluator 独立评估（val 官方 COCO bbox + 阈值扫描 + 尺度分层）。

## 2. 本轮假设 / 主要改动 / 固定项
- 唯一主要改动：用官方 SAM3 训练框架对 mun-trung-ca 数据做全参微调（相对 zero-shot base）。
- 固定：数据划分（train/valid/test 源自平台导出，未改动）、官方代码版本（含 fused.py 训练补丁，已哈希）、权重来源（/root/models/sam3/sam3.pt 初始化）、评估定义（EVALUATION.md §3.1）。
- 未做：区域框隔离后的重训、人工标注、文字提示单独验收、高清全脸天然负样本。

## 3. 分项状态（AGENTS.md §5）
| 字段 | 状态 | 说明 |
|---|---|---|
| execution_status | **succeeded** | 训练按配置完成 8/8 epoch；checkpoint 固化并哈希；无崩溃/OOM/NaN |
| detection_status | **baseline_only（探索）** | 仅报告基线 vs 候选事实，未判"通过"；产品阈值未冻结 |
| mask_quality_status | **insufficient_evidence** | 无像素真值，掩码质量无法验证（本轮纯框微调） |
| target_domain_status | **insufficient_evidence** | 无高清全脸/天然阴性目标场景数据 |
| report_status | **not_assessed** | 本轮的 reporting 层尚未独立测试（R01-R10 未执行） |
| product_status | **not_ready** | 所有适用产品门槛未满足（阈值、阴性证据、场景证据缺失） |
| comparison_to_baseline | **mixed** | valid 全面提升；held-out test 上 overall 提升且 blackheads/pustules 良好，但 whiteheads 明确退化（见 §4 表） |

## 4. 指标（valid，官方 COCO bbox，reference_annotation 口径）
| run | AP | AP50 | AP75 | AR@100 |
|---|---|---|---|---|
| base (zero-shot) | 0.109 | 0.222 | 0.088 | 0.417 |
| ft | 0.355 | 0.724 | 0.338 | 0.578 |
逐类 ft AP50：blackheads 0.657、pustules 0.655、whiteheads 0.859。
thr0.5（reference）：blackheads P=.518 R=.880（TP73/FP68/FN10，每图FP .694，FP图 14/98）；pustules P=.441 R=.779；whiteheads P=.707 R=.903。
阈值扫描（blackheads，ft）：thr.7 → P .681/R .747（每图FP .296）；thr.5 → P .518/R .880（每图FP .694）。
样本量：valid 98 图；blackheads 正例图仅 13、83 框 → 图级不确定度大，不做强结论。

## 4b. held-out test（99 图 / 832 框，冻结阈值 0.50，仅跑一次）
官方 COCO bbox（base vs ft）：
| 范围 | base AP / AP50 / AP75 / AR | ft AP / AP50 / AP75 / AR |
|---|---|---|
| overall | 0.045 / 0.078 / 0.049 / 0.281 | 0.273 / 0.554 / 0.228 / 0.470 |
| blackheads | 0.042 / 0.063 / 0.026 / — | **0.368 / 0.763**（thr0.5 P.764 R.757，FP 图 14/99，阴性候选图FP率ref 0.000） |
| pustules | 0.026 / 0.060 / 0.021 / — | 0.333 / 0.661（thr0.5 P.458 R.745） |
| whiteheads | 0.067 / 0.109 / 0.073 / — | **0.119 / 0.240（thr0.5 P.304 R.236）——明显退化** |

外推观察：blackheads 外推良好且略升（AP50 .657→.763）；pustules 基本持平（.655→.661）；**whiteheads 明显退化（AP50 .859→.240，thr0.5 R .903→.236）**，valid 高分不具代表性，疑似类别负迁移/域外分布 → 列入决策项。base 在 test 上各类别阈值下均无可可用候选。

## 5. 已知限制 / 证据缺口
- 无确认阴性图：所有"阴性候选图"只是无标签图，FP 率仅 reference 口径，不能作产品阴性证据（用户最关心的"正常皮肤误报"未能量化）。
- valid blackheads 样本少；区域框候选 22 张全在 train，训练数据构成含区域级框（未重训，无可回溯敏感性）。
- 掩码/目标场景/报告层均未验证；痤疮等原有能力是否退化未验证（无保留集）。
- 评估侧修复：trainer 权重缺 `detector.` 前缀导致首版 ft 评估为随机初始化（AP≈.051，作废）；已用同权重加前缀副本复核（sha256 2a0a2f0d…）与训练侧一致。

## 6. 预算 / 停止原因
- 实际：训练墙钟 ~89 min（单卡 GPU0 16GB）；评估 ~30 min（GPU0，两次 forward 计算）。
- 停止原因：达到本轮"完成一次可追溯的官方 SAM3 微调 + 独立评估"的目的；产品级证据（阈值、阴性、场景）依赖用户输入或新数据，无需继续烧预算。

## 7. 决定
- **保留当前最佳已验证候选**：final/sam3ft_muntrungca_model_only.pth（sha256 ab0dc02f…055b），相对 base 在 valid 上 AP/AP50 明显提升（0.109→0.355 / 0.222→0.724）。
- 下一步只解决一/两件事（待用户选择/确认）：
  1) 是否冻结候选显示阈值并公布 held-out test 结果（已安排 evaluator 跑一次 test，仅作最终报告证据，不作产品通过）。
  2) 若要做产品级判定：需要用户给出"误报容忍/最低召回"门槛，并需提供确认阴性（高清全脸正常皮肤）与目标场景数据；或指定继续训练/伪标签/掩码路线。
- 产品状态**保持 not_ready**，直到上述条件满足。

## 8. 产物引用
- 训练交接：runs/SAM3FT-001/train/handoff.md、hash_manifest.md、spec/、artifacts/
- 评估：runs/SAM3FT-001/evaluation/{evaluation_summary.md, comparison_report.md, data_audit.md, frozen_eval_protocol.md, ckpt_load_fix.md, d02_sensitivity.md, results/, configs/, scripts/}
- 运行记忆：OPERATION_LOG.md

## 9. 第二轮处置（2026-11-06，用户指令：并入确认阴性 + 黑头过检排查 + whiteheads 排查）
### 9.1 数据
- 11 张【确认阴性】（用户人工确认无黑头）人脸照（/root/normal，只读未动）并入：train +8（normal 594/604/608/721/780/804/809/810，新 id 695-702，共 702 图）、valid +2（545/606，id 99-100，共 100）、test +1（418，id 100，共 100）。
- 0 标注（全类别负样本）；COCO before→after 哈希留痕；loader 校验 11/11 PASS（不会丢弃/不会当正例）；评估侧复审计 A1-A4 all_passed。清单与 sha256 见 runs/SAM3FT-001/data-v2/ 与 runs/SAM3FT-001/evaluation/round2_data_audit.md。
### 9.2 黑头过检（FP）排查结论
- 【确认阴性 11 张】blackheads 检出 = **0/11**（thr 0.3/0.4/0.5/0.7 全 0）→ 干净人脸照不凭空检黑头；pustules 3/11、whiteheads 0/11（@thr0.5）。
- 过检集中于**真阳性高密度图**的邻近/分裂小框：thr 0.4→0.5，test 每图 FP 1.65→0.76、P 0.607→0.764（R 0.785→0.757）；thr 0.7 近零 FP（P 0.919，R 0.175）。
- 建议运行阈值：默认 0.5（与冻结 final-test 一致）；保守 0.6-0.7（二轮后按数据重冻结）。
### 9.3 whiteheads 退化归因
- test 178 FN：140（78.7%）= img3/img66 两张高密度图**类混淆**——定位正确（IoU≈0.9）但标成脓疱(类2)；33（18.5%）=框精度类（img87/img48）；5=其它。valid 同类高密度图（img12 43框42tp）正常 → 非纯密度。
- 最可能 H1 类混淆/负迁移（证据强）；**H2 GT 标注一致性待人工复核**（img3/img66 是否真标错，无像素真值无法目检，已存图 round2_results/round2_visuals/）。
- 缓解（二轮候选）：类别重加权/焦点损失区分白头↔脓疱(R1)、极端密度小目标上采样(R2)、人工复核 GT(R3，优先)、白头置信门控(R4 产品侧)、仅黑头单类(R5)、test-外分布入 valid(R6)。
### 9.4 分项状态（round-2 处置后，不变）
execution=succeeded（round-1）；detection=baseline_only；mask/target_domain=insufficient_evidence；product=not_ready；comparison_to_baseline=mixed（whiteheads 退化已归因、未修复）。
### 9.5 待办
- **是否开第二轮训练由用户定**（本文件为其提供依据）。二轮建议内容（若开）：train 702（含 8 确认阴性）+ 类别重加权/焦点损失（对 H1 类混淆）+ 可选仅黑头单类；同时请求用户/人工复核 img3/66/87/48 GT（R3）。二轮需重新冻结评估协议与阈值（test 现含 1 张确认阴性）。

## 10. 第二轮训练结果（2026-11-06，用户拍板开训，阈值 0.6）
### 10.1 执行
- 从官方 base 干净重训 8 epoch × 729 步（~89min，GPU0，seed123 同 round-1 调度）；train=694 原 +8 确认阴性 +27 whiteheads 过采样 =729 图（+948 框）；loss 143→112 单调降；checkpoint/hash 齐（train_round2/）。
- 抗类混淆杠杆 = 数据侧 whiteheads 密集图过采样 x2（调查确认 IABCEMdetr 无 per-class 权重）。
### 10.2 结果（evaluator task-6，thr0.6 冻结协议，valid 100 / test 100）
| 类 | round1-ft → round2-ft（test, thr0.6） |
|---|---|
| blackheads | **保持**：R 0.511→0.597（P 0.878→0.847）；valid 持平 |
| pustules | **被牺牲**：valid R 0.586→0.428、test R 0.672→0.504 |
| whiteheads | **类混淆未缓解**：test R 0.232→0.219、P 0.535→0.381（FP 47→83）；img66 仍 50 个脓疱框打在白头 GT 上、img3 转零检出 |
| confirmed-negative（3 张） | 三类别 FP 全部 0/run（base 与 round2-ft 均 0；结合此前 11 张隔离推理 blackheads 0/11） |
| official AP50 | valid 0.670 持平；test 0.554→0.520（略降） |
- 判定：comparison=mixed；detection=baseline_only；product=not_ready；mask/target_domain=insufficient_evidence。
### 10.3 教训与结论
- **数据侧过采样（同图复制）不能解决类别可分/混淆**——whiteheads 未恢复。
- 确认阴性（无黑头干净图）不虚报：base/r1ft/r2ft 三轮一致 0 FP → "干净图凭空标黑头"排除。
- whiteheads 定性仍差 R3：img3/66 的 GT 是"白头"还是"脓疱"需人工复核（图在 round2_results/round2_visuals/）。
- 下一轮可选： (a) R3 人工复核后定方向（推荐先做，5 分钟）；(b) 第三轮损失侧重加权/焦点（需小改训练器，~90min GPU）；(c) 仅 blackheads 单类重训；(d) 停在此：blackheads 在 thr0.6 可操作性最强（确认阴性 FP=0、test P.85/R.60），whiteheads 记待办。
