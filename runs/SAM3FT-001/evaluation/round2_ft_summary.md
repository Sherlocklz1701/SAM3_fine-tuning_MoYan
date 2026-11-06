# round2_ft_summary（task-6 训练后评估总交接）

日期：2026-11-06 · 角色：evaluator · 对应 task-6
用户在 round-1 后拍板：开第二轮全类训练（trainer task-5 完成），运行/展示阈值=0.6。

## 0. 一句话结论

**round2-ft 在 valid 上与 round1-ft 同阈值(0.6)可比：blackheads 保持、pustules 明显被牺牲、
whiteheads 类混淆(MODE A)未缓解**；确认阴性（valid 2 + test 1 张无黑头图）三类别 FP 全部为 0/run。
official COCO 总体 AP50：valid r1 0.670 → r2 0.670（持平），test r1 0.554 → r2 0.520（-0.034）。
**不宣布产品/效果通过**（边界不变）。

## 1. 执行摘要（独立校验通过）

- 权重：使用 trainer 钦定 detector. 前缀副本
  `sam3ft_muntrungca_round2_model_only_detector_prefix.pth`，sha256 `002b2713…1a1c4`（本地复核一致）。
- 复现性核验：用我方 eval 配置跑 valid(100)，AP=0.3373/AP50=0.6699，与 trainer 的 run_val
  AP 0.337/AP50 0.670 一致 → 说明加载/推理链路复现正确（非随机权重）。
- GPU：仅 GPU0 三次推理（valid_base / valid_ft / test_base / test_ft 共 4 次，全在 GPU0，
  每次前确认空闲）；GPU1 全程未触碰。训练结束前未动 GPU0。
- 配置：4 个 round2 eval 配置 hydra 解析通过；test 只跑一次，不反向调参。

## 2. 四连杆结果（official COCO bbox）

| 模型 | valid AP | valid AP50 | valid AR100 | test AP | test AP50 | test AR100 |
|---|---|---|---|---|---|---|
| base (官方 sam3.pt) | 0.099 | 0.202 | 0.417 | 0.045 | 0.078 | 0.281 |
| round1-ft（历史） | 0.355* | 0.724* | 0.578* | 0.273* | 0.554* | — |
| round2-ft（本次） | 0.337 | 0.670 | 0.559 | 0.257 | 0.520 | 0.426 |

\* round-1 为 valid 98/test 99 图口径（历史记录）；round-2 为 100 图（含确认阴性，无 GT 不影响 AP/AR 分子）。
同阈值 thr0.6 的逐类 P/R/FP 见 round2_ft_comparison.md，是主要可比口径。

## 3. 逐类行为（thr0.6，valid 与 test 均同阈值同图比较）

| 类别 | valid r1→r2 (P/R) | test r1→r2 (P/R) | 判定 |
|---|---|---|---|
| blackheads | 0.59→0.583 / 0.867→0.843 | 0.878→0.847 / 0.511→0.597 | **保持**（valid 微降、test 召回升） |
| pustules | 0.634→0.642 / 0.586→0.428 | 0.613→0.613 / 0.672→0.504 | **被牺牲**（R 降 0.16-0.17） |
| whiteheads | 0.819→0.72 / 0.751→0.753 | 0.535→0.381 / 0.232→0.219 | **未缓解**（test P 大降、R 仍≈0.22） |

## 4. 关键缺陷观察（证据在 round2_ft_whiteheads.md / round2_ft_fp.md）

- **MODE A（类混淆）在 test img3/img66 未被缓解**：
  - img66(75 GT)：round2-ft 把 50 个 ≥0.6 的类2(脓疱)预测打在 GT 白头上（49 个 IoU≥0.5 重叠）——
    定位对、类别仍标脓疱，同 round-1 失效模式；
  - img3(65 GT)：round2-ft 已无任何 ≥0.6 预测（CLS3=0、CLS2=0），0 TP / 0 FP —— 从"类别错"变成"完全不检出"（更保守但召回仍 0）。
  - 即：第二次训练让该型图要么不检、要么仍检错类，没有真正解决 whiteheads↔pustules 视觉混淆。
- **confirmed-negative（用户确认无黑头）FP：valid 2 张 + test 1 张，三类别在 base 与 round2-ft 上均为 0**；
  另 round-2 隔离推理（11 张）blackheads 0/11 已在 round-1 阶段报告。→ 无"干净图虚报黑头"证据。
- **pustules 被牺牲**：valid R 0.586→0.428、test R 0.672→0.504，是第二轮全类训练最明显的负变。

## 5. 状态（按 AGENTS.md §5）

- execution_status: succeeded（4 次推理 + 分析产物齐全）
- detection_status: baseline_only（不自行 passed；整体 mixed）
- mask_quality_status: insufficient_evidence（无像素真值）
- target_domain_status: insufficient_evidence（局部放大数据）
- report_status: passed
- product_status: not_ready
- comparison_to_baseline: **mixed**（whiteheads 未缓解 + pustules 退化为负；blackheads 保持为正；
  总体 AP50 test -0.034）

## 6. 交接给 lead

按 AGENTS.md §4 详见 handoff_round2ft.json；报告：round2_ft_{comparison,fp,whiteheads}.md。
不宣布通过；建议下一步由 lead 决策（用户是否要第三轮、是否聚焦 blackheads 单类、whiteheads 标签复核 R3 仍是前置）。
