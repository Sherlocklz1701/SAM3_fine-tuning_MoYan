# round2_ft_comparison：base vs round1-ft vs round2-ft（冻结协议 thr0.6）

日期 2026-11-06 · evaluator · task-6
口径：EVALUATION.md §3.1（同图同类 1-1、IoU≥0.50、分数降序、score>=0.60）；
官方指标 = pycocotools bbox（锁定版 2.0.11）。valid 100 图 / test 100 图（round-2 口径）。

## 1. official COCO（pycocotools bbox）

| 指标 | valid base | valid r2ft | valid r1ft* | test base | test r2ft | test r1ft* |
|---|---|---|---|---|---|---|
| AP | 0.099 | 0.337 | 0.355 | 0.045 | 0.257 | 0.273 |
| AP50 | 0.202 | 0.670 | 0.724 | 0.078 | 0.520 | 0.554 |
| AP75 | 0.079 | 0.298 | 0.338 | 0.049 | 0.219 | — |
| AR@100 | 0.417 | 0.559 | 0.578 | 0.281 | 0.426 | — |

\* round1-ft 为 98/99 图口径（历史记录，valid/test 含确认阴性后官方数值不受影响——确认阴性无 GT，
AP/AR 分母不含它们；但若严格同口径需重跑 round1-ft 在 100 图——本轮未重跑，报告中标注为“参考”）。
round2-ft 相对 round1-ft：valid AP -0.018 / AP50 -0.054；test AP -0.016 / AP50 -0.034。总体略降、不显著翻车，亦无通过证据。

## 2. thr0.6 逐类 P/R/每图FP（同阈值同图，round1 vs round2 可比）

### valid（100 图；round1 侧以此前 98 图 dump 按同 GT 图像计算）

| 类 | round1-ft P/R (TP/FP/FN) | round2-ft P/R (TP/FP/FN) | 变化 |
|---|---|---|---|
| blackheads | 0.590/0.867 (72/50/11) | 0.583/0.843 (70/50/13) | R -0.024，基本保持 |
| pustules | 0.634/0.586 (130/75/92) | 0.642/0.428 (95/53/127) | **R -0.158（被牺牲）** |
| whiteheads | 0.819/0.751 (271/60/90) | 0.720/0.753 (272/106/89) | P -0.099（FP 60→106），R 持平且未上升 |
| base 参考 | blackheads P=None R=0；pustules R=0；whiteheads R=0（thr0.6 无预测） | | |

### test（100 图；round1-ft 曲线由 99 图 dump 按同 GT 图像计算）

| 类 | round1-ft P/R (TP/FP/FN) | round2-ft P/R (TP/FP/FN) | 变化 |
|---|---|---|---|
| blackheads | 0.878/0.511 (166/23/159) | 0.847/0.597 (194/35/131) | **R +0.086（保持/改善）**，P -0.031 |
| pustules | 0.613/0.672 (184/116/90) | 0.613/0.504 (138/87/136) | **R -0.168（被牺牲）** |
| whiteheads | 0.535/0.232 (54/47/179) | 0.381/0.219 (51/83/182) | **P -0.154（FP 47→83）、R 未升——退化** |
| base 参考 | 3 类 thr0.6 均 R=0 | | |

## 3. confirmed-negative（用户确认无黑头）FP（thr0.6）

| 图 | base | round2-ft |
|---|---|---|
| valid normal_545 (id99) | 0（bh/pu/wh 均 0） | 0 |
| valid normal_606 (id100) | 0 | 0 |
| test normal_418 (id100) | 0 | 0 |
| 合计（3 张，n=3） | 0/3 | 0/3 |

> 另：round-2 阶段对 11 张确认阴性做过 GPU0 隔离推理，blackheads FP 0/11（见 round2_blackheads_fp.md）。
> 本轮 valid/test 推理亦包含这些图（dump 内存在预测、分数≈0、阈值内 0 检出）——确认为阴性图不虚报黑头的证据在三轮一致（base/r1ft/r2ft 均 0）。

## 4. 参考阴性图 FP（无该类 GT 的图，reference 口径，thr0.6）

| 类 | valid r1→r2 | test r1→r2 |
|---|---|---|
| blackheads | 3/85 → 1/87 | 0/82 → 0/83 |
| pustules | 0/41 → 1/43 | 2/32 → 1/33 |
| whiteheads | 2/69 → 0/71 | 0/82 → 0/83 |

## 5. 结论

- round2-ft 相对 round1-ft 在 thr0.6 上：**blackheads 保持**（test 召回升 0.086 为正变）、
  **pustules 被明显牺牲**（两划分 R 降 ~0.16）、**whiteheads 未恢复**（test R 0.232→0.219 平、
  P 0.535→0.381 恶化）。
- confirmed-negative FP 全部为 0（3/3 张、三类别、base+r2ft）——"误报优先"目标在无黑头图上达成。
- 无产品通过证据；比较结论 mixed。
