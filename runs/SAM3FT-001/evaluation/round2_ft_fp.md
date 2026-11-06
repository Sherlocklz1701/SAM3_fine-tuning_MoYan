# round2_ft_fp：round2-ft 的 blackheads 过检/FP（thr0.6，确认阴性优先）

日期 2026-11-06 · evaluator · task-6
对应 task-6 观察点："blackheads 是否保持不退化" + FP 维度。
本轮直接推理一次（GPU0），无阈值扫描；thr0.6 为用户指定运行/展示阈值。

## 1. blackheads thr0.6：P/R/每图FP（vs round1 同阈值）

| split | round1-ft | round2-ft | 变化 |
|---|---|---|---|
| valid | P 0.590 / R 0.867 · TP72 FP50 FN11 · fp_img 14 | P 0.583 / R 0.843 · TP70 FP50 FN13 · fp_img 10 | R -0.024，≈保持 |
| test | P 0.878 / R 0.511 · TP166 FP23 FN159 · fp_img 12 | P 0.847 / R 0.597 · TP194 FP35 FN131 · fp_img 12 | **R +0.086**，P -0.031（FP 23→35） |

结论：blackheads 在 valid 上基本持平；test 上召回显著提升（0.511→0.597），精度微降（0.878→0.847）。
每图 FP 均值：valid 0.50/图（r2ft）≈ r1ft 0.51；test 0.35/图（r2ft）vs r1ft 0.23——绝对量仍小。

## 2. confirmed-negative（无黑头）FP（核心）

| 图 | round2-ft blackheads | round2-ft 任意类别 |
|---|---|---|
| valid normal_545 / normal_606 | 0 / 0 | 0 / 0 |
| test normal_418 | 0 | 0 |
| **合计 (n=3)** | **0/3** | 0/3 |

另 round-2 阶段 11 张确认阴性隔离推理：blackheads FP 0/11（0.3–0.7）。→ **三轮一致：干净无黑头图不虚报黑头**。

## 3. 用户反馈（round-1 "高密度图把正常皮肤标成黑头"）在 round2-ft 的再核对

- round-1 已复现为"真阳性高密度图内低置信碎片/邻近框"（img58/88/99），并确认阴性图 FP=0。
- round2-ft test thr0.6：blackheads FP=35（15 张图上），分布仍集中在含黑头 GT 的高密度图；
  参考阴性图（无黑头 GT）FP 0/83（test）、1/87（valid）。与 round-1 结论同向。
- 残余高置信孤立误检量小：test thr0.6 FP35 中大部分邻 GT（≥0.2）或小碎片；无干净图大面积误报。

## 4. 结论与边界

- blackheads "保持不退化"：**达成**（valid 持平，test 召回更优；确认阴性 0/3）。
- 不据此判产品通过：仍 baseline_only；用户反馈的“过检”成因（碎片/邻近框）在产品阈值 0.6 下
  绝对量小，但未做人工逐帧复核。
