# D02 敏感性说明：train 区域框候选（22 张）对评估的影响

日期：2026-11-05 · 作者：evaluator（task-2）· 实验 SAM3FT-001

## 1. 事实

独立筛查规则（非结论，仅发现候选）：box 面积 ≥ 20% 图面积 或
max(bw,bh) ≥ 40% min(w,h)。结果：**train 22 条 / 涉及 22 张图；valid、test 均为 0 条**。

train 候选按类：pustules 15 条（面积占比 12.7%–26.2%）、blackheads 7 条（24.2%–81.8%）。

22 张 train 图的标注构成（逐图核对）：
- 21 张 = 单框图（该区域候选是图中唯一 annotation）；
- 1 张（img 375 `9b8d8cf1...jpg`）= 2 框（1 个小框 area_frac 0.008 + 1 个大框 0.242，均 blackheads）。

## 2. 对评估划分的影响（关键）

- **valid/test 无区域框候选**：按 D02“整图隔离”口径，valid（98 图）与 test（99 图）
  的 GT **完全不受这 22 张影响**。因此 base/微调在 valid/test 上的参考指标
  （AP、P/R、逐图误检、阴性参考 FP）不需要对 22 张做剔除或重算。
- **train 侧**：这 22 张仅出现在训练数据（3.17% 的 train 图）。训练已经以全量数据
  执行（用户先前的直接微调指令），本轮不修改训练结果。因此：
  - 无法在本轮用“剔除 22 张后重训”来量化对 valid/test 的敏感性（需第二次训练，
    不在当前预算/任务范围）。
  - 记录为 train 数据构成的已知混杂：模型训练曾见过含区域级黑头框的图像。
- **参考指标属性**：valid/test 的 blackheads 参考指标仍为
  `reference_annotation_metrics`（相对现有标注），与 D02 无关的标签完整性限制依然适用。

## 3. 尺寸/数量对不确定性的影响（记录用，不属于 D02）

- valid 中 blackheads 仅 13 张图 / 83 框；pustules 57 张/222；whiteheads 29 张/361。
- test 中 blackheads 17 张 / 325 框；pustules 67 张/274；whiteheads 17 张/233。
- 逐类 AP 由少量图支撑，尤其是 valid 的 blackheads（13 张）。报告会给出样本数与
  成组不确定性说明，不把图内多个框当作独立人物样本。

## 4. 结论状态

- D02 检查：通过（valid/test 无区域框候选；train 候选已记录且不影响评估 GT；
  原图与标注均保留，未删除任何框）。
- 敏感性：valid/test 指标对 22 张剔除不敏感（0 交集）；train 侧影响无法在本轮
  独立量化，记录为已知限制。
