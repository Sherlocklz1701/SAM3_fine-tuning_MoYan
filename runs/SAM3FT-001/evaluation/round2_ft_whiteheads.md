# round2_ft_whiteheads：round2-ft 的 whiteheads 退化是否缓解（MODE A 复查）

日期 2026-11-06 · evaluator · task-6
对应 task-6 重点观测项："whiteheads 类混淆是否缓解（round1 的 MODE A img3/66 型 FN 是否减少）"。

## 1. 总体数字（thr0.6，同阈值同图 vs round1）

| split | round1-ft | round2-ft | 变化 |
|---|---|---|---|
| valid | P 0.819 / R 0.751 · TP271 FP60 FN90 | P 0.720 / R 0.753 · TP272 FP106 FN89 | P -0.099（FP +46），R 持平 **未上升** |
| test | P 0.535 / R 0.232 · TP54 FP47 FN179 | P 0.381 / R 0.219 · TP51 FP83 FN182 | **P -0.154（FP +36）、R 0.232→0.219 未升** |

官方 AP（test）r1 0.273→r2 0.257 中，whiteheads 仍是主要拖累。

## 2. MODE A 复查（test img3/img66）——本轮核心结论：**未缓解**

| test 图 | round1-ft @thr0.6 | round2-ft @thr0.6 | 变化 |
|---|---|---|---|
| img3 (GT 65 wh) | 类2(脓疱) 39 个 ≥0.6，39 个与 wh GT IoU≥0.5（loc 对/类错）；CLS3≥0.6=0 | **无任何 ≥0.6 预测**（CLS3=0、CLS2=0）；0TP/0FP | 从"检错类"变成"完全不检出"——召回仍 0 |
| img66 (GT 75 wh) | 类2 28 个 ≥0.6，27 个与 wh GT IoU≥0.5 | **类2 50 个 ≥0.6，49 个与 wh GT IoU≥0.5**；CLS3≥0.6=0 | **类混淆依旧**（50 框 loc 对、类别仍标脓疱） |

分解：round2-ft test whiteheads FN=182 中，img3+img66 合计 140（65+75），与 round-1 同样集中；
img87 仍 24 FN（定位类）、img48 4 FN（大框类）。**即：两次全类训练后，圆周率型小、高密度 whiteheads
在两三张图上仍被模型判定为脓疱（或保守不检），抗类混淆目标未达成。**

## 3. 为什么过采样(oversample x2)没有起效——诚实分析

- trainer 的缓解为 train 中 whiteheads 框数 top27 图 x2（id703-729，+948 ann）；该数据侧改动
  合法、留痕，但效果未兑现到 test：
  1. 过采样来自 train 已有图（同内容复制），不增加视觉多样性，只提类别曝光——对"类别间相似性"
     的区分能力帮助有限；
  2. MODE A 图的视觉特征（微小、圆、密集、可能偏红）在 train 中也应有代表（train 有 77 框图），
     但模型仍学到"这类＝脓疱"，说明是**类别可分性**问题而非样本数量问题（现证据支持）；
  3. round2-ft 甚至更保守（img3 完全关闭检出）→ 在高低分边界上又损失召回。
- 即：第二轮**未解决 whiteheads↔pustules 视觉混淆**；blackheads 保持、pustules 被牺牲。

## 4. 证据缺口与建议

- 缺口：无像素真值/无本侧图像判读，无法从内容上确认 img3/img66 的 GT 到底更像哪个类；
  **R3（人工复核这几张 GT 标签 + 预测框内容）semantic 前置**仍未做。
- 建议（供 lead，未执行）：
  1. R3 人工复核 img3/66/87/48（GT 是否标错类）、比对脓疱 vs 白头定义，才能定 H1（模型错）
     vs H2（GT 错）；
  2. 若确为模型错：next 轮可在损失/后处理区分这两类（类别重加权已试数据侧无效 → 走损失侧或
     二分类专用）；或接受“白头检测不稳定”现状、产品聚焦 blackheads 单类；
  3. 若为 GT 错：则修正标签后重评（需 lead 决定是否动 test）。
- 不宣布 whiteheads 达标/失败；test 只跑一次，本轮不改调参。

## 5. 状态

whiteheads：round2-ft 相对 round1-ft **退化（test P/R 双双未改善/下降）**，MODE A 未缓解。
comparison_to_baseline 总体 mixed；product_status 仍 not_ready。
