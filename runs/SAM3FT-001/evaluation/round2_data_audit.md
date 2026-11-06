# round2 复审计：11 张确认阴性负样本并入三划分（A）

日期：2026-11-06；角色：evaluator（独立复审计，不依赖 trainer 结论，仅以其清单为对照）
对应：task-4 部分 A；trainer task-3 数据并入后由评估侧独立复核。
原始数据只读原则：本次仅读取/校验，不修改任何原始图与 COCO。

## 0. 结论（先给判定）

**A1–A4 全部 PASS（all_passed=true）。**
- 三个 split 的 COCO `images` 追加正确、id 唯一且连续；
- 新增 11 张图全部为 0 标注（确认阴性）；
- `annotations` 计数零改动（train 5821 / valid 666 / test 832）；
- 11 张 normal 文件 sha256 与 trainer manifest v2 完全一致；COCO before→after 哈希吻合；
- 11 张在本评估侧逐张重算哈希，与清单逐项一致（见下）。

数据缺口声明：本次复审计针对"并入产生的结构正确性"。**无法**独立验证"图内确实无黑头"
（无像素真值、无法人工目检），确认阴性语义依赖用户人工确认记录（task 源：11 张无黑头人脸照），
评估侧仅计量，不改判。

## 1. 方法

独立脚本（runs/SAM3FT-001/evaluation/scripts/round2_audit_a.py），逐 split：
- A1：`images` 数量 == 并入后期望（702/100/100）、id 唯一且连续 1..N；
- A2：11 张 normal 条目存在的 id/file_name/width/height 与确定性划分一致；
- A3：annotations 总数与并入前一致、无 annotation 引用新 normal id（0 标注合法）；
- A4：COCO after sha256 与 trainer 记录一致、11 张图逐张 sha256 与 manifest 一致。

## 2. 并入结构（核对结果）

| split | 原图数 | 并入后 | 新增 id | 新增文件 | 尺寸 | 本次重算 sha256（前 8） |
|---|---|---|---|---|---|---|
| train | 694 | 702 | 695–702 | normal_594/604/608/721/780/804/809/810 | 640²×7、604=236² | 07839775/ c3498be1/ df806322/ 90bbbb04/ 86631f76/ 7119dae6/ cab36fc9/ 3ca7d3c2 |
| valid | 98 | 100 | 99–100 | normal_545/606 | 545=640²、606=236×314 | e5e29ae1/ 6c49d642 |
| test | 99 | 100 | 100 | normal_418 | 640² | b9ae537d |
| **合计** | | **+11** | | | | 与 manifest v2 逐张一致 |

COCO 哈希（before→after，均吻合 trainer 记录）：
- train `ce2d8243…` → `ad6bacc1…`
- valid `efa8d99b…` → `23f9524d…`
- test `47003fe2…` → `ede4aa66…`

## 3. 检查清单

| check | 结果 | 证据 |
|---|---|---|
| A1_images | passed | 702/100/100，id 唯一且连续，原 694/98/99 保留 |
| A2_normal_entries | passed | 11/11 存在，id/file_name/尺寸与清单一致 |
| A3_zero_annot_legal | passed | annotations 计数不变（5821/666/832），normal id 无 annotation 引用 |
| A4_hash_traceable | passed | COCO after 哈希与文件 sha256 全部吻合 |

## 4. 确认阴性 ↔ 参考阴性的口径（本轮关键改进）

自 round-2 起，评估侧在计量上**严格分开**两类"无标注"：
- **确认阴性（confirmed-negative）**：11 张用户人工确认"无黑头"的人脸照。含义 = 真负样本，
  在划入的 split 上仍为 0 标注（不注入假框），仅用于 FP 计量：确认阴性 FP 率 = 这些图上
  模型检出数 / 11。
- **参考阴性（reference-negative）**：此前 split 中"无目标类标注的图"，无法确认图中确实
  不存在该对象（缺标注 ≠ 真负），其上的 FP 仅作参考口径（reference_annotation_metrics）。

两类在小节"确认阴性 FP"（round2_blackheads_fp.md 第 6 节）中分别列示，不合并计数。

## 5. 局限

- 确认阴性语义（图内无黑头）来自 task 源头人工确认，评估侧未独立目检（无像素真值/无图像
  阅读能力）；本次只校验元数据与内容哈希一致性。
- 11 张并入后使 valid/test 图数变为 100，历史 round-1 指标（98/99 图口径）与 round-2
  （100 图口径，但 dumps 不含 normal 图预测，除非另行推理）不可直接混比；已按各自口径标注。
