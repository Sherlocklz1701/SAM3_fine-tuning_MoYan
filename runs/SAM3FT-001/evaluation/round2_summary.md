# round2-eval 综合交接（task-4）

日期：2026-11-06；评估侧 round-2 交付：复审计(负样本并入) + blackheads 过检排查 +
whiteheads 退化排查。未跑第二轮训练；未摸 GPU1。

## 结论速览

| 子项 | 结论 | 证据强度 |
|---|---|---|
| A 复审计 | **全部 PASS**（A1–A4）：images 追加正确、id 唯一连续、0 标注合法、hash 可追踪、annotations 零改动 | 独立脚本重算，ALL PASS |
| B1 黑头过检 | 确认阴性(11张无黑头)图上 blackheads FP=**0/11**（0.3–0.7 全 0）；过检集中在真阳性高密度图的低置信碎片；thr0.5 为"误报优先"建议平衡点；不判产品 | 几何/分数/基线对照 + 隔离推理 |
| B2 whiteheads 退化 | 178 FN 中 140(78.7%) = 类混淆(定位对、标成脓疱) 集中于 test img3/img66；33 框精度子集；最可能 H1 类混淆、H2 标签一致性待排除 | 强几何证据 + 基线对照 |

## 关键澄清（对用户反馈）

- 用户"把不是黑头的正常皮肤标成黑头"：在**用户人工确认无黑头的 11 张图上，模型 blackheads
  检出恒为 0** → 反馈中的"正常皮肤"若指这 11 张，则与数据不符；更可能是"高密度黑头图里
  多出来的小碎片/邻近框"（img58/99 已复现，thr0.4→0.5 收敛明显，test per-img FP 1.65→0.76）。
- 建议运行阈值 0.5（平衡）或 0.7（零 FP 但 R 骤降），由主 Agent 冻结。

## 状态字段（按 AGENTS.md §5，含 round-2 证据后仍不越界）

- execution_status: succeeded（round-2 eval 完成，产物齐全）
- detection_status: baseline_only（仍不自行转 passed；whiteheads 退化项计入归因，不判失败）
- mask_quality_status: insufficient_evidence（无像素真值，保持不变）
- target_domain_status: insufficient_evidence（本轮无新增域外目标域证据）
- report_status: passed（结构化证据忠实呈现，round-2 三份报告+交接）
- product_status: not_ready（round-2 仍不宣布产品达标；确认阴性 FP=0 是正面证据但非充分）
- comparison_to_baseline: mixed（valid 增强稳定；whiteheads 在 held-out test 明显退化，
  需 R3 人工复核后定 H1/H2）

## 建议的下一步（主 Agent 定夺）

1. R3 优先：人工复核 test img3/66/87/48（及 valid img12 对照）GT 标签一致性（无 GPU，
   仅标注工作量）；决定类混淆=模型错 还是 GT 错，从而决定 R1 还是改标。
2. 若确定模型类混淆 → 第二轮训练候选：R1 类别重加权/白细胞-脓疱区分损失、R2 高密度小目标
   上采样；或 R5 仅 blackheads 单类版本。
3. R4（无需训练）：产品端白头 grey-zone 门控（thr>0.5 才放白头）。
4. 用户侧：给出"过检集中在什么图、哪些是相对 FP、哪些是干净图零误报"的如实说明；
  白色head 退化项如实披露，不掩盖。

## 产物清单（runs/SAM3FT-001/evaluation/round2_*）

- round2_data_audit.md / round2_blackheads_fp.md / round2_whiteheads_regression.md
- round2_results/：round2_audit_a.json、round2_b1_blackheads_fp.json、
  preds_ft_confirmed_negative_11.json（隔离推理 dump）、round2_results/round2_visuals/{test_66,test_3,valid_12}.jpg
- scripts/：round2_audit_a.py、round2_b1_fp_analysis.py、round2_b1_split.py、
  round2_b1_overdetect.py、round2_b2_*.py、round2_neg_driver.py、round2_pixstats.py
- 远程证据：/root/sam3work/round2_neg_infer/（min-COCO、配置 sha256 a6f4e00e…852e、
  neg_run.log、run/dumps/...）+ 审计/分析 json

## 交接给 lead（AGENTS.md §4）

见 handoff_round2.md / handoff_round2.json。
