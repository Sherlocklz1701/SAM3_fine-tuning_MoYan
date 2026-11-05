# 评估发现与修复记录：微调权重加载前缀问题

日期：2026-11-05 · 作者：evaluator（task-2）· 实验 SAM3FT-001

## 现象

- base zero-shot 在 valid 上评估正常（AP=0.109 / AP50=0.222，与训练侧 base 参考
  AP=0.112 / AP50≈0.227 吻合）。
- 直接用 trainer 产出的微调权重（`checkpoint.pt` 的 model 键 /
  `sam3ft_muntrungca_model_only.pth`）评估 valid，得到退化结果
  AP=AP50=AP75=0.0507、AR@100=0.333——与训练侧自 eval(valid) 的
  AP=0.355 / AP50=0.724 严重不符。

## 根因

`sam3/model_builder.py::_load_checkpoint` 只把**含 `detector` 子串**的键加载进模型：

```python
sam3_image_ckpt = {
    k.replace("detector.", ""): v for k, v in ckpt.items() if "detector" in k
}
model.load_state_dict(sam3_image_ckpt, strict=False)
```

- 官方 base 权重 `sam3.pt`：键名 `detector.backbone.…`（1465 键）→ 前缀被剥离后
  正确载入 → base 评估正常。
- trainer 产出的微调权重：键名 `backbone.…`（1106 键，无 `detector` 子串）→ 过滤后
  **为空 dict**，`strict=False` 静默不报错 → 模型实为随机初始化 → 退化指标。

## 处置（评估侧，不触碰权重/训练产物）

1. 由 trainer 校验过的 model-only 权重
   `/root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only.pth`
   （sha256 `ab0dc02f…38055b`，已由 trainer 与完整 checkpoint.pt 的 model 键逐张量
   比对 0 差异）派生出带 `detector.` 前缀的同权重只读副本：
   `/root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only_detectorized.pth`
   sha256 `2a0a2f0d…0c514f4`。
   - 派生仅改键名前缀，不改变任何张量值（1106/1106 张量 `.equal()` 全等校验通过）。
   - 该文件通过真实 `build_sam3_image_model(checkpoint_path=…)` 可正常加载。
2. 微调评估配置 `mun_trung_ca_eval_val_ft.yaml` / `mun_trung_ca_eval_test_ft.yaml`
   的 `checkpoint_path` 改为上述派生文件；评估管线（train.py → trainer → 离线
   COCO eval）未做任何改动，仍走官方路径。

## 影响

- base-valid 结果不受影响（官方权重本身带 detector 前缀）。
- 第一版 ft-valid 结果（AP=0.0507，随机初始化）**作废弃用**，不进入任何汇总。
- 已重跑校正后的 ft-valid（valid_ft 目录已清理，结果待取）。
- 需要 trainer 侧留意：若其自 val 用的是同一个 `build_sam3_image_model` + 该权重，
  其自报 AP=0.355 与官方 base 权重路径一致；但若后续产出的 model-only pth 要经本
  评估管线加载，需带 `detector.` 前缀或评估侧用派生副本（本记录即为依据）。

## 备注（评估协议约束）

- 此修复属于“评估实现缺陷”类（见 AGENTS.md §2）：记录了最小复现与影响，修复后
  重跑（本记录的 ft-valid）。未一边看结果一边改评分规则。
- 派生权重文件 sha256 固定，属评估产物（`input_refs` 可引用），不改原始权重。
