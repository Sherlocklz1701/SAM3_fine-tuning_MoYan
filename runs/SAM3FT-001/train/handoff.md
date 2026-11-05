# SAM3 微调交接报告（trainer → lead / evaluator）

状态：`completed`（训练作业按配置完成，checkpoint 已固化并哈希；不含质量判定）
实验：SKIN-E001 · 运行输出：`/root/runs/sam3ft-muntrungca` · 日志：`/root/sam3work/ft_run4.log`

## 1. 运行概况
- 命令（实际执行）：
  ```
  cd /root/sam3-main && /root/miniconda3/envs/uly/bin/python sam3/train/train.py \
    -c configs/mun_trung_ca.yaml --use-cluster 0 --num-gpus 1
  ```
- 单机单卡 GPU0；GPU1 未使用（他人占用）。启动前已把 config 的 num_train_workers 置 0（规避 /dev/shm 64M Bus error）。
- **8/8 epoch 完成**（step 0..5552 train），末尾自动 `run_val(valid)` 一次并完成 COCO bbox 求值。
- 总墙钟：首个训练步 03:51:11 UTC → 训练结束 05:18:52，run_val 结束 **05:20:05 UTC**（≈89 min）。
- 步时：~0.87–1.0 s/步（Data time ~0.03–0.08s，num_workers=0 无碍）；训练显存 16.00GB 恒定；val 显存见 val 日志（≈15GB，未单列）。
- 无 OOM、无崩溃、无 NaN/Inf；结束仅 torch 常规 NCCL destroy 警告，不影响完成。

## 2. 配置快照（sha256，本地副本在 runs/SAM3FT-001/train/spec/）
| 文件 | sha256 |
|---|---|
| config.yaml（mun_trung_ca） | `1495a41af154c5b9932a9c1b18c4cc2e95ca79b122374c41a2fbf02b4c138e39` |
| config_resolved.yaml | `15ffe657d26fde555f4290de51cc0cee9d5bec78737fcb36f5bd292661dcbcfa` |

关键参数：max_epochs=8、target_epoch_size=700、num_train_workers=0、resolution=1008、train_batch_size=1、enable_segmentation=False（纯框微调，无 mask loss）、lr_scale=0.1（transformer 8e-5 / backbone 2.5e-5 / lang 5e-6）、amp bf16、seed=123、grad_clip 0.1。

## 3. 代码补丁（训练必需，勿回退）
- `sam3/perflib/fused.py::addmm_act`：grad 启用时回退标准 addmm+激活，否则训练抛 "Expected grad to be disabled"。
- 原件 sha256 `f528109e043331da4c240741d1403812b2020801d8f01af0b5fbf0c6e93c1af6`；已修补版 `40bcf75881a4513c118a3565d1123247192c9745e0e725408b05f16283643f53`。
- 备份：`/root/sam3work/patches/{fused.py.orig, fused.py.orig.sha256, fused.py.patched}`。

## 4. 训练曲线（Losses/train_all_loss，每 epoch 末一帧，60 帧/epoch）
| epoch | training steps 末 | avg loss |
|---|---|---|
| 0 | 694 | 1.35e2 |
| 1 | 1388 | 1.18e2 |
| 2 | 2082 | 1.13e2 |
| 3 | 2776 | 1.12e2 |
| 4 | 3470 | 1.10e2 |
| 5 | 4164 | 1.06e2 |
| 6 | 4858 | 1.07e2 |
| 7 | 5552 | 1.05e2 |

- 另参考（非检测指标）：`Trainer/where` 0.125→0.375→0.625→0.875→0.999 单调升；ce_f1 ~0.60→0.70；presence_dec_acc ~0.98。
- 原始：train_stats.json（sha256 `63ceef1f…620d`）、tensorboard 目录 /root/runs/sam3ft-muntrungca/tensorboard/。

## 5. run_val(valid) 结果（COCO bbox，valid 98 张，trainer 内部自动 val）
来源：val_stats.json（sha256 `3e893c54…7e67`），log.txt:1965-1976。
| 指标 | 值 |
|---|---|
| AP @[0.50:0.95] all | **0.355** |
| AP @0.50 | **0.724** |
| AP @0.75 | 0.338 |
| AP small / medium / large | 0.380 / 0.310 / 0.355 |
| AR @100 | 0.578 |
| AR small / medium / large | 0.574 / 0.544 / 0.735 |

注意：这是 trainer 运行内 val（valid 划分）的 bbox 检测指标，作为训练侧参考记录；**不替代评估 Agent 的独立冻结评估**（evaluator 会独立跑 base vs 微调对比；test 保留 held-out）。原始预测 dumps：`dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json`（9800 条, 100 maxdets × 98 img；image_id/category_id 为 COCO 1-index）。

## 6. 权重产物与哈希（已完成固化）
| 文件 | 字节 | sha256 |
|---|---|---|
| checkpoints/checkpoint.pt（训练滚动，最终=epoch8） | 10009567404 | `9630e50cf89dfd8cefc3d37f49ee9334102293b12c188a3f7b8047d1c19ea297` |
| final/sam3ft_muntrungca_epoch8.pt（最终完整副本） | 同 | `9630e50cf89dfd8cefc3d37f49ee9334102293b12c188a3f7b8047d1c19ea297` |
| final/sam3ft_muntrungca_model_only.pth（仅 model，评估用） | — | `ab0dc02f85ae4592c78d65a2a8ddc34d59c3a2379926dbdc3a213ee64338055b` |

- **真实模型状态字典所在文件**：`/root/runs/sam3ft-muntrungca/checkpoints/checkpoint.pt`（内置 `model` 键，1106 张量，另有 optimizer/epoch=8/loss/steps={train:5552}/scaler/time_elapsed/best_meter_values）。CPU 加载验证通过。
- 一致性：model_only.pth 与完整 checkpoint 的 model 键逐张量对比 **0 差异、1106/1106 匹配**。
- 编号 checkpoint 说明：save_freq=700 且 max_epochs=8 → 不会出现 `checkpoint_{epoch}.pt` 编号版，只保留滚动 `checkpoint.pt`；已按 Lead 要求固化 final/ 副本 + model-only 导出。
- 过程证据：epoch0 checkpoint(≈04:01)、epoch3 中期快照 `ckpt_snapshot.pt` sha256 `8f9862fc…af0b`（非最终权重）。

## 7. 交接说明 / 未做事项（诚实记录）
- 训练侧未评估检测/分割达标；`run_val(valid)` 数字仅供上下文，最终判定归评估 Agent。
- 未改评估配置、未改原始数据、未用 GPU1、未触碰原始标签/测试标签。
- 缺口：(1) 掩码质量无像素真值且 enable_segmentation=False，未验证；(2) 训练集标签完整性未人工核定（指标为"相对现有标注"）；(3) 原痤疮等能力退化与否无保留集，未验证；(4) base zero-shot 参考：val AP50=0.227 / AP=0.112（Lead 记录，评估 Agent 将独立复跑对比）。
- checkpoint 内 `best_meter_values` 为训练侧 best 记录（Trainer/where），非产品指标。

## 8. 交接结构（AGENTS.md §4 JSON 摘要）
- role=trainer · task_id=task-1 · objective=监控/修复/收尾 SAM3 微调训练
- 产物 input_refs（uri=远程路径 + sha256）：config.yaml、config_resolved.yaml、checkpoint.pt、final/epoch8.pt、model_only.pth、train_stats.json、val_stats.json、best_stats.json、coco_predictions_bbox.json、ft_run4.log / log.txt（本地镜像均在 runs/SAM3FT-001/train/artifacts/ 与 spec/）。
