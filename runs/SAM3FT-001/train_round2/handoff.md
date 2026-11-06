# Round-2 训练交接报告（trainer → lead / evaluator）

状态：`completed`（训练 8 epoch + run_val 完成，产物哈希齐备；不含效果判定）
日期：2026-11-06 · 实验 SKIN-E001 · train 目录 runs/SAM3FT-001/train_round2/

## 1. 概要
按 Lead 固定项执行：从官方 base `/root/models/sam3/sam3.pt` 重新初始化，全类重训 8 epoch，纯框（enable_segmentation=False），GPU0 单卡，num_workers=0，seed=123（config 继承 round1；训练循环不引用 target_epoch_size，实为装饰字段）。运行/展示阈值 0.6 已写进 round2 config 头注释（产品侧，训练不影响）。

## 2. 抗类混淆改进（H1/R1，whiteheads↔pustules）
- **调查结论**：IABCEMdetr/loss_fns.py 仅全局 `weight_dict` 与 `pos_weight`，无 per-class 权重开关 → 采用数据侧过采样（Lead 指定、受支持、最小）。
- **做法**：train COCO 统计 whiteheads 框数，108 张含 whiteheads 图中取 top 27（框数 ≥19，即 top 四分位），每张复制为新条目：
  - 新 id 703–729；新文件名 `whiteheads_oversample_<srcid>.jpg`（图片文件复制一份）；
  - **该图全部 annotations 一并复制**（新 image_id + 新 ann id）→ 复制条目仍是 whiteheads 正例（19–77 框），不会被当负样本，x2 过采样；
  - +948 ann 框。过采样后 train：702(694 原+8 阴性)+27=**729 图**，ann 5821→6769。
- **依据**：round1 test whiteheads 主力失败模式 = 类混淆（loc 对但标成 pustules，占 FN 78.7%）；过采样记入样本能提升 whiteheads 类别梯度占比，是 H1 的首选缓解。
- **哈希**：train coco before `ad6bacc1…` → after `c30bd6bb…`；27 张新图文件 sha256 与清单见 `oversample_summary.json`；manifest 新增 `v2_round2_oversample_whiteheads` 段（after sha `6c4e15bb…`）。

## 3. Loader 冒烟（训练前，必做项 PASS）
`verify_round2_train_loader.py`：
- Sam3ImageDataset `Raw dataset length = 729`（=702+27 过采样）✓
- 8 张确认阴性（normal_*，id 695–702）→ 3 query 且各 0 目标 ✓
- 27 张过采样（id 703–729）→ 均 whiteheads 正例（≥1 框），anns 齐全 ✓

## 4. 训练执行
- 启动：PID 81109，`python sam3/train/train.py -c configs/mun_trung_ca_round2.yaml --use-cluster 0 --num-gpus 1`；日志 `/root/sam3work/ft_round2.log`；输出 `/root/runs/sam3ft-muntrungca_round2/`（全新目录，无 resume）。
- GPU0 单卡全程 ~17942 MiB；GPU1 未触碰（他人占用）；无 OOM/崩溃/NaN；训练墙钟 ~89 min。
- 每 epoch avg train_all_loss：
  `143.13 → 125.07 → 119.99 → 117.80 → 116.18 → 115.83 → 112.56 → 112.30`（单调下降）
- Trainer/where 0.1248→0.9998 正常；steps.train=5832 = 8×729 ✓。

## 5. run_val（训练侧自评，非评估结论）
自动 run_val 于 valid **100 图**（含 2 张确认阴性；steps_val=200 = 100 图×2 query chunk）：
- COCO bbox：AP=0.337 / AP50=0.670 / AP75=0.298 / AR@100=0.559
- ⚠️ 与 round1 run_val（valid 98 图）AP=0.355/AP50=0.724 口径不同（valid 现含 2 阴性 + evaluator 沿用更高阈值显示口径），**不比大小，不判效果**。最终效果请以 evaluator 的冻结协议（valid/test、thr0.6、confirmed-negative FP 计量）为准。

## 6. 产物与哈希（详见 hash_manifest.md）
| 产物 | sha256 |
|---|---|
| final/sam3ft_muntrungca_round2_epoch8.pt（完整 checkpoint，epoch=8, steps.train=5832） | `8a118f53de1fc211eb8d0fd7f77d87dc2f28908a0d777208db641beb2a9c6c7f` |
| final/sam3ft_muntrungca_round2_model_only.pth（无前缀） | `56d7d3a9318893a72f4b63c29b4b1ace6749384e2d1a2b7b28f1db7a982d08f0` |
| final/sam3ft_muntrungca_round2_model_only_detector_prefix.pth（**detector. 前缀副本，评估请用它**） | `002b2713671c8863be317bf5c21d546edc3b84739c02ecb1649cfe54db39a1c4` |
| configs/mun_trung_ca_round2.yaml | `923e18bf…`（完整在 hash_manifest） |
| spec/config_round2.yaml / config_resolved_round2.yaml | `1675389e…` / `fba326d4…` |

本地镜像：runs/SAM3FT-001/train_round2/（handoff.md、hash_manifest.md、oversample_summary.json、oversample_whiteheads.py、verify_round2_train_loader.py、finalize_ckpt_round2.py、finalize_summary.json、logs_round2.txt、spec/）。

## 7. 约束执行
- ✅ 禁 GPU1（全程仅 GPU0）；✅ 不改评估配置；✅ 不改 /root/normal 与原始标注（仅复制生成白色头过采样副本及更新 manifest）；✅ 阈值 0.6 仅注释记录。
- ⚠️ 诚实缺口：
  1. run_val 只做训练侧健康自检，**不构成 valid/test 独立评估**；
  2. 过采样复制条目与其源图完全同图（同内容 x2），属于"重复样本提高类别曝光"而非新增视觉多样性；对 whiteheads↔pustules 类混淆的缓解证据需 evaluator 验证；
  3. 11 张确认阴性语义=用户确认无黑头（pustule/whitehead 空由同口径推导）；负样本检索训练对 FP 的直接影响待评估。

## 8. 交接给 evaluator
- 评估请加载 **detector. 前缀副本** `sam3ft_muntrungca_round2_model_only_detector_prefix.pth`（sha256 `002b2713…`），避免 round-1 无前缀加载坑；
- valid 现 100 图（含 2 确认阴性 normal_545/606）、test 现 100 图（含 1 确认阴性 normal_418），COCO JSON 已更新（无需 trainer 更改）；
- 运行/展示阈值 0.6（用户指定）。
