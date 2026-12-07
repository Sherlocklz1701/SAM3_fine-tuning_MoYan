# 运行记忆 / 操作日志

> 用途：上下文压缩时保留关键记忆，可喂给新对话续接。按时间追加，最新在最上（逆序）或最下（顺序）——本文件采用**顺序追加**（新的在下面）。版本：0.1.0。

## 目标（用户 2026-11-05 明确）
在 SSH `4090` 主机（2× RTX 4090）的 **`uly` conda 环境**里，按官方 [facebookresearch/sam3 README_TRAIN.md](https://github.com/facebookresearch/sam3/blob/main/README_TRAIN.md) 的**原生训练流程**微调 SAM3；数据集 = `/root/datasets/mun-trung-ca-iv8iyolov8-33ecda98`（YOLO detect，mun-trung-ca 皮肤数据集）。忽略之前 `/root/sam3work` 的 train_sam3.py 与「交付报告」(无数据、不成功)。

## 环境事实（已核实）
- SSH：`ssh 4090` = 192.168.1.2:32922，user=root，ProxyJump→proxy(112.48.26.163:22922)，密钥 ~/.ssh/id_rsa。BatchMode 可用。
- GPU：2× RTX 4090 24GB，driver 575.57.08；磁盘 / 剩余 895G。
- `uly` env：/root/miniconda3/envs/uly，Python 3.12.16，torch 2.9.1+cu128，torchvision 0.24.1+cu128，numpy 2.5.4，Pillow 13，opencv-python 5.0。**缺失**：transformers/peft/hydra-core/submitit/einops/timm/safetensors/tensorboard/accelerate/datasets/jsonlines/tqdm。sam3 包未安装。
- 另有 `sam3` env（torch 2.10 / transformers 5.21 / peft 0.21）——优先级低于用户指定的 uly。
- 官方代码：`/root/sam3-main`（压缩包解压，**无 .git**）。入口 `sam3/train/train.py`（Hydra compose config_name）。
- BPE 词表：`/root/sam3-main/sam3/assets/bpe_simple_vocab_16e6.txt.gz` ✓
- 原生权重：`/root/models/sam3/sam3.pt`（3.45G，`build_sam3_image_model` 默认 checkpoint_path 硬编码为此路径）。
- `/root/models/sam3.1/` = HF transformers 风格权重（unsloth/sam3.1），原生训练不用它。

## 数据集（已核实）
- 路径 `/root/datasets/mun-trung-ca-iv8iyolov8-33ecda98`；data.yaml：task=detect，train 694 / val 98 / test 99（images/ labels/ 同数）；类 `0:blackheads 1:pustules 2:whiteheads`。
- YOLO 文本标签（voc 归一化 xywh）；需转成 SAM3 官方训练所需 COCO JSON 布局。

## 官方训练流程要点（README_TRAIN.md + 代码核实）
1. 安装：`cd sam3 && pip install -e ".[train]"`（train extras：hydra-core, submitit, tensorboard, zstandard, scipy, torchmetrics, fvcore, fairscale, scikit-image, scikit-learn；base 含 timm>=1.0.17, numpy<2，与 ul y 的 numpy 2.5.4 冲突需处理）。
2. 运行：`python sam3/train/train.py -c <配置名>`；本地跑加 `--use-cluster 0 --num-gpus N`。需要 `submitit` 配置段（train.py assert 非空）。
3. 数据布局：`<roboflow_vl_100_root>/<supercategory>/{train,test}/`，图片直放该目录，注释 `_annotations.coco.json`（COCO 格式：images{id,file_name,width,height} + annotations{id,image_id,category_id,bbox(xywh 绝对像素),iscrowd,area...} + categories{id,name}）。loader：COCO_FROM_JSON 将 bbox 归一化、按类别生成 text query（query_text=类名）、每镜像 chunk 生成 datapoint。
4. 训练配置以 `configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml` 为模板：
   - 模型 `build_sam3_image_model`，`enable_segmentation: False` → 纯框微调（无 mask loss，DecodeRle 不启用；enable_segmentation=False 时 load_segmentation=False，无需 segmentation 字段）。
   - 关键项：paths.roboflow_vl_100_root / bpe_path / experiment_log_dir；trainer.max_epochs；scratch.resolution(1008)、num_train_workers(10)、target_epoch_size(1500)、max_data_epochs(20)；launcher.gpus_per_node(2)。
   - 需自建单数据集配置：固定 supercategory，去掉 job_array。
5. 评估：trainer 里 val 用 `test` 集 + COCO 检测求值（bbox IoU）。train.py 的 trainer.mode=val 可做纯评估。

## 已完成动作
- [x] git init 工作区 `/Users/wudu/Downloads/SAM3_agent`（初始分支 master，git user 已配：Sherlocklz1701 / huangxsfeng@gmail.com）。
- [x] 读取入口文档 README.md/SOUL.md/AGENTS.md/EXPERIMENT.md/EVALUATION.md/REPORT_POLICY.md/roles/*.
- [x] SSH 连通 4090；查清 uly 环境、数据集、官方代码、权重、BPE 词表。
- [x] 研读 README_TRAIN.md 与 train.py / model_builder / coco_json_loaders / sam3_image_dataset / roboflow 配置（格式与流程已明确）。

## 下一步（顺序）
1. 检查 roboflow 配置尾部（submitit 段、all_roboflow_supercategories、num_images=100 覆盖语义）。
2. 在 uly env `pip install -e ".[train]"`（处理 numpy<2 冲突；可先装训练所需最小依赖）。
3. 写 YOLO→COCO 转换脚本，产出 `<root>/mun-trung-ca/{train,valid,test}/` + `_annotations.coco.json`，并计算哈希。
4. 建 `configs/mun_trung_ca.yaml`（基于 roboflow 模板，固定 supercategory=mun-trung-ca，路径绑定，num_images=null 或用全部）。
5. 冒烟：单/少量图、1 step 前向+loss 验证（含权重加载是否通过）。
6. 正式微调（记录配置/命令/日志/权重哈希），按 AGENTS.md 记录分项状态与 decision.md。
7. （可选，评估阶段）独立评估 base vs 微调。

## 决策与约束
- 用户明确：忽略 sam3work 之前办法，只用官方 README_TRAIN.md 原生流程 + uly env。
- 遵循 AGENTS/EXPERIMENT/EVALUATION 协议：按框微调无像素真值 → 掩码质量=未验证；产品门槛未冻结 → product_status=not_ready；误报优先、允许漏检。
- 上下文 90% 时压缩：本文件即记忆载体；压缩前更新"已完成/下一步"。

## 进展更新（2026-11-05 11:00–12:00 CST）
### 环境就绪（uly env）
- `pip install -e ".[train]"` 完成；numpy 被降到 1.26 与 opencv5/contourpy 冲突 → 恢复 numpy 2.5.4（sam3 pyproject 的 numpy<2 是保守 pin，实测训练没问题）。
- 追加安装：einops、pycocotools（官方数据/模型 import 必需）、build-essential（gcc 11.4，供 triton JIT 编译）。triton 3.5.1 已随 torch 2.9.1 装好。
### 代码补丁（training 必需，备份与哈希在 /root/sam3work/patches/）
- `sam3/perflib/fused.py::addmm_act`：原实现 grad 开启即抛错（只适合推理）。改为 grad 开启时回退标准 `addmm`+激活；inference_mode 分支保持 bf16 fused 原逻辑。原文件 sha256=f528109e…c1af6。
### 数据（YOLO→COCO 已完成）
- 脚本：runs/SAM3FT-001/data/convert_yolo_to_coco.py（本地+已 scp 到 /root/sam3work/）。产出 /root/data/sam3_vl/mun-trung-ca/{train,valid,test}/ + _annotations.coco.json，manifest=/root/data/sam3_vl/manifest.json。
- 数量：train 694（黑头2548/pustule1644/whitehead1629 框）、valid 98（83/222/361）、test 99（325/274/233）。
### 配置
- mun_trung_ca.yaml（正式）：num_images=null；target_epoch_size=700；max_epochs=8；skip_saving_ckpts=false；save_freq=700（每 epoch 存）；num_train_workers=0；单卡；supercategory=mun-trung-ca；val 用 valid/（test 保留 held-out）。
- mun_trung_ca_smoke.yaml（冒烟）：4 图、1 epoch、1 GPU。
### 冒烟（通过）→ 得到 base zero-shot 参考
- 官方 train.py 全链路 OK；val AP50=0.227、AP=0.112（模型几乎未训=近 zero-shot 基线，valid 98 图）。显存 val~15GB、train~16GB。
### 正式训练（运行中）
- 关键坑：GPU1 被他人进程占 21.7GB → 只能用 GPU0；/dev/shm 仅 64M → num_workers=10/4 都 Bus error，设 **num_workers=0**（主进程加载，Data time ~0.04s，无碍）。
- 命令：`cd /root/sam3-main && /root/miniconda3/envs/uly/bin/python sam3/train/train.py -c configs/mun_trung_ca.yaml --use-cluster 0 --num-gpus 1`
- 日志：/root/sam3work/ft_run4.log；输出：/root/runs/sam3ft-muntrungca/。~0.97s/步、694 步/epoch ≈ 11min/epoch、8 epoch ≈ 90min+。
### 团队（三 Agent 已上线）
- 用户问为什么看不到子 agent → 之前只有 lead 直连操作；现已 spawn：
  - trainer（target=trainer）：task-1，监控/修复/收尾训练，写 runs/SAM3FT-001/train/。
  - evaluator（target=evaluator）：task-2，数据核查(D01-D06)+base/微调评估(val；test 留作 held-out)，写 runs/SAM3FT-001/evaluation/。
- 禁 GPU1；trainer 结束训练后 evaluator 才跑 GPU 评估。
### 下一步
1. trainer 盯训练至 8 epoch（每 epoch checkpoint）→ 哈希/交接。
2. evaluator CPU 侧核查+eval 配置；训练结束后跑 base vs 微调 val 评估；视 Lead 同意再动 test。
3. Lead 更新 decision.md 分项状态（execution/detection/mask/product 等）。

## trainer 监控记录（2026-11-05 12:00–12:30 CST，task-1 已 claim）
- 首次接管核查：GPU0 训练进程 PID 65938 存活，GPU1 被别人占 21.7GB（勿用）。/dev/shm 限制已用 num_workers=0 规避。
- checkpoint 语义（读 trainer.py / checkpoint_utils.py 核实）：
  - 每 epoch 末尾 `save_checkpoint(epoch+1)` 写 `checkpoints/checkpoint.pt`（滚动覆盖；10.0GB）。
  - 编号版 `checkpoint_{epoch}.pt` 仅当 `epoch % save_freq == 0`（save_freq=700），max_epochs=8 下**不会出现** → 只保留最终 `checkpoint.pt`。
  - checkpoint dict = {model, optimizer, epoch, loss, steps, time_elapsed, best_meter_values, scaler(amp on)}。
  - resume：`trainer.checkpoint.resume_from` 不存在则 copy 到 save_dir/checkpoint.pt，再由 load_checkpoint 自动加载（含 optimizer/scaler/epoch/steps）。未配 model_weight_initializer → 默认 build_sam3_image_model 硬编码载 /root/models/sam3/sam3.pt。
- 训练流程核实：mode=train → run_train()（8 轮）→ 末尾必 run_val() 一次（valid 98 图 COCO bbox eval，dumps 到 dumps/roboflow/mun-trung-ca）。
- 进度：04:01 UTC epoch0 checkpoint.pt 首次写出 → epoch1；04:21 epoch2 step580（0.87s/步，16GB，train_all_loss ~1.12e2 稳）。预计 8 epoch 全程约 05:20 UTC 完成。
- 配置快照已存本地 runs/SAM3FT-001/train/spec/{config.yaml,config_resolved.yaml}，sha256 与远端一致（1495a4…e39 / 15ffe6…cbfa）。
- 数据核查（供交接参考）：train coco 694 img / 5821 anns；categories id=1..3 → blackheads/pustules/whiteheads（COCO 1-index，与页面 0-index 差 1，评估侧已由 evaluator 处理）。

## trainer 收尾记录（2026-11-05 13:20–13:45 CST）
- 训练 + 末尾 run_val(valid) **全部完成**：首个训练步 03:51:11 → 训练结束 05:18:52，run_val 结束 05:20:05 UTC（墙钟 ~89 min）。无 OOM/崩溃/NaN。
- 每 epoch 末 avg loss：1.35e2→1.18e2→1.13e2→1.12e2→1.10e2→1.06e2→1.07e2→1.05e2；Trainer/where 0.125→0.999 单调升。
- **run_val(valid 98 图, COCO bbox)**：AP=0.355 / AP50=0.724 / AP75=0.338 / AR@100=0.578（仅供训练侧参考，不替代 evaluator 独立评估）。
- **checkpoint 固化 + 哈希完成**（详见 runs/SAM3FT-001/train/handoff.md 与 hash_manifest.md，本地镜像在 spec/ artifacts/）：
  - checkpoint.pt = final/sam3ft_muntrungca_epoch8.pt → sha256 `9630e50c…a297`（含 model 键 1106 张量 + optimizer/epoch=8/scaler/steps={train:5552}）。
  - model_only.pth → `ab0dc02f…055b`；与完整 checkpoint 的 model 逐张量比对 0 差异。
  - 训练统计/预测保留在 /root/runs/sam3ft-muntrungca/（train_stats/val_stats/best_stats/dumps/…），本地已拉镜像并核对 sha256。
- 交接已发给 Lead；评估侧可基于 final/model_only.pth 与 dumps 跑独立评估（val；test held-out）。GPU0 现已空闲，GPU1 仍被他人占用，评估注意别用 GPU1。

## Lead 记录（2026-11-05 14:00–14:10 CST）——评估完成与裁决
- evaluator 独立评估（valid，79 图级口径见其报告）完整交付：data audit D01-D06 通过（0 结构问题/0 哈希失配/0 跨划分重复；无空标签图=无确认阴性；区域框候选 22 全在 train，valid/test 0 不受影响）。
- valid 官方 COCO bbox：base AP .109/AP50 .222/AR@100 .417 → ft AP .355/AP50 .724/AR@100 .578；逐类 ft AP50：blackheads .657 / pustules .655 / whiteheads .859；thr0.5（reference）blackheads P .518/R .880（TP73 FP68 FN10，每图FP .694，FP图 14/98），pustules P .441/R .779，whiteheads P .707/R .903。
- blackheads valid 阈值扫描（ft）：thr .7 → P .681/R .747、每图FP .296；thr .5 → P .518/R .880。
- 评估侧缺陷修复：trainer 权重无 `detector.` 前缀 → 官方 loader 过滤空（首版 ft 评估 AP≈.051 作废）；evaluator 派生加前缀同权重副本（sha256 2a0a2f0d…，1106/1106 全等）重跑复核通过（ckpt_load_fix.md）。记：train 侧产物应注明键名前缀约定。
- 边界：mask=insufficient_evidence；target_domain=insufficient_evidence；product=not_ready；detection 只给基线/候选事实不 pass；valid blackheads 仅 13 正例图/83 框（图级不确定度大）。
- **Lead 裁决**：冻结候选最终评估协议（显示阈值 0.50 + §3.1 匹配 + base/ft 权重版本）→ 对 held-out test(99张) 一次性跑 base+ft 最终评估（无阈值扫描、不反向调参）；并入对比表后 task-2 complete；decision.md 据此完善。
- 待用户决策项：产品级门槛（误报容忍/最低召回/阴性证据）仍为"待确定"——需要用户确认或提供确认阴性/目标场景数据，Lead 已把该决策问题抛给用户。

## Lead 最终记录（2026-11-05 14:16 CST）——held-out test 完成，全部收尾
- evaluator 完成冻结协议下的最终 test（99 图/832 框，thr0.5，仅一次）：overall base→ft AP .045→.273 / AP50 .078→.554 / AR .281→.470。
- 逐类：blackheads AP50 .063→**.763**（thr0.5 P.764 R.757，外推良好）；pustules .060→.661（持平）；**whiteheads .109→.240（明显退化，thr0.5 R .903→.236）**，valid 高分不具代表性 → 负迁移/域外分布，列入决策项。
- base 在 test 全类别全阈值无可可用候选；detector. 前缀修复后与训练侧逐项一致。
- 最终状态：execution=succeeded；detection=baseline_only；mask/target_domain=insufficient_evidence；product=not_ready；**comparison_to_baseline=mixed**（黑头/脓包提升、白头退化）。
- 任务板 task-1/task-2 均 completed。decision.md 已含 valid+test 全表与下一步选项。
- 产品级门槛（阈值/误报容忍/确认阴性/目标场景）仍待用户；已按用户选择"先出完整取证报告、产品判定暂缓"。

## Round-2 启动（2026-11-06 10:00 CST，Lead）
- 用户上传 11 张【确认无黑头】人脸照到 /root/normal（只读源；8×640x640，604=236x236，606=236x314）。
- 用户指令：8/2/1 并入 train/valid/test；处理黑头过检(正常皮肤误标为黑头)与 whiteheads 退化；处理好后问是否开第二轮训练。
- Lead 确定性划分（seed=123）：train=594,604,608,721,780,804,809,810；valid=545,606；test=418。
- 已确认 loader（COCO_FROM_JSON include_negatives=True）对 0 标注图生成全类别空目标负样本查询 → 加入负样本有效。
- 任务：task-3(trainer)=数据并入+loader 校验；task-4(evaluator)=复审计(等 task-3)+黑头 FP 排查+whiteheads 排查。均禁 GPU，第二轮训练未启动。
- 边界：11 张 = 首批【确认阴性】；与 reference 阴性分开计量（evaluator）。第二轮训练待用户确认。

## trainer round2 数据并入完成（2026-11-06 10:15 CST，task-3）
- **并入完成 + loader 校验全部通过**。详见 runs/SAM3FT-001/data-v2/（handoff.md、split_manifest_round2.json、merge_negatives_round2.py、verify_loader_negatives.py、audit_integrity.py、before/after_hashes.json、manifest_v2.json）。
- 划分(seed=123)：train 8 = 594/604/608/721/780/804/809/810 → id 695-702；valid 2 = 545/606 → id 99-100；test 1 = 418 → id 100。尺寸 604=236x236、606=236x314、其余 640x640。
- COCO jsons 只追加 images 条目、annotations 不加 → train 702/valid 100/test 100 图，anns 未变(5821/666/832)。manifest.json 更新 v2 段（sha256 before 246b72af→after 7efe1ce0）。
- 新负样本 sha256 已列（normal_594=07839775… 等 11 个），与源文件一致；/root/normal 原样（11 文件）。
- **loader 校验**：COCO_FROM_JSON(include_negatives=True) 三 split 全 PASS——每张负样本图返回 blackheads/pustules/whiteheads 三 query 且 0 目标（chunk=None 与 chunk_size=2 两种均验证），不丢不误当正例。
- 全程 CPU、禁 GPU；未改原始图/标注/评估配置；before/after 哈希留痕。已通知 evaluator 可复审计（task-4）。

## Round-2 处置完成（2026-11-06 10:00–11:00 CST）
- trainer task-3 完成：11 张确认阴性 human-readable face 并入（train+8/valid+2/test+1），0 标注负样本，loader 校验 11/11 PASS，哈希齐（runs/SAM3FT-001/data-v2/）。
- evaluator task-4 完成：
  - 复审计 A1-A4 all_passed（独立重算哈希一致）。
  - 黑头 FP：确认阴性 11 张 blackheads FP=0/11（thr0.3-0.7 全 0）→"干净图凭空检黑头"无证据；过检=真阳性高密度图内邻近/分裂小框；建议运行阈值 0.5（平衡）或 0.7（近零 FP，R↓）。
  - whiteheads：test 178 FN 中 140(78.7%) 为 img3/img66 类混淆（定位 IoU≈0.9 但标成脓疱），33 框精度（img87/48），5 其它；valid 高密度图正常 → 指向类混淆/负迁移，H2 GT 一致性待人工复核（round2_results/round2_visuals/ 存图）。
  - 确认阴性推理按批准方案 (a) 在 GPU0 隔离目录跑（配置哈希 a6f4e00e…852e，ft 权重，未动冻结 eval/test_ft 日志）。
- decision.md 增 §9；product 仍 not_ready；comparison=mixed。
- 待用户拍板：是否开第二轮训练（及是否先人工复核 img3/66/87/48 GT）。

## Round-2 训练启动（2026-11-06 11:15 CST，trainer task-5）
- 用户拍板：全类训练 + 抗类混淆改进；运行/展示阈值=0.6。
- **抗类混淆方案确定**：调查 IABCEMdetr/loss_fns.py 无 per-class 权重（仅全局 weight_dict/pos_weight）→ 走 Lead 指定数据侧过采样（最小、受支持）。train 白色头密集图 top1/4=27 张（wh≥19，108 张 wh>0 中前 27）复制为新条目：新 id 703-729，新文件名 whiteheads_oversample_<srcid>.jpg，**图片文件与其全部 annotations 一并复制**（新 image_id+新 ann id，确保复制条目仍为 whiteheads 正例而非负样本），共 +948 ann。
- 过采样后 train：702 图(694 原+8 阴性) +27 过采样 = **729** 图，anns 5821+948=6769。train coco sha256 ad6bacc1…→c30bd6bb…；manifest 7efe1ce0→6c4e15bb…。27 张新文件 sha256 见 runs/SAM3FT-001/train_round2/oversample_summary.json。
- **round2 配置**：configs/mun_trung_ca_round2.yaml（sha256 923e18bf…c42c7）＝round1 复制 + experiment_log_dir=/root/runs/sam3ft-muntrungca_round2（新目录=干净 AB）+ target_epoch_size=729 + 头注释记录阈值0.6(产品侧) 与过采样。target_epoch_size 为装饰性字段（代码内零消费，实际步数=len(dataset)=729，已 grep 全包验证）。
- **loader 冒烟 PASS**（verify_round2_train_loader.py）：729 图=694+8+27；8 张阴性均 3 query 且 0 目标；27 张过采样均 whiteheads 正例(19-77 框)；Sam3ImageDataset len=729。
- 训练已启动：PID 81109，nohup→/root/sam3work/ft_round2.log，GPU0 单卡（17942MiB 正常），GPU1 未动（他人占）。round-1 的 fused.py 补丁仍在（勿回退）。monitor job：bash-d45dd3c98e254a07。
- 预计 8 epoch×729 步 ≈ 96-110 min（~0.9s/步）。结束会自动 run_val(valid 现 100 图，含 2 确认阴性)。

## trainer round2 训练完成（2026-11-06 13:40 CST，task-5）
- **训练执行成功**：GPU0 单卡（他人 GPU1 未动），PID 81109，03:13→04:47 UTC 墙钟 ~89min。从 base /root/models/sam3/sam3.pt 干净初始化（无 resume），8 epoch×729 步=5832 步，无 OOM/NaN。
- **每 epoch avg loss 单调降**：143.13→125.07→119.99→117.80→116.18→115.83→112.56→112.30。Trainer/where 0.1248→0.9998。
- **自动 run_val(valid 100 图含 2 确认阴性)**：AP=0.337 / AP50=0.670 / AP75=0.298 / AR@100=0.559（steps_val=200=100×2 chunk）。与 round1 run_val(98 图)口径不同，仅健康自检，不判效果。
- **固化+哈希**（runs/SAM3FT-001/train_round2/）：
  - final/sam3ft_muntrungca_round2_epoch8.pt sha256 `8a118f53…6c7f`（epoch=8, steps.train=5832）
  - model_only.pth（无前缀）`56d7d3a9…08f0`；**detector. 前缀副本** `002b2713…a1c4`（1106/1106，评估用）
  - configs/mun_trung_ca_round2.yaml `923e18bf…`；spec/config(_resolved)_round2.yaml、train/val/best_stats 已拉本地；logs_round2.txt `76340a3b…`；finalize_summary.json `e06a1bab…`
- handoff.md + hash_manifest.md 已交 Lead，已通知 evaluator 可用 GPU0 评估（task-6，加载 detector. 前缀副本、valid/test 现 100 图、阈值 0.6）。
- 诚实缺口：run_val 非独立评估；过采样=同图 x2（提高类别曝光，非新增视觉多样性），对类混淆缓解证据待 evaluator 验证；确认阴性语义=无黑头。全程未改评估配置/原始数据/原始标注。

## Round-2 训练+评估完成（2026-11-06 13:00–14:00 CST）
- trainer task-5：从 base 干净重训 8ep×729 步（~89min，GPU0），train=694原+8确认阴性+27 whiteheads过采样=729图(+948框)，loss 143→112；checkpoint/model-only(plain+detector前缀) 哈希齐（runs/SAM3FT-001/train_round2）。
- evaluator task-6（thr0.6，valid100/test100）：
  - blackheads 保持（test R .511→.597）；pustules 被牺牲（valid R .586→.428、test R .672→.504）；whiteheads 类混淆未缓解（test R .219、P .381，img66 仍 50 脓疱框打白头 GT、img3 零检出）。
  - confirmed-negative 3 张三类别 FP 全 0/run（base+r2ft）；official test AP50 .554→.520。
  - 结论：comparison=mixed；数据侧过采样不能解决类别可分/混淆；whiteheads 定性仍差 R3 人工复核(img3/66/87/48)。
- decision.md §10 已记。待用户定下一轮：R3 人工复核 / 三损侧重加权 / 仅黑头单类 / 停在此(blackheads thr0.6 可用: 确认阴性FP=0, test P.85 R.60)。

## Round-3 LoRA 启动（2026-11-06 14:30 CST，Lead）
- 用户 2026-11-06 明确：新传 3 张照片 /root/287.jpg、350.jpg、563.jpg（640×640，**用户确认三者均为确认无黑头的干净人脸照**，同 /root/normal 批次）；**287.jpg→测试集(确认阴性)、350.jpg+563.jpg→训练集(负样本)**。
- 用户要求：改用 **LoRA 微调 SAM3**；**不要用前两轮微调权重**，从官方 base /root/models/sam3/sam3.pt 干净起步；小样本 50~100 张快速验证可行性；训练完给报告（**Mean IoU / Precision / Recall / F1 + 可视化图**）；报告交付后暂停等用户指示。
- Lead 已冻结规格 runs/SAM3FT-001/lora/spec/experiment_spec.md（seed123：small_train=66带标注+350/563=68；small_valid=10；small_test=19带标注+287=20；LoRA rank16/alpha32、base_lr≈2e-4、max_epochs=8、GPU0、enable_segmentation=False）。LoRA 手动实现（uly env 无 peft）：LoRALinear+MultiheadAttention 包装，base 冻结只训 LoRA；产物=loose adapter + 合并权重(plain+detector前缀)。
- 已 spawn trainer/evaluator：task-1(数据+LoRA实现/冒烟/训练)、task-2(独立评估 Mean IoU/P/R/F1+287 确认阴性+可视化)，task-2 blocked by task-1。GPU0 only，GPU1 禁用。
- 已把"每轮训练必报 Mean IoU/P/R/F1+可视化"写进 roles/trainer.md §7（Lead 冻结要求）。
- 运行中说明：本轮当前模型为纯框微调（enable_segmentation=False），Mean IoU 为**矩形框 TP IoU** 口径；掩码由 base 分割头+合并权重覆盖生成（可视化用），掩码质量仍 insufficient_evidence。

## Round-3 LoRA 训练完成（2026-11-06 ~16:35 CST，trainer task-1）
- 数据（seed123）：small train 68（66标注≥60黑头+350/563阴性）/ valid 10 / test 20（19标注含黑头5图99框+287阴性）；原 round2 COCO 未动；manifest sha 559343eb…；loader 阴性校验通过。本地镜像 lora/data/（DATA_SPLIT.md）。
- LoRA：/root/sam3-main/sam3_lora.py（LoRALinear+LoraMultiheadAttention 双形态），trainer.py 最小补丁(SAM3_LORA env 门控)，optimizer lora_param_modifier（独立组 base_lr=2e-4，顺序 [layer_decay,lora]）；只 LoRA 可训练 **10,744,208/848,955,077 (1.266%)**；rank16/alpha32。
- 冒烟 PASS（1522/1522 覆盖、lora 组 lr=+2e-4、1 step loss 有限、grad 只 LoRA）；**8ep 训练 GPU0 ~8.5min**，train_all_loss 285→214 单调降。
- 产物（/root/runs/sam3ft-muntrungca_lora/final/，哈希核验一致）：adapter ff31fa0d…；model_only ed4d7614…；**detector_prefix 70b9713a…（评估用）**；epoch8 714bf47d…；finalize_summary 9628516d…。handoff/hash_manifest 在本地 lora/train/。
- trainer 自检 run_val（small valid 10 图）：AP .305 / AP50 .525 / AP75 .299 / AR@100 .474 —— 仅自检，不作效果判定。
- task-2（evaluator）已解除阻塞，开始独立评估：small_test 主口径 + 全量 test 补充口径（thr0.6，P/R/F1+MeanIoU+AP）+ 287 确认阴性 FP + 可视化。

## Round-3 LoRA 评估完成 + 报告（2026-11-06 ~17:15 CST，evaluator task-2 + Lead）
- 独立评估（一次固定，无反向调参；GPU0，GPU1 未触碰）：权重/COCO 哈希核验通过；三次官方 COCO eval exit=0；指标口径同 round2_ft_ab_thr06（IoU≥0.5/1-1/score降序/thr0.6）。
- 主口径 small_test（20 图，标签 276 框/blackheads 5 图 99 框）：总体 P .695/R .478/F1 .567/MeanIoU .811/AP50 .610；blackheads P .565/R .707/F1 .628/MeanIoU .792/AP50 .592；pustules F1 .468；whiteheads F1 .520（P=1.0 为窄覆盖假象）。
- 补充口径 全量 held-out test（100 图/832 框，分开标注）：总体 P .483/R .399/F1 .437/MeanIoU .772/AP50 .384；blackheads P .442/R .665/F1 .531/MeanIoU .767/AP50 .482。
- base 对照：small_test AP50 .610 vs .244；full .384 vs .078；base thr0.6 黑头零检出 → comparison=improved(vs base)。
- **287.jpg 确认阴性：thr0.6 三类 FP=0、掩码 0**；诚实边界：<0.6 有低分检出 max 0.555，零 FP≠零风险。normal_418 同 0.6 三类 FP=0。可视化 287→0、高30→20、中8→9、低6→8。
- 状态：execution=succeeded · detection=observed · mask_quality/target_domain=insufficient_evidence · product=not_ready · report=passed(本报告)。
- Lead 参考对比（同一全量 test，明确标注）：round2 全参 P .847/R .597/F1 .702/AP50 .520 vs LoRA 小样本 P .442/R .665/F1 .531/AP50 .482 → 召回/AP50 持平、精度更低（误报多）。
- 结论：可行性成立；主要短板=正常皮肤误报未达标。决策记录 runs/SAM3FT-001/lora/decision.md；用户报告 runs/SAM3FT-001/lora/report_round3_lora.md。**按用户指示：报告后停止，等用户指示。**

## Round-4 启动：全量 LoRA + 固定超参 + 翻转增强（2026-11-06 ~17:50 CST，Lead kickoff）
- 用户新指示（已冻结进 runs/SAM3FT-001/lora-r4/spec/experiment_spec_r4.md）：
  1) 物理 batch=4，grad_accum=4，等效16；每 epoch 迭代176（微步）/权重更新44；epoch=18；LoRA lr 推荐 1e-4~2e-4（取 1.5e-4）。
  2) YAML 训练配置加翻转增强算子（图像/Mask/框/点同步翻转）→ 用内置 RandomHorizontalFlip(p=0.5)，插 RandomResize 前。
  3) DataLoader drop_last=True（丢弃每 epoch 末尾不足一批的零头防梯度尺度异常）——train data 配置已含。
  4) LR 调度 cosine，总步数严格绑 792，warmup 40~80（取 60，≈1.36 epoch）。
  5) 每 2 epoch（88 步）val 一次并保存 best model；最终推理用验证集 Dice/IoU 最高 checkpoint → 纯框无 mask/mask→无 Dice，用 val AP50 为 IoU 代理，best-AP50 checkpoint 合并出评估权重。
- 数据（用户确认 A+纳入）：mun-trung-ca-r4：train= 原 train 前 702 + 350/563 阴性 = 704；valid=100；test= 原 test 100 + negative_287 = 101。勿改原数据。
- 机制核验：collate_fn_api_with_chunking(num_chunks=4) + train_batch_size=16 + _run_step 累积 → 物理 micro-batch 4 / accum 4 / 等效16，每 loader 步=1 更新；704/16=44 更新、176 微迭代/epoch。schedulers.py 无 cosine → 新增 CosineAnnealingWarmupParamScheduler。
- 共享任务：task-3（trainer，claim→数据/配置/cosine/冒烟/18ep 训练/bestAP50 固化）、task-4（evaluator，阻塞 task-3：r4 test 101 主口径 + 全量100 纵向对比 r2/r3 + base 对照 + 287 阴性 + 可视化）。
- 环境：GPU0 空闲 1MiB；GPU1 他人占用 21.8GB 禁用。EST 训练墙钟 1.5-4h（3168 微迭代 batch4）。
## Round-4 数据修正：train 池重建为 731（Lead，2026-11-06 ~22:20 CST）
- 检查发现 trainer 初版把 r4 train 建成了固定 704（升序前 702 + 350/563，剔除了 27 张 whiteheads_oversample_* 拷贝），违反用户"从 729 全量池每 epoch 动态随机 704、不做固定截断"指示。
- Lead 重建（数据权威，AGENTS.md §2）：mun-trung-ca-r4/train = 原 train 全部 729 张（含 27 张 oversample 拷贝，COCO 注释原样保留 6769）+ negative_350 + negative_563（0框，sha 与 /root 原件一致）= **731 图池**；COCO sha e49dcf2d…；train 类分布 blackheads 2548/pustules 1644/whiteheads 2577。
- split_manifest_r4.json 已重新生成（excluded=0，size_per_epoch=704）sha 9243ca72…，镜像本地 runs/SAM3FT-001/lora-r4/data/ 与 evaluation/data_ref/。
- 配置 mun_trung_ca_lora_r4.yaml 与代码补丁（cosine 792/60、RandomSubsetSampler、LoRA 组 cosine 1.5e-4、flip、val 每2ep、save_freq=2ep）经 Lead 核验正确，无需改动。

## Round-4 完成：全量 LoRA 训练 + 独立评估 + 报告交付（2026-11-07 ~02:20 CST，Lead 汇总）
- **训练（trainer/task-3，GPU0，18ep，~1h53m）**：mun-trung-ca-r4 731 池（原 729 全保留含 27 oversample + negative_350/563 0框），每 epoch RandomSubsetSampler 动态 704（44 loader 步=176 微迭代=44 更新）；batch4×accum4=等效16；lr_lora=1.5e-4；cosine 严格 792/warmup60；RandomHorizontalFlip(p=.5) 同步翻转；drop_last=True；val 每 2 epoch；best=epoch17(val AP50 .6507)→checkpoint_18 固化；只 LoRA 1.266%、峰值显存 11.4GB；逐 epoch loss 374.8→221.1。
- **固化缺陷修复**：初版 finalize 误按微步选 checkpoint_4 → 按 ck_epoch==best+1 修复并从 checkpoint_18 重合并；Lead 独立复核 6 文件哈希一致（detector_prefix 205c0c45…，epoch=18/steps=3168；旧 a9c4c8e8 作废）。
- **评估（evaluator/task-4）**：r4/test101 thr0.55 主：blackheads P/R/F1=.756/.763/.760、MeanIoU=.737、AP50=.784；overall P/R/F1=.544/.605/.573、AP50=.540（TP503/FP422/FN329）。thr0.6 同口径辅助：blackheads P=.845/R=.686/F1=.757。287/normal_418 @≥0.5 三类 0 FP（287 仅 whiteheads 7 个 [0.3,0.5) 低置信框；mask 全 0）。base 对照黑头 0 检出/AP50=.077。
- **纵向（同一 100 test，blackheads，thr0.6）**：R2 全参 P.847/R.597/AP50.744；R3 LoRA68 P.442/R.665/AP50.482；**R4 LoRA704 P.845/R.686/AP50.784** → 数据 68→704 显著提升，黑头追平/超越全参。weak：whiteheads AP50 .2135、overall AP .262 仅略超 R2。
- 状态（AGENTS.md）：execution=succeeded；detection=passed（本数据/阈值口径）；mask/target_domain=insufficient_evidence；report=passed；product=not_ready；comparison=improved(vs base，大)。
- 交付物：decision_r4.md、report_round4_lora.md（含 MeanIoU/P/R/F1/可视化/287/阈值权衡/纵向），trainer/evaluator handoff 齐。**报告已交付，等待用户指示**。

## Round-5 完成：用户 5 项配置改动对比测试（2026-11-09，Lead 汇总）
- 用户改动：scratch.consistent_transform=True、lr_lora=0.0001、scheduler_warmup=88（total792 不变）、num_train_workers=4、num_val_workers=2。
- 环境适配链（用户两次确认）：容器 /dev/shm=64M + 无 CAP_SYS_ADMIN，torch 2.9.1 大张量消息固定走 POSIX shm，**连 worker=1 都 SIGBUS**（diag 实证）→ workers 4→2→0；config rev5.2 sha dd92a4a3（local==remote）。实际生效改动=3 项（CT、lr、warmup）。
- 多 worker 确定性 Sampler 已实现（manual_seed(12345+epoch)），宿主扩容后可用。
- 训练（trainer/task-5）：18ep ~2h04m GPU0，best=训练侧 val@14 AP50 .62941/AP .33368；9 次 val AP50=.5705/.5830/.5873/.6138/.6239/.6233/.6294/.6208/.6221；loss 399→229。
- 固化 corner（已披露）：best=val@14 为偶数、checkpoint_15 未存 → fallback checkpoint_14（早≤1 epoch，exact_periodic_match=false）。detector_prefix_r5.pth a09c43ab…（epoch14）独立复核 6 哈希一致。
- 评估（evaluator/task-6）：r5/test101 thr0.55 黑头 P/R/F1=.741/.748/.744、MeanIoU=.737、AP50=.776；overall F1/AP50=.537/.502（TP493/FP510/FN339，80图/5.05）。287/418 @≥0.5 三类 0 FP（287 whiteheads [0.3,0.5) 11 框）。
- **纵向 r5 vs r4（同 test101，multivariable）→ mixed/轻微回落**：overall AP50 −.038、F1 −.035、黑头 P/R/F1 −.015；thr0.6 黑头持平。与训练侧一致（r4 best .6507>r5 .6294）→ **5 项改动未带来提升，保留 r4 为最佳，不建议替代**。base 对照黑头0检出/AP50=.077。
- 状态：execution=succeeded；detection=passed（本口径）；mask/target_domain=insufficient_evidence；report=passed；product=not_ready；comparison=improved(vs base)/mixed-regressed(vs r4)。
- 交付物：decision_r5.md、report_round5_lora.md、trainer/evaluator handoff 齐。**报告已交付，等待用户指示。**
- 2026-11-09: /zh-handoff 会话交接文档 SAM3FT001_handoff.md 按 skill 存系统临时目录（$TMPDIR/handoff_sam3/，sha 30f93a3e…），应托管复制到 workspace runs/SAM3FT-001/handoff.md（同名 sha 校验一致）。

## Round-6 完成：回退 + 拉长 24ep LoRA 验证（2026-11-09，Lead 汇总）
- 用户指示（R5 报告后）：回退 R5 有效改动 + 拉长训练。Lead 澄清后用户拍板：**consistent_transform=False、lr_lora=1.4e-4、scheduler_warmup=60、max_epochs=24（cosine total=1056）**。数据复用 mun-trung-ca-r4（未重建）。
- 冻结 spec：runs/SAM3FT-001/lora-r6/spec/experiment_spec_r6.md（r6-vs-r4 名义单变量：18→24ep + lr 1.5e-4→1.4e-4；r6-vs-r5 回退多变量）。task-1（trainer）→ task-2（evaluator，阻塞依赖）。
- 训练（trainer/task-1，PID 122659，GPU0，24ep，~2h52m）：smoke_r6 全 PASS（a-g，cosine 0/1.4e-4@60/≈0@1055；24ep 不被 max_data_epochs 截断证实）；loss 384.8→213.4；best=训练侧 val@20 AP50 .64976/AP .33408。
- 固化（沿用 r4 修复逻辑 ck_epoch==best+1，无微步 bug 回退）：best=val@20 偶数 → 精确 ckpt_21 未存 → fallback checkpoint_20（早≤1 ep，exact_periodic_match=false 披露）。detector_prefix_r6.pth 00a3c77b…（epoch20），Lead 独立复核 6 哈希全一致。
- 评估（evaluator/task-2）：r6/test101 thr0.55 黑头 P/R/F1=.750/.775/.763、MeanIoU=.738、AP50=.776；overall P/R/F1=.519/.612/.562、AP50=.504（TP509/FP471/FN323，68图/4.66）。thr0.6 黑头 .803/.717/.758。**287 三类连 thr=0.3 都 0 FP**（比 r4 白头7/r5 白头11 更干净）；418 全阈值 0 FP。
- **纵向**：r6-vs-r4 → mixed/轻微回落（overall F1 −.011、AP50 −.037 .540→.504；脓疱 AP50 −.084；黑头 F1 +.003 持平）→ **24ep 加长未在 held-out 兑现提升**；r6-vs-r5 → improved（overall F1 +.024、每图 FP −.386）→ **回退有效**。结论：**R4 保持当前最佳，R6 不替换**；vs base 仍大幅 improved（黑头 AP50 .776 vs .077）。
- 状态：execution=succeeded；detection=passed（本口径）；mask/target_domain=insufficient_evidence；report=passed；product=not_ready；comparison=improved(vs base)/regressed-vs-r4(轻微≤4pp)/improved(vs r5)。
- 交付物：decision_r6.md、report_round6_lora.md、trainer/evaluator handoff 与 hash/viz 齐。**报告已交付，R4 保留为最佳，等待用户指示下一步。**

## Round-6 诊断追加：早停点 ckpt14/16 + 分类别阈值 v1/v2（2026-11-10，Lead 汇总）
- 用户指示：① 用 checkpoint_14 / checkpoint_16 各在 test101 跑一次评估；② 分类别独立置信度（黑头 .55 / 脓疱 .65 / 白头 .45，随后用户改白头为 .50）。
- 权重导出（trainer/task-3，纯导出、CPU-only、GPU 全程未用）：checkpoint_14.pt / checkpoint_16.pt → `final/ep{14,16}_ckpt/detector_prefix_r6_ep{14,16}.pth`（ep14=`195ea630…`/epoch14/微步2464/更新616；ep16=`7bd61ef5…`/epoch16/更新704；均偶数精确周期 ckpt，无 corner）。偏差披露：sam3 构建硬编码 cuda 工厂（position_encoding.py:55 / decoder.py:302）→ `CUDA_VISIBLE_DEVICES=""` + 脚本内自包含 `_CPUDeviceShim` 运行期重定向到 cpu，未改仓库/冻结配置、权重等价；本批为 CPU 张量 state_dict，`map_location="cpu"` 加载。另：远端 R5 风格 shm 诊断进程（PID 112182/112248/112312，已跑 ~24.5h+）经确认**非任何同事启动**、不占 GPU，按指示未动。
- 评估（evaluator/task-4，GPU0 串行官方 eval，ep14/ep16 各独立 config）：训练侧 val ep14 后饱和（.649→.650 ±1pp）；**测试侧 AP/AP50 峰值在 ep14 而非 best-val 的 ckpt20**（ep14 overall AP50 .515/.258 vs ckpt20 .504/.246；黑头 AP50 .804 vs .776、每图FP 4.35 vs 4.66）；ep16≈ckpt20；ckpt20 仅在 balanced overall F1 / 弱类白头略优（.562 vs .557）。**三组 R6（任意时点）overall 均 < r4（.540/.573），脓疱任意时点短板（AP50 .53–.55 vs .624）→ r4 保持最佳。**
- per-class 阈值（evaluator/task-5 v1、task-6 v2，CPU-only 用已存 dump 离线重匹配，未重跑推理）：脓疱抬 0.65 有效（F1 +4.0~4.5pp、FP −120）；白头降 0.45 有害（F1 −4.5pp、FP +110）；**白头 0.45→0.5 净掉 ~51 纯 FP、TP 不变/少 2**（0.45–0.50 带宽≈纯 FP 噪声）→ **v2(0.55/0.65/0.50) 每图 FP 为三方案最低（ep14 3.74 < v1 4.25 < 单 4.35）、FP < r4（378<422），较单 0.55 FP −61/−66**；但 overall F1 仍 −1.9pp 于 r4、白头 F1 −2.4~2.8pp（选 0.5 代价）。287/418 在 v1/v2 各类阈值下均 0 FP（0-FP≠零风险）。
- 结论/状态（AGENTS.md）：execution=succeeded；detection=passed（本口径）；mask/target_domain=insufficient_evidence；report=passed；product=not_ready；comparison=ep14 vs ckpt20=mixed（AP/AP50/黑头↑、overall F1 −0.4pp）；R6 三组 vs r4=regressed（overall）；v2 vs v1=improved。**r4 保持当前最佳；R6 内部推荐部署配置 = ep14（早停）+ v2 阈值，仅作产品候选记录，不改 r4 地位；最终阈值由用户决策。**
- 新增交付：train/ep{14,16}_ckpt + handoff_ep14_ep16_merge.md；evaluation/evaluation_summary_ep14_ep16.md、handoff_r6_diag_eval.json、perclass_thr/（v1）、perclass_thr_v2/（v2）及变体脚本 lora_eval_metrics_perclass.py。诊断结论已并入 report_round6_lora.md §6。

## Round-6 诊断续：mask 定性对比 + 主权重固化（2026-11-10，Lead 汇总）
- **mask 定性对比（task-7/8，用户要求）**：先确认**全语料 0 条像素 GT**（test 832 框、train 6769 皆无 segmentation，源 yolov8_export）→ 无法算 IoU/Dice；用户选定【定性+描述性统计】，掩码由 **base sam3.pt 分割头**产出（LoRA 纯框）→ mask_quality_status 维持 **insufficient_evidence（参考级）**。
  - 抽样1（seed 20261110，5 张随机=4 脓疱+1 白头）：白头掩码 r4≈r6ep14（6/6 实例、GT 框覆盖 .79/.79）；脓疱 r4 更密/实例更多/覆盖更高（聚合 .571 vs .439）。
  - 抽样2（seed 20261111，含黑头 GT 5 张=27/25/10/30/3 框）：黑头 r4 vs r6ep14——n_ge 91 vs 85（GT95）、GT 框覆盖 .697 vs **.714**、掩码-框吻合 **.950** vs .903；黑头为共同强类，差异小且非系统。
  - 图组：compare/ 并排 + views_各模型 5 幅视图，镜像 evaluation/mask_diag/ 与 mask_diag_bh/。
- **★ 用户固化决定（2026-11-10）**：**固化 R6 checkpoint_14 为当前微调主权重，推理阈值 = 黑头 0.55 / 脓疱 0.65 / 白头 0.50（v2）**。
  - trainer（task-9，纯文件、GPU 未用）规范化：远端 `final/current_r6_ep14/`（4 权重族硬链接同 fs 不额外占空间，best 仅引用 checkpoint_14.pt）+ `CURRENT_WEIGHT.json`（d039ca72…）注册表；本地镜像 `train/current_r6_ep14/` + handoff_current_r6_ep14.md。全 sha256 复核：main=detector_prefix_r6_ep14.pth `195ea630…`，model_only `a124132d…`、adapter `70285238…`、merge_summary `1672fe7b…`、checkpoint_14.pt `a5bd62c3…`。
  - Lead 本地文档：新建 `runs/SAM3FT-001/CURRENT_WEIGHT.md`（当前主权重唯一指针+阈值+test101 基准+对照+边界），decision_r6.md 增 §6。
  - **对照保留**：r4（`205c0c45…`，单 0.55）在"三类均衡总体 F1"(.573 vs .553) 与白头 (.288 vs .231) 上仍更高；ep14+v2 取舍=每图 FP 更少/更干净（378 vs 422、3.74 vs 4.18）、黑头/脓疱更强、287/418 更干净。主权重按用户决定切换为 ep14+v2，r4 保留为基线对照。
- 状态：各任务 execution=succeeded；detection=passed（本口径）；mask/target_domain=insufficient_evidence；report=passed；product=not_ready。**当前主权重 = R6 ep14 + v2 阈值（0.55/0.65/0.50）**，统一入口 `runs/SAM3FT-001/CURRENT_WEIGHT.md`。

## Round OOD-泛化校准 + 主权重打包与 LoRA 策略（2026-11-16，Lead 汇总）
- **OOD 泛化 + LoRA 校准（task-10，用户上传 dark_circles 6 张 + acne.ndjson 73 张，全部作测试集）**：λ∈{0,0.1,0.3,0.6,1.0}，`W_λ=base+λ·(model_only_ep14−base)`，base 分割头、resolution=1008、conf=0.3，GPU0 串行一次性固定。acne 73/73 下载成功；λ=1.0 ≡ 主权重（1106 keys unequal=0 ✓）。
  - **dark_circles：任意 λ 均 0 候选**（连 <0.3 都没有）→ 概念对本模型族零跨域激活。
  - **acne：λ 单调增强**（2→13 图 / 8→63 实例 / 17k→172k px @ λ=0→1.0），但全部命中落 **0.30–0.42 低置信带、无任何实例 ≥0.5**，60/73 图 0 候选。
  - **结论**：当前主权重不构成跨域分割能力证据（acne 弱迁移、dark_circles 缺失）；λ 混合可微调 acne 强度但抬不到高置信。无像素 GT → 无 IoU/Dice；掩码=base 头（参考级）；OGD 状态=insufficient_evidence（只报 OOD 定性，不出域通过）。交付：`ood_cal/evaluation/`（stats_json×5 + lambda_{λ}/ + evidence_summary + handoff）+ spec。
- **权重打包下载（用户指令）**：远端 `/root/weights_bundle/sam3ft_weights_r4_ep14.tar`（**16.99GB**，10 文件 + MANIFEST.json 哈希 + LORA_POLICY.json）→ 后台 scp 拉取到本地 `runs/SAM3FT-001/weights_bundle/`（≈11MB/s）。含：base sam3.pt(9999e234…)、r4 族 adapter c075bb81…/model_only 1eb78e67…/detector_prefix 205c0c45…/finalize_summary 0d277e03…、ep14 族 adapter 70285238…/model_only a124132d…/detector_prefix 195ea630…/merge_summary 1672fe7b…、CURRENT_WEIGHT d039ca72…。**不含 r4 原始 checkpoint（best_AP50.pth/epoch18.pt），用户确认保持现状**。本地解包 + sha256 全复核待下载完成后执行。
- **★ LoRA 混合（λ）推理策略（用户指令确认）**：语义分割时——**黑头/脓疱/白头 → λ=1.0**（满 LoRA=当前主权重 ep14；r4 为另选满强度对照）；**其余任何类（acne/dark circles 等）→ λ=0.1**（保守近-base）。公式 `W_λ=base+λ·(LoRA合并−base)`（task-10 同口径）。已写入 CURRENT_WEIGHT.md 新节 + 随包 LORA_POLICY.json。
- 状态：task-10 execution=succeeded · detection=inconclusive(OOD) · mask_quality=insufficient_evidence · target_domain=insufficient_evidence · report=passed · product=not_ready。

## 更正：权重打包改为 r6_ep14-only（2026-11-16，Lead）
- 用户更正："我要的是 r6_ep14 版的 LoRA（微调主权重）"→ **r4 不入包**。先前 16.99GB（r4+ep14）包作废。
- 远端重建为 ep14-only：`/root/weights_bundle/sam3ft_weights_r6_ep14.tar`（10218547200 B ≈ 10.22GB，8 成员：sam3.pt + ep14 5 件 + LORA_POLICY.json + MANIFEST.json），删除旧 r4+ep14 tar。MANIFEST 哈希：sam3.pt=9999e234…、adapter=70285238…、model_only=a124132d…、detector_prefix=195ea630…、merge_summary=1672fe7b…、CURRENT_WEIGHT=d039ca72…（与既有核验一致）。
- 本地重建同版：`runs/SAM3FT-001/weights_bundle/`（本地原先的 weights_bundle/ 目录当时已不存在，疑本地清理；ep14 文件取自 `lora-r6/train/current_r6_ep14/` 硬链接、base 重新拉取 9999e234… 完整吻合）→ `sam3ft_weights_r6_ep14.tar`（10218562048 B，8 成员齐全，6 文件哈希全 OK）。
- r4 权重仍保留在远端 `runs/sam3ft-muntrungca_lora_r4/final/`（作为基线对照，不入包）。
- λ 策略不变：黑头/脓疱/白头=1.0（主权重 ep14），其余=0.1。

## dark_circles 同义词×阈值扫描（2026-11-26，原生 SAM3=base/λ=0，task-11）
- 目的：排查 task-10「"dark circles" 全 λ 零激活」是否词汇不匹配/阈值过高。GPU0 被外部租户占 13.1GB（未 kill、未碰用户 deploy_api/PID 144373），在剩余 ~11GB 上跑 base-only（预检峰值 4.97GiB 无 OOM）。
- 6 同义词 × 6 图 × 阈值 0.10~0.50(步长0.05)，每图×词仅前向一次（36 次），阈值计数由原始 scores 重算。
- 结果（总实例数 ≥阈）："dark circles"/"eye bags"/"dark under-eye circles"/"periorbital darkening" 全阈值 0；"periorbital hyperpigmentation" 0.1→0.25 为 6→1（仅 32896 图，max 0.26）；**"under-eye dark circles" 最优** 0.1→0.45 为 11→2（46476=3、48506=8，最高分 0.4668），0.5 归零。
- 逐图：仅 3/6 响应（32896/46476/48506）；16882/45953/48989 对全部 6 词×9 阈值 0 候选。
- 结论：**部分是词汇问题**（"under-eye dark circles" 解锁到 0.47），**但不只是词汇**——最佳词+最低阈值仍 3/6 图沉默、全部 ≤0.47、无 ≥0.5 → base SAM3 对"黑眼圈"grounding 本就弱；对 task-10 是补充非反转。
- 边界：无 GT→描述性计数、不判正误；掩码=base 未训练分割头（insufficient_evidence）；OOD。交付：ood_cal/evaluation/darkcircles_synonym_sweep/（sweep json + evidence md + handoff + run.log），脚本 scripts/dc_synonym_sweep.py。

## SKIN-E002 · blackheads 冻结 ViT + 下游 LoRA 重构（2026-12-01 起，协议 v0.2.0）
- 用户拷入 `sam3_skin_analysis_pipeline_spec.md`（sha256 22bcf0b3…），要求：分析→拆解→确认→关联既有文件→先做黑头。
- **Lead 决策（用户确认）**：Teacher=r6-ep14（195ea630…）；启动=先 S0 关联冻结 + S1 数据审查（无 GPU），GPU 阶段 S2–S5 待预算；范围=只做黑头（黑眼圈/皱纹/痤疮暂缓）。
- **架构红线（spec §2）**：SAM3 LoRA 严禁挂 32 层 ViT，须"冻结 ViT + 下游多 LoRA 热切换"（LoRA 只挂 TransformerEncoderFusion + TransformerDecoder）。历史 r4/r5/r6 均为 ViT-LoRA → 黑头需走"r6 Teacher 蒸馏 → rank=16 下游适配器"重构，严禁直接删 ViT-LoRA 强推。
- **阶段**：S0 冻结+关联（done：task-card.md + association.md + spec 快照）→ S1 数据审查 D01–D06 → S2 Teacher 伪标签 → S3 离线特征预提取 → S4 下游 rank=16 LoRA 训练 → S5 独立验收（热切换+精度回归+max_area/max_side）→ S6 黑头动态过滤。
- 新建实验 `runs/SKIN-E002/spec/`；协议 v0.2.0 任务卡字段已填；关联 CURRENT_WEIGHT.md / weights_bundle / EXPERIMENT / EVALUATION / REPORT_POLICY / 数据集核查。

## 环境变更：GPU1 解除占用（2026-12-01）
- 用户确认 GPU1 可用了。实测 `nvidia-smi`：GPU0 858 MiB（外部小进程）、**GPU1 4 MiB（空闲）**。此前记录（GPU1 22446 MiB 他人占用/禁用）自 2026-12-01 起失效。
- 处置：历史冻结文档（r4/r5/r6/ood_cal 的 spec/handoff/eval summary）**不改写**（保留当时真实记录）；仅更新**当前活跃**的 `runs/SKIN-E002/spec/task-card.md` 环境段为「GPU0 + GPU1 均可用」。
- 后续：S3/S4 训练与 S5 评估可按需使用 GPU0+GPU1（多卡训练或并行评估），由 trainer/evaluator 视代码支持与显存决定并先小规模预检。S2 仍在 GPU0 进行，不打断。

## SKIN-E002 暂停断点（2026-12-01 20:00，用户下班）
- 按用户要求暂停 4090 上的 S2 训练/推理。已通知 trainer 停止、勿启动全量伪标签。
- 断点：S0/S1 完成；S2 预检部分完成（4图×4模式=16条，1008 模式 8 条 OK、640 模式 8 条 `KeyError('full640'/'slice640')` bug，结论未定）；S2 全量伪标签未开始；S3–S6 未开始。
- 预检部分结论：full1008 vs slice1008 均 cov=1.0、n 相近（full 略高）；640 未跑成。
- GPU 暂停时：GPU0 858MiB（外部）、GPU1 4MiB（空闲），无我方进程。
- 断点记录：`runs/SKIN-E002/RESUME.md`（下次 resume 顺序：修 640 bug → 补完预检 → 全量伪标签 → S3/S4/S5/S6）。
- 待用户：D02 10 图目视复核结论。

## SKIN-E002 S2 完成 + S3/S4 批准（2026-12-02）
- S2 完成：129/129 图全量伪标签，121 有预测/8 无预测（2 负控+6 黑头召回缺口），2676 实例掩码，QC 移除 0。预检结论正式化 full1008/conf0.55。产物镜像+sha 核验。
- 用户拍板：批 S3+S4（总 GPU≤4h、单作业墙钟≤120min、逐段 STOP 汇报）；D02 十张隔离图**无异议**（照 S1，蒸馏 train115/valid12 不变）。
- 问题清单：NO_PRED_IMAGES(8)、LARGE_BOXES_60_128(43,S6 校准)、CUT_OFFSET_BOXES(20 已裁留原坐标)、ROI_APPROX、MASK_HEAD_BASE。

## 约定变更：模型/特征产物不再镜像本地 Mac（2026-12-02）
- 用户指示：之后不把模型/特征传到本地 Mac。大体积模型产物（权重 .pth、特征缓存 .pt 等）**只保留远端 4090**；本地只留小文档/清单 + sha256 做溯源。
- 影响：S3 特征缓存（14GB）不再本地镜像，远端 `/root/runs/skin-e002/features/`（129 份 + manifest 3932f2d6…）为权威；本地已清理部分拉取的特征 .pt，保留 manifest。S4 训练及后续 S5 评估直接用远端产物。
- 已停后台镜像 job。
- 追加：掩码图/训练图片也不镜像本地（用户 2026-12-02 明确，占空间），只留 4090。本地仅文档/清单/sha256。已清理 runs/SKIN-E002/predictions/masks/（2676 PNG）与 features/ 部分特征；远端权威保留。

## SKIN-E002 S4 完成（2026-12-02）
- 下游 LoRA rank=16 训练完成（40ep/1160step/GPU1 单卡 22min，peak 9.7GB；loss 0.2601→0.1000；forward_image_calls=0 全程读 S3 缓存）。
- 冻结校验 PASS：vision_backbone+language_backbone trainable=0；仅 LoRA trainable 1.70M/842M=0.202%（旧 ViT-LoRA 1.266%）。LoRA 挂载边界：Fusion+Decoder（replaced_linears=36 + mha=30），不在 ViT。
- 热切换校验 PASS（修注入 bug 后）：192 LoRA 张量、differs_from_base=True、blackheads→base→切回可复现、forward_image_calls=0。
- 导出：adapter blackheads_adapter_rank16.pt=(lora_A,lora_B)192张量 sha ac97b629…；merged blackheads_merged_state_dict.pt sha b2db3b26…（远端 /root/runs/skin-e002/train/adapters/，本地只镜像小文件+哈希）。
- 已修两 bug（根因）：①内置 eval IoU 用 torch.diag(G).mean() 对配对扩成 L×L 平均→低估~L倍（旧 0.0130 失真），改 G[mq,mg].mean()；②热切换注入循环 key 匹配 bug→0张量，改 inject_adapter(get_submodule)。
- trainer 侧 valid 参考（同源伪标签、乐观）：adapter meanIoU 0.9319 / AP50 137/137 FP0；base 对照 0.8734/136 → base query 先验已强，rank16 增益 +0.058IoU/+1召回；**真实回归待 S5 独立 vs Teacher r6-ep14**。

## SKIN-E002 S5 独立验收（2026-12-02）：假设未获支持
- 结论：候选（下游 LoRA rank16 折叠）未复现 Teacher 黑头检测。task-card §6 反证成立。
- 候选 vs Teacher（17图/325框，负例两模型均0FP，@0.55）：Teacher P/R/F1=.778/.754/.766 vs 候选 null/0/null；AP50 Teacher .720 vs 候选 .330（Δ−.391）。
- 根因诊断（evaluator）：候选置信度**全局塌缩**（自身 distill_valid 12 图 top 分全 ≤0.37、无 ≥0.4；0.30–0.37 带框可 IoU 匹配故 AP50=.33）——不是单纯测试集泛化失败，不能靠降阈值挽救。S4 参考 eval 用无置信门限匹配全部 raw 预测，掩盖了塌缩（故 S4 valid meanIoU 0.93 与 S5 结论不同）。
- 问题清单（给 trainer）：P0 置信塌缩（查 S4 蒸馏损失/评分/折叠 merge，疑 sigmoid 偏移或 logits 尺度）；P1 S4 参考需加 0.55 阈值对齐重报；P2 训练期分布疑已塌缩；P3 负例平凡 0FP 不构成误报抑制证据。
- 状态：execution=succeeded · detection=inconclusive(候选未复现) · comparison=regressed · mask/target_domain=insufficient_evidence · product=not_ready。
- 交付：runs/SKIN-E002/evaluation/（s5_candidate.json/s5_teacher.json/s5_acceptance_summary.md/handoff_s5_acceptance.json，脚本 scripts/s5_acceptance.py）。

## SKIN-E002 置信塌缩根因诊断（2026-12-02，task-19）
- 定论：塌缩**完全位于 pred_logits（冻结的 dot_prod_scoring 打分头）正向尾尺度塌缩**；presence/box 健康、merge/fold 完整。
- 证据（5 图 distill_valid）：Teacher pred_logits p50/p95≈-2.2/+1.0（top sigmoid .82-.87，@0.4 matched 100/100）；候选 p50/p95≈-1.5/-0.87（top sigmoid .33-.37，@0.4 matched 0/100）；负尾一致、presence≈1、box 无阈值=GT。
- 机制链：打分头 dot_prod_scoring 冻结（不在 spec LoRA 边界）+ LoRA 移动查询特征→与冻结打分头空间失配 + S4 只用硬 0/1 focal（未读 S2 Teacher 分数软目标）→ 退化到"box 学好 + 分数低尺度可分离"。
- 修复假设（未实施）：**主改动=S4-v2 把 cls 硬 0/1 改为 Teacher 软分数蒸馏**（S2 伪标签 score 0.57-0.81 作 pred_logits 软目标+温度缩放），保留 box/mask弱/presence 与 LoRA 边界。反证：若软蒸馏后 top 尾仍 ≤0.4 → 否证，备选 B=打分头纳入 LoRA（需 spec 边界修订）、C=推理侧温度校准（非单适配器切换）。
- 产物：s4_confidence_collapse_diagnosis.md（d468a91a…）+ s5_score_diagnosis.json（f230f709…）。

## SKIN-E002 S4-v2 软蒸馏重训（2026-12-02）：假设否证（持久性）
- 软分数蒸馏早期有效、后期塌缩复发：ep1 top1=0.8204(@0.55=57) → ep2 0.8165(@0.55=65 峰) → ep4 0.3449(@0.55=0) → ep20+ 稳定 0.1139-0.1152(@0.55=0)。几何全程健康（matched 137/137、meanIoU 0.90-0.94）。
- 机制：cls（软蒸馏）是最大未收敛分量（平台 0.17-0.28），其余 box/mask/pres 都收敛；软目标早期真实抬分，但 LoRA 继续为 box 优化 → query 漂移 → 冻结 dot_prod_scoring 无法输出高正 logit → 退化"box 好 score 低"。
- 后验：base 本身对黑头 final_max 仅 0.004-0.07 → 塌缩非训练引入，是"base 冻结头天然低分 + 下游 query 漂移失配"。→ 确认 task-19 备选 B「冻结打分头容量/校准天花板」成立。
- 早期 checkpoint 未保留（训练器仅末导出，ep40 塌缩态 adapter_v2 32b5aac6… 不部署）。
- 下一步建议：S4-v3=打分头 dot_prod_scoring 纳入 LoRA（需 spec 修订红线）；或早期止损分支（ep2-4 导出→S5 复评，成本低但上限有限）。
- 状态：execution=succeeded · detection=failed_at_threshold_055 · comparison=mixed · mask/target_domain insufficient/not_assessed · product=not_ready。

## SKIN-E002 暂停归档（2026-12-02，用户拍板）
- 黑头「冻结 ViT + 下游 LoRA」重构两轮尝试（S4 硬focal、S4-v2 软蒸馏）均否证：候选未复现 Teacher r6-ep14 的分数（@0.55 F1=0 vs .766）。
- 根因定位：冻结打分头 dot_prod_scoring 容量/校准天花板（base 对黑头天然低分 + query 漂移失配）。软蒸馏早期有效（top1 0.82）但后期塌缩（0.115）。
- 归档产物：runs/SKIN-E002/decision.md（决策记录）+ RESUME.md 归档结论。下次 resume = S4-v3 打分头纳入 LoRA（需 spec §2.1 红线修订 + 用户确认）。
- 状态：execution=succeeded · detection=failed_at_threshold_055 · comparison=regressed · product=not_ready。

## 方案变更：放弃蒸馏，复用 r6-ep14 全量 LoRA（2026-12-02，spec v2）
- 用户更新 spec（sha e457d121…，v2）：红线反转——从"冻结 ViT 下游 LoRA"改为"**全量 LoRA 不冻结 ViT（194 层）**"；**放弃蒸馏，直接复用 r6-ep14 的 lora_adapter（AP50 0.720）**；部署改 sam3.pt + 43MB 纯插件 + 方式A（多支路+动态λ<1ms），废弃 model_only/detector_prefix 整包。
- 依据（spec 自述）：SKIN-E002 第一性原理——ViT patch 14×14 平滑小目标，冻结 ViT 黑头 AP50 0.720→0.330；全量 LoRA 仅 ~21.5MB/插件 bf16，无需牺牲 ViT 适应力。
- SKIN-E002 的 S2/S3/S4 蒸馏链路作废（归档见 decision.md）。新实验 SKIN-E003（黑头复用+方式A 部署验证）。
- 用户拍板：方式 A 的 API 改造**用户自改**；我负责 A1（adapter 194层校验）+ A3（λ=1 浮点一致+AP50 复现）+ A4（nostril 排除 + max_area/max_side 后处理）。

## SKIN-E003 A1+A3 通过（2026-12-02）：方式 A 黑头复用成立
- A1：lora_adapter_r6_ep14.pth 确认 **194 层全量 LoRA**（164 线性+30 注意力，32 ViT 全覆盖；trainable 10,744,208=r6 log 逐位一致，1.2656%）。
- A3：方式 A `W=base+2.0·(B·A)` λ=1.0 与 model_only/detector_prefix **位级相等**（1106 键 max|Δ|=0.0）；AP50 **0.7202**、F1@0.55 **.7656**、负例 0FP —— 与主权重逐位复现。
- 结论：spec v2 路线成立——黑头无需蒸馏，直接复用 r6-ep14 adapter + 方式 A（base+43MB 插件+动态λ）即等价于原 model_only。SKIN-E002 蒸馏链路彻底退役。
- 状态：execution=succeeded · detection=passed(复现主权重) · comparison=equivalent · product=not_ready。A2（方式A API 改造）由用户自改。

## SKIN-E003 A4 完成（2026-12-02）：nostril 中心法过激、fallback 安全
- nostril 掩码可用但碎片化（15/17 图，连通分量 2–25 块，非干净单一鼻孔区）。
- **中心法 nostril 排除过激**：删 112 框（698→586），其中 63 框与真 GT 重叠（63/325 GT 丢失）→ AP50 0.7202→**0.5737**（−0.147）、召回@0.5 0.779→0.597。根因=base λ=0 nostril 掩码过宽/碎片，非阈值问题。
- **max_area/max_side fallback 安全**：128px/0.04·WH 删 0 框（对 GT keep-all）；MediaPipe 鼻宽路径本集未执行（17 特写无人脸→fallback）。
- k_side=3.0/k_area=6.0 仍为先验未标定（本集无鼻宽）。负例 FP 0→0。
- 状态：execution=succeeded · detection=inconclusive(nostril 排除致 −0.147) · comparison=regressed(全启用) · 仅 fallback 不变 0.720。
- 待决：nostril 排除 A=改重叠/全内含判据 / B=特写关停仅留 fallback / C=全脸 MediaPipe 鼻翼兜底。

## SKIN-E003 黑头 Phase A 完成（2026-12-02，决策 B）
- 用户拍板 A4 决策 **B**：鼻部特写场景**关停 nostril 排除**，仅保留 max_area/max_side fallback（128px/0.04·WH，0 退化）；nostril 排除留到全脸部署用 MediaPipe 鼻翼几何位置。
- **最终黑头部署配置**：r6-ep14 全量 LoRA adapter（194 层）+ 方式 A λ=1.0（=model_only 位级等价，AP50 0.720）+ 后处理=max_area/max_side fallback（nostril 关）。
- 待办：全脸 MediaPipe 鼻翼动态 k 标定 + nostril 排除（改判据）——记入后续全脸阶段。
- Phase A 收束：execution=succeeded · detection=passed(等价) · product=not_ready（无像素 GT、单来源组、全脸未验）。

## SKIN-E004 B1 数据核查完成（2026-12-03）
- darkcircles-speckles.ndjson：127 图全下载 0 失败；segments 0 非法；class 0=dc 153段/77图、1=sp 474段/81图（3.1:1）；116/127 有掩码。
- 几何证据：dc 面积 p50 0.0049、centroid y∈[0.40,0.53]（眼下区）；sp p50 0.0023（小块）。
- 异常清单：10 个 sp 多边形>5%图（最大 40.6% PAT_754_1429_380 疑似整脸涂满/标错类）+ 1 个 dc 越眼带（09793 y=0.775）→ 待处置。
- 负例：11 图 0 段=空 annotations 键（空标签≠阴性）；test 含 1 张 0 段。
- 独立性：127 sha 0 重复（无跨集内容泄漏）；人物级 opaque 不可判定（PAT_* 启发归组）。
- 尺寸 402–4096、中位 1024²、~228×跨度 → B2 建议短边 resize 1024+letterbox+掩码同参变换；dc 类加权 2–3×。
- 状态：execution=succeeded；mask_quality 不再一律 insufficient（数据集自带像素 GT，B3 掩码 IoU/Dice 可算）。

## SKIN-E004 B2 训练方案冻结（2026-12-03，用户确定）
- 数据：新 ndjson /root/darkcircles-speckles.ndjson sha 4be71969…（#6=1--6765、#8=09124 已重标；**其余 anomaly 保留、全部 127 图保留、不排除**）。
- 用户指定训练超参：enable_segmentation=false（框监督，segments→bbox）、train_batch_size=8(4×2)、target_epoch_size=80、max_epochs=30(total_steps=300, warmup=30)、lr_lora=8e-5~1e-4、pos_weight=4~5、category_chunk_size=1、val_epoch_freq=1、save_freq=1。
- 补充（沿用 r6/黑头管线 + B1 建议）：194 层全量 LoRA rank16/alpha32/scaling2.0；短边 resize 1024+letterbox+掩码同参变换；提示词 dark_circles / speckle；best ckpt by val AP50+F1。
- 像素 GT 存在 → B3 掩码 IoU/Dice 可算（但 enable_segmentation=false → 掩码=base 头参考级，诚实标注）。
- 更正：新 ndjson 已上传 sha `5c94bff8…`（旧 4be71969…）；#6(1--6765)、#8(09124) 已重标：巨型 speckle 拆分为小块（max_area 9.0%→0.77%、7.1%→0.88%）。全部 127 图保留。→ 启动 B2。

## SKIN-E004 B2 训练完成（2026-12-03）
- best = checkpoint_22（epoch22/steps440，非末轮 ep30）。val AP50=0.4411、AP=0.1415、F1@0.5=0.4731；**分类别 AP50：dark_circles=0.334、speckle=0.548**（类不平衡残余，pos_weight=5 未完全消除）。
- 导出（远端）：lora_adapter_dark_circles.pth 43.13MB sha 764fda70…；model_only_dark_circles.pth（merged 408d86cd…）；best_AP50_dark_circles.pth（=ckpt22 1ecf07c5…）。
- 冻结/热切换全 PASS：only-LoRA trainable 10,744,208(1.266%)、language_backbone=0、194 层、switchback max_abs_diff=0.0、GPU 前向 adapter 生效。
- 诚实：enable_segmentation=false → 掩码=base 头参考级（仅框适配器）；val 仅 24 图/91 框、指标方差大；res 1024→1008（SAM3 仅 1008）；GPU1 单卡 4×2 累积（非 DDP）、<1h、无 OOM。
- 状态：execution=succeeded · detection=baseline_only(待 B3 独立) · product=not_ready。

## SKIN-E004 B3 独立验收完成（2026-12-03）
- 候选（ckpt22 适配器）vs base（λ=0）test 12 图/51 框（dc14/sp37）：
  - 框 AP50：cand **0.576** | base 0.128（Δ+0.448，无退化）；per-cat dc=0.122 / sp=0.454。
  - dc：@0.3 cand F1 0.289（R0.857/P0.174）| base 0（0 检出）→ **适配器恢复 dc 检出**。
  - sp：@0.5 F1 0.727 | base 0.264。
  - overall @0.5 F1 0.622 | 0.209。
  - 掩码 IoU/Dice（参考级，base 头）：dc@0.3 0.299/0.451、sp@0.5 0.511/0.649。
  - dc 过填充：5/7 图掩码面积 1.6–5× GT（启发式命中）；质心 6/7 对齐。
- 诚实：掩码=base 头 insufficient_evidence；dc 分数集中 0.3–0.5（≥0.5 R 骤降至 0.071）→ dc 工作阈值建议 ~0.4；dc 要像素分割需 enable_segmentation=true 监督；12 图小样本、dc:sp≈1:2.6、1 零标注图非确认阴性（cand 在其上出 dc12/sp7 计 FP）。
- 修复：evaluator 脚本 2 个 bug（COCO 对象构造 + summarize 前读 stats），非权重/数据问题。
- 状态：execution=succeeded · detection=passed(候选显著优于 base，dc 弱) · mask=insufficient_evidence · product=not_ready。
- 归档（2026-12-03）：SKIN-E004 Phase B 第一轮收束。决策记录 runs/SKIN-E004/decision.md。下次 resume = 改进 dark_circles（enable_segmentation=true 像素监督），需用户确认。

## SKIN-E004 Phase B 第2轮改进方案（2026-12-03，用户指定）
- 数据重传：/root/darkcircles-speckles.ndjson sha 1d0a7437…（101KB）。
- 改进 4 点：
  1. **强制眼周 ROI 裁切**（MediaPipe Face Mesh 478 点，纯 CPU ~5ms）：训练/推理黑眼圈只用眼周 ROI（双眉下缘→颧骨上缘），切掉沙发/头发/衣服背景误报 + 眼周有效分辨率 3×+；推理后上下眼睑关键点生成**眼球/睫毛排除掩码**扣掉眼球睫毛像素。
  2. o2m_weight 2.0 → 0.5~1.0（压 1800+ 候选框乱报）。
  3. pos_weight 5.0 → 3.0（防低对比度敏感肌过度激发）。
  4. min_size 480 → 640；SAM3_LORA_RANK/ALPHA 16/32 → 8/16（87 张小样本防过拟合）。
- 环境：mediapipe 1.2.3 + /tmp/face_landmarker.task 就位。
- 补充：MediaPipe Face Landmarker 用 `huggingface.co/litert-community/MediaPipe-FaceLandmarker`（litert/TFLite 模型）。speckle 默认本轮不重训（沿用 ckpt22），只训 dark_circles 单类（眼周 ROI）——用户未明确，Lead 默认，可纠正。
- 修正：speckle **也分开重训**（非沿用 ckpt22）；数据集重传后为 **146 图**（train105/val27/test14，dc177段/sp491段），已丢弃无五官极端微距图。→ 第2轮 = dark_circles（眼周 ROI）+ speckle（全脸）两类**分别**训单类适配器。
- 补充（speckle 负样本）：数据集现含 **18 张 0-segment 图**（新增泛红/红血丝/红肿痘印图，speckle 留空），用配置里已开启的 `include_negatives: true` 作为 speckle 负样本，惩罚"把发红认成色斑"。当前数据集 sha 1d0a7437…、146 图（train105/val27/test14、dc177段/sp491段）。
- 第2轮超参确认（round1 → round2）：o2m_weight 2.0→0.5~1.0；pos_weight 5.0→3.0；min_size 480→640；SAM3_LORA_RANK/ALPHA 16/32→8/16。include_negatives 已 true 不变。
- 第2轮最终形态：dark_circles（眼周 ROI 单类适配器）+ speckle（全脸单类适配器，含负样本），两类分开训。
- dark_circles 补充：眼周 ROI 裁好后，**OpenCV 对 dark_circles 多边形 GT 做平滑圆角**；**仅 dark_circles 开 enable_segmentation: true**（像素级监督），mask Loss 明确教「眼球像素=0、眼下弯月像素=1」（眼球排除掩码扣 0）。speckle 保持 enable_segmentation: false（框监督）。
- 即：dark_circles 从框检测升级为像素级分割（正对"为什么没像素掩码"与 dc 过填充/涂满）。

## SKIN-E004 R1 眼周 ROI 预处理完成（2026-12-03）
- 人脸检出率 137/146=93.8%；9 无脸图整图兜底（8 张 0-dc 负样本 + pig8 1dc段）。
- 眼周 ROI：spec §3.3 锚点、下界+20%、273/274 合法（1 侧脸 3px 退化跳过）；train195/val50/test28。有效分辨率中位 2.95×（1.6–8.2×）。
- dark_circles GT：fillPoly→morph CLOSE(k5)→Gaussian(7)→thr0.5→裁切→AND ¬眼球排除；GT 变换 IoU 中位 0.998/min 0.970；弯月质心在眼球下方 176/176。
- 眼球/睫毛排除掩码：眼睑 16 点多边形 + dilate 3×3，176/176 覆盖眼球。
- 产物：819 PNG（crops+gt_masks+eye_excl），roi_manifest e37db485…，镜像本地 runs/SKIN-E004/data/roi/。
- MediaPipe：/tmp/face_landmarker.task(64184e22) 功能验证 6/6；HF 官方 sha 不可达（网络 Errno 101）→ 以功能验证为准。
- R2 提示：ROI→1008 约 5× 上采样（需定）；GT ROI PNG→COCO polygons；9 无脸图不进 ROI 训练。

## SKIN-E004 R2 训练完成（2026-12-04）：两路单类适配器 v2
- **dark_circles v2**（眼周 ROI + enable_segmentation=true 像素监督）：best=ckpt30，val AP50 **0.7906**、AP 0.3972、F1@0.5 0.8438、**mask IoU 0.7071**（对比第1轮 dc AP50 0.122 巨幅提升）。
- **speckle v2**（全脸框监督 + 18 负样本）：best=ckpt29，val AP50 **0.5813**、AP 0.2073（对比 0.454 提升）。
- 导出（远端，rank8/alpha16 → trainable 5,372,104=0.637%、194 层、switchback max_abs_diff=0.0）：lora_adapter_dark_circles_v2.pth + lora_adapter_speckle_v2.pth（21.6MB sha 2db61420…）。
- 诚实：min_size=640 实为 inert（square 强制 1008）；SemanticSegCriterion presence_head=false 源码修正；dc 掩码 IoU 0.707 为 trainer 侧参考，待 R3 独立验收。
- 注：trainer 在收尾阶段多次回合中断，speckle finalize 由 Lead 用 e004_r2_finalize.py 补跑完成。

## SKIN-E004 R3 独立验收完成（2026-12-04）：v2 显著优于 round1/base
- **dark_circles_v2**（眼周 ROI + 像素监督，test 28 眼/18 框）：框 AP50 **0.747**（round1 0.061 / base 0）；**掩码 IoU/Dice @0.3 = 0.458/0.575**（round1 0.133/0.183 / base 0，首次训练过的掩码）；多数正眼 IoU 0.52–0.75，弱 45953R(0.119,6.6×过涂)、漏 3 正眼、5 负眼 FP@0.3。
- **speckle_v2**（全脸框监督）：AP50 **0.542**（vs 0.492/0.070）；F1@0.5 0.549；FP@0.5 8（round1 59）。
- **18 负样本 FP（发红不认成色斑）**：sp_v2 2@0.5（round1 122、base 12）→ **显著生效**；残留 1 张口周皮炎图（perioral-dermatitis-141，max0.61）仍误报。
- 结论：v2 vs round1 vs base = improved，无退化。诚实：test 14 图/18 眼/74 框小样本、dc:sp 不平衡、负样本非确认阴性；trainer val mask_iou 0.707 与 test 独立口径 0.458 不同（如实）。
- 产物：runs/SKIN-E004/evaluation/round2/（r3_summary.md + 9 个 json + 脚本 e004_r3_acceptance.py）。

## SKIN-E004 dark_circles 部署配置锁定（2026-12-04，用户指定）
- **模型 = checkpoint_23.pt**（非 ckpt30 best；val 离线口径 F1@0.5 0.8615 / 掩码 IoU 0.668）。
- **阈值 thr = 0.50**（@0.5 P0.849/R0.875，高于 @0.3 的 P0.744）。
- **右眼 ROI 裁切：内眼角（鼻梁侧）多留 10%~15% 边距**（防暗沉延向鼻梁处被裁掉）。
- 含义：部署推理时右眼 ROI bbox 在鼻梁侧方向外扩 10–15%；ckpt23 训练时的 R1 裁切（spec §3.3 + 4% 水平边距）与部署裁切在该侧有偏差 → 部署时以新边距为准（记 train/infer 裁切差异，左眼未指定、沿用原裁切）。

## SKIN-E004 部署口径复核（task-32，2026-12-04）：右眼+15%鼻侧边距净负
- 原 R1 右眼裁切 @0.5：F1 0.625（P0.938/R0.469）、掩码 IoU 0.6129/Dice 0.7349。
- 重裁(+15%鼻侧)：F1 0.4314（P0.579/R0.344）、掩码 IoU 0.6282/Dice 0.7503。
- 结论：多留鼻侧边距使掩码 IoU 微升(+0.015，内眼角暗沉纳入)，但框 F1@0.5 大降(−0.194，鼻侧+7fp、recall−0.125)——**净负**。
- 根因：ckpt23 训练用 R1 紧裁切，推理侧改裁切 → train/infer 失配；原 R1 右眼本就内眼角欠曝光（重裁 GT +2760/+2170px）。
- evaluator 建议：部署沿用 R1 裁切不改（框稳）；要内眼角掩码覆盖应**带新边距重训**，而非改推理裁切。
- 用户拍板：撤销"右眼+10~15%边距"，部署沿用 R1 裁切。最终 dark_circles 部署配置 = **ckpt23 + thr0.5 + R1 原裁切**（框最稳 F1@0.5 0.625）。

## SKIN-E004 speckle ckpt25 评估 + CIELAB A/B（2026-12-04，task-33）
- 三 ckpt（val 27 图/63 speckle 框/15 图有 GT）F1@0.3/F1@0.5/AP50：ckpt20=0.403/0.577/0.567、ckpt25=0.407/0.564/0.568、ckpt28=0.416/0.574/0.577 —— 很接近，ckpt28 略优。
- **CIELAB 泛红过滤 A/B（ckpt25，默认阈值）——负面结论**：滤掉 120 框（3 个真 TP 被误滤、117 个 FP）；P/F1 @0.5 0.611→0.612 / 0.564→0.536（**F1 −0.028 净降**）。说明漏检主要不是"泛红没滤掉"，而是真色斑（多为小框微斑）根本没检到。
- evaluator 建议：ckpt28 略优于 ckpt25/20；CIELAB 后处理默认参数不值得上（净负），要抑泛红误报应换方向（提阈值/训红肿拒绝头），不要在 val 上调 filter 阈值。
- 修复：resolver 重复注册 bug（幂等）。
- 产物：runs/SKIN-E004/evaluation/speckle_ckpt25/（speckle_ckpts_val.json + 6 overlay）。

## 暂停断点（2026-12-04，用户要求）
- task-35（speckle CIELAB v2：深色斑豁免 + 掩码测色 A/B）**阻塞于 GPU 争用**（GPU0/GPU1 被外部任务占满 98–100%），未启动推理。
- 已就绪：e004_speckle_cielab_v2.py（部署 /root/runs/skin-e004/eval_speckle_cielab_v2/，编译通过）；v2 规则 /root/sam3work/cielab_rule_v2.py；离线一致性校验通过（1191 框 0 差异）。
- resume：GPU 空闲后，evaluator 跑「ckpt28 merge + val27 掩码推理（score>=0.5 保留框 SAM3 seg masks）+ 新旧 filter A/B + 3 真色斑核对 + overlay」。
- 用户已确认 task-34 红框是真色斑 → CIELAB 需深色斑豁免（dL>=5.0）+ 掩码测色。
- 暂停（2026-12-04）：GPU 显存轮询/自动开跑任务已停（用户要求）。task-35 保持 pending 待命，修复版脚本（掩码通道 bug 已修）+ maskbug 留档就绪。resume：用户说继续 + GPU 空闲后跑"真掩码测色"的 CIELAB v2 A/B。

## 迁移到新 Docker（2026-12-04）
- SSH 端口 32922→32923；新 hostname 182655e1f436。
- 数据已拷：/root/models/sam3ft/（36GB）+ /root/models/sam3/sam3.pt。
- 环境重建：Miniconda + conda env uly（python3.12 + torch2.9.1+cu128 cuda=True + mediapipe1.2.3 + cv2 5.1.0 + numpy2.5.4 + sam3 editable @ /root/models/sam3ft/code/sam3-main）；系统库 libgl1/libglib2.0-0 补齐。修复：pip freeze 里 sam3 editable 旧路径 + numpy<2 冲突（--no-deps 装 sam3）。
- 新路径：data=/root/models/sam3ft/data/、checkpoints=/root/models/sam3ft/checkpoints/、adapters=/root/models/sam3ft/adapters/、code=/root/models/sam3ft/code/。GPU0/GPU1 空闲。
- 暂停（2026-12-04 下班）：task-35 新机版脚本已就绪（e004_speckle_cielab_v2.py 已改新路径 /root/models/sam3ft、编译通过、27图/63框 valid 重建一致、离线自检 0/63 判定差异、掩码通道 bug 修复已复用）。**未跑 GPU 推理/A/B**。task-35 pending。
- 明天 resume：evaluator 用 /root/miniconda3/envs/uly/bin/python 跑 ckpt28 merge + val27 推理（score>=0.5 SAM3 seg masks）+ 新旧 CIELAB A/B（dL>=5.0 豁免 + 掩码测色）+ 3 真色斑核对 + overlay。

## SKIN-E004 task-35 完成（2026-12-04 新Docker，CIELAB v2 有效）
- 环境修复：cuDNN 误载 cu13(9.26) → 卸全部 nvidia 包 + pytorch 索引重装 torch → cuDNN 91002(9.10 正确)、conv2d bf16 GPU 实测通过。
- A/B @0.5（val 27图/63框）：before F1 0.5739；after_old(框内+旧规则) F1 0.5586(Δ−0.015)；**after_new(掩码测色+v2规则) F1 0.5739(Δ0，不错滤真斑)**；cross_v2_boxinner(新规则+框内) 0.5487 更差。
- **掩码测色是关键**：3 真色斑框内dL vs 掩码dL = berjerawat 2.22→4.68、00190 5.33→12.6、09221 0.82→10.51 → 深色斑豁免(dL≥5.0)对 berjerawat/09221 生效，3 个被旧 filter 误滤的真斑**全部保留**。
- 结论：深色斑豁免有效；掩码测色是决定性（同为 v2 规则，掩码版 F1 0.574 vs 框内 0.549）；新 filter 不再误滤任何真斑。
- 诚实：掩码=base 头参考级、val 选择集、A/B 只在 val。

## SKIN-E004 task-36 完成（2026-12-05 新Docker，speckle ckpt28 清洗后 val 基准 + MediaPipe 人脸椭圆掩码 A/B）
- 目的：用户清洗并重传数据集后，用 ckpt28 在「清洗后新验证集」重跑基准，并挂 MediaPipe 人脸椭圆皮肤掩码剔脖子/背景误报，避免把验证集变干净的涨分误算成模型提升。
- 数据：ndjson sha `ecd444d4cbde574e6aba8082fca806aeb1fa5eda13b7d924c792bcf3396c6091`，val 27 图 / speckle(class=1) 88 段（旧版 63 段）。
- 接手时脚本 `task36_speckle_clean_baseline.py` 有 5 处缺陷，逐一修复：① f-string `\"` 语法错误；② 推理模型 `enable_segmentation=False` 导致 `pred_masks` KeyError → 改 `checkpoint_path=BASE, enable_segmentation=True` + strict=False（仅 segmentation_head.* 可缺失）；③ `eval_preds` 里 `fn` 变量遮蔽（文件名 vs 假阴性计数）；④ MediaPipe `mp_py.Image`/`mp_py.ImageFormat` 用错 → 顶层 `mp.Image`/`mp.ImageFormat`，并补系统库 `libEGL.so.1`(apt libegl1/libgles2)；⑤ **GT 段坐标为归一化[0,1]，`seg_bbox` 未乘图像尺寸 → tp 恒为 0**（关键 bug）。
- 基础设施：SSH 代理（proxy 跳板）间歇断连，两个持久子 Agent（trainer/evaluator）已死；本轮用 `subagent` 新起 evaluator2 独立核查。推理已完成并落盘 `_allpreds_backup.json`（1191 框），用 CPU 恢复脚本 `task36_recover.py` 重算指标，未重复 GPU 推理。
- 指标（ckpt28，清洗后 val 27图/88段，贪心一对一 IoU≥0.5，thr 0.3/0.5）：
  - before @0.5：P 0.731 / R 0.432 / F1 **0.543**（TP38/FP14/FN50）
  - after @0.5（人脸椭圆中心过滤）：P 0.756 / R 0.386 / F1 **0.511**（TP34/FP11/FN54）→ **ΔF1 −0.032 净负**
  - before @0.3：F1 0.462；after @0.3：F1 0.471（Δ+0.009，微弱净益）
  - n_preds_before=1191、n_dropped_by_face_mask=225、n_no_face=3（normal(301)/tumblr_ov7rm75/kering(48)）；6 张 val 图 0 预测（置信度<0.05）。
- 结论：人脸椭圆掩码在 @0.5 **不值得上**——剔 4 真色斑 vs 3 假阳性，F1 净降；脖子/背景误报并非 @0.5 的主要 FP 来源（多数 FP 在脸上）。与 task-32「右眼+15%边距净负」同理：给验证集加过滤不必然涨分。
- 独立核对：evaluator2 用自写 CPU 脚本重算，9 项 checks 全 passed，tp/fp/fn/P/R/F1 与主侧完全一致；verdict.json sha `e011a867f0df7222ffdad13405e61c30bef454c3e2b7250ed8dc2bb829541cea`。
- 残留（非阻断）：训练脚本 F1 的 `if P and R` 会把合法 0.0 判成 null（当前 P,R>0 未触发）；注释仍写「620 segs」应为 88。
- 产物：`/root/models/sam3ft/eval_speckle_clean_baseline/`（speckle_clean_baseline.json sha e9e1ac0b…、raw_predictions.json sha b77d3a66…、_allpreds_backup.json sha bb0ffc92…、evaluator/verdict.json）。
- 状态：execution=succeeded · detection=baseline_only(清洗后新 val 重跑) · product=not_ready。人脸椭圆后处理不建议上；色斑检测改进应另找方向（提阈值/训红肿拒绝头），不在 val 上调 filter。

## SKIN-E004 清洗后标注三项核查（2026-12-05，task-37）
- 对象：清洗后 ndjson `darkcircles-speckles.ndjson` sha `ecd444d4…`（**无独立「清洗后 COCO JSON」**；数据里**无 source_groups/person id 字段**，`source_groups` 只是 `e004_b1_build.py` 从文件名前缀推导的启发式分组）。146 图（train105/val27/test14）、797 段（dc177/sp620）。
- C1 嵌套标注：**残留 1 对**同 class 嵌套（`09419.jpg` train speckle，大框 0.69%图 完整包含小框 0.029%图）→ 未彻底清除；另 5 个面积>5% 巨型框（pig8 17.3%、download-11 13.9%、PAT_966 8.6%、pig8 dc 6.0%、PAT_2046 5.6%）——多为 B2「其余 anomaly 保留」那批。
- C2 退化/越界框：**0 退化、0 越界** → 通过。
- C3 source_groups 切分串库：文件名启发式下 **3 个来源前缀跨 split**（pigmentation 跨三 split、berjerawat/normal 跨 train/val）→ 可判定的「同来源关键词跨 split」存在；但前缀是关键词/类别（pigmentation/berjerawat/normal），**非 person 级**，不能证明或排除同一人头泄漏（B1 已验 0 重复 sha，但同人不同照无法排除）。
- 本地 B1 审计产物（runs/SKIN-E004/data/{source_groups,split_manifest,quarantine_manifest}.json，Dec 3）仍是**旧 127 图版本**，未为清洗后 146 图重建。
- 独立核对：evaluator3 自写脚本，audit_result.json sha `43b303ef…`；execution=succeeded。
- 待用户拍板：① 清掉 09419 嵌套对 + 5 巨型框；② 只清嵌套、保留巨型框；③ 仅记录不改数据。

## SKIN-E004 R3 speckle 重训启动（2026-12-05，task-38，用户指定超参）
- 现象：ckpt28(R2 v2) 在清洗后 val 无掩码基准 before@0.5 F1=0.543 / R=0.432，漏检大量小色斑。
- 假设：低召回主因 pos_weight=3.0 偏低 + min_size=640(square=true 下 inert) 未保住小斑 + o2m 重叠偏移框干扰。
- 用户指定超参（R2→v3）：pos_weight 3.0→**4.5~5.0**；o2m_weight 1.0→**0.5~1.0**；min_size 640（**要求生效**，R2 曾 inert）；lr_lora 1e-4（不变）；batch 8(4×2)（不变）；max_epochs/total_steps/warmup 30/300/30→**25/250/25**；num_train_workers 0→**4**；rank8/alpha16（env，不变）；enable_segmentation=false（不变）。
- 验收：清洗后 val（27图/88段）**不加人脸掩码**，贪心一对一 IoU≥0.5；目标 **R@0.5>0.60、F1@0.5>0.65**（基线 0.543）。上线推理仅 SAM3 原生掩码 + CIELAB v2 零损护栏。
- 入口：R2 config `sam3/train/configs/skin_e004_round2_speckle.yaml` 复制改；`sam3/train/train.py --config`；LoRA env `SAM3_LORA=1 SAM3_LORA_RANK=8 SAM3_LORA_ALPHA=16`；数据重新生成到 `speckle3/`（清洗后 88 val 框）。
- 任务卡：`runs/SKIN-E004/spec/task_skine004_r3_speckle.md`。已派 trainer-r3 子 Agent 执行。

## SKIN-E004 R3 speckle 训练完成（2026-12-05，task-38，假设被证伪）
- execution=succeeded（25ep 全完成、adapter 导出、冻结契约/switchback 全 PASS）；detection=failed；comparison=regressed。
- val 27图/88段 无 face mask 同口径：基线 ckpt28 F1@0.5 **0.543**(R0.432/P0.731/TP38/FP14/FN50)；R3 best ckpt19 F1@0.5 **0.467**(R0.443/P0.494/TP39/FP40/FN49)；final ckpt25 F1 0.462。**R 几乎没动(+0.01)、P 崩塌(FP14→40)、F1 −0.076；目标 R>0.60/F1>0.65 均未达。**
- 关键发现：**min_size=640 并非 inert**（`get_random_resize_scales(1008,640,False)=[640..992]`，square=true 训练多尺度）→ R2「INERT」注释错误，假设②归因不成立；pos_weight=5.0 放大小斑以外候选（FP 崩塌）未换召回。
- 偏离：num_train_workers 4→0（容器 /dev/shm 64MB，batch8 共享内存超限）；装了 gcc+libc6-dev（triton focal-loss JIT 需 C 编译器）。
- 决策：**候选 ckpt19/ckpt25 不替代基线 ckpt28**；保留 ckpt28（thr0.5 无掩码 F1 0.543）。决策见 runs/SKIN-E004/decision_round3.md。
- 下一步候选：回退 pos_weight/o2m 并显式改 sizes；排查 FP 崩塌；或换方向（提阈值/训红肿拒绝头）。

## SKIN-E004 R3 失败归因（2026-12-06，evaluator3，CPU 框级分析）
- 口径复核：ckpt28=TP38/FP14/FN50、ckpt18=TP41/FP43/FN47，与已接受数值一致。
- **Q1 泛红假说被证伪**：R3 新增 29 FP 中泛红=0、正常皮肤=23(79%)、深色斑样=6（其中含 IoU0.3~0.5 定位型「几乎命中」）。→ FP 爆炸是**正常皮肤低置信度小框过检测**，不是「泛红误认成色斑」；「训红肿拒绝头/CIELAB 泛红过滤」方向不成立。
- **Q2 召回天花板不是框太小**：漏检 FN median 面积 0.041% vs 检出 TP 0.042%（同小）。真因=**偏淡/低对比**（FN 暗度 median 0.96 vs TP 1.43，最淡 ΔL −2.47），但 FN 暗度上限 4.72 → 还有够暗色斑被漏，检测有可挖余量，非纯数据天花板。
- R4 方向（证据链）：FP 侧抑制正常皮肤过检测（提 min_score/对比度门槛/负样本加权）；FN 侧针对低对比淡色斑（增强/正样本加权）。与 R3「加重正样本」相反。
- 归因产物：`score/r3_fp_fn_attribution.json` sha `bb0495c0…`。

## SKIN-E004 darkness 可区分性统计（2026-12-06，evaluator3）
- 问题：能否在 CIELAB v2 里加「低对比度正常皮肤剔除」（darkness<1.5 就拒）零成本砍掉正常皮肤误报？
- 结果：**区分不开**。ckpt28 的 38 TP darkness median=1.43、count(≥1.5)=17/38(45%)、count(<1.5)=21(55%)、3 个 TP darkness<0（比皮肤亮）。TP vs 正常皮肤 FP（median 0.94）分布大面积交叠。
- 阈值扫描：t=1.5 会误杀 21/38 TP、仅砍 10/14 FP → 杀掉的正确框比砍掉的误报多，净负。
- 决策：**不加 darkness 低对比剔除**；维持 ckpt28 AP@0.50 + CIELAB v2 泛红兜底（上线推理=SAM3 原生掩码 + CIELAB v2 防敏感泛红零损护栏，不加人脸掩码、不加 darkness 过滤）。
- 产物：`runs/SKIN-E004/evaluation/r3_fp_attribution/darkness_sep.json` sha `6b9a1ec4…`。

## SKIN-E004 封存测试集盲考验收（2026-12-06，task-39）
- 一次性盲考（GPU0，只读，未在 test 调参）。dc=ckpt23@0.5（R1 眼周 ROI，seg=true）、sp=ckpt28@0.5（全脸，box）。
- 结果（test 14 图 / dc18 段 / sp97 段）：
  - dc 框：AP50 0.752、F1@0.5 0.629（vs val 0.625，+0.004 无退化）；**掩码 IoU 0.419（vs 0.613，−0.194 退化）**，主因 4 正眼无预测。
  - sp 框：AP50 0.509、F1@0.5 0.474（vs 0.543，−0.069 退化）；**R 0.43→0.33 召回塌陷**（test 密集小斑：09814 单图 52 框、09606 28 框），P 反升 0.73→0.84。
- 配置不一致（evaluator 发现）：v2 adapter 是从 best 导出（dc=ckpt30、sp=ckpt29），非 ckpt23/ckpt28。
- **用户拍板**：部署权重用 **ckpt23/ckpt28**（锁定配置）；sp 密集小斑召回塌陷**可接受**。→ 放行导出。
- 产物：`runs/SKIN-E004/evaluation/blind_accept/`（blind_accept_result.json sha adb7b6c5…、per_image_predictions.json sha d7648327…）。

## 部署热切换管线改造（2026-12-06/07，方式 A + 5-Stage）
- 按 spec v2「四、方式 A」改造 deploy_api：sam3.pt 唯一底座 + 纯 lora_adapter_*.pth（删 model_only/detector_prefix），sam3_lora 挂 194 层多支路 + 动态 λ（W=base+λ·(α/r)·(B·A)，切换 <1ms）。
- 导出纯 adapter：lora_adapter_dark_circles.pth（ckpt23，sha 29d22749…）、lora_adapter_speckle.pth（ckpt28，sha ec39c4cb…）；黑头复用 r6_ep14（rank16/32，与 dc/sp rank8/16 统一 rank16+零填充，α/r 均 2.0）；switchback max_abs_diff=0。
- 路由/阈值：blackheads 0.55、pustules 0.65、whiteheads/dc/sp/其余 0.50；app.py conf 可选、缺省用 threshold_for_prompt。
- dark_circles：眼周 ROI（MediaPipe 478 点）+ 眼球排除，坐标逆映射。
- CIELAB v2 泛红**剔除**：postprocess.py，掩码测色（inner 掩码中位 + ring 参考环），深色斑 dL≥5.0 豁免、浅色偏红剔除；真实图 09606 冒烟 kept=24/removed=0（零误滤）。
- 缓存铁律：每次切权重后重跑 32 层 ViT，不跨 adapter 复用 backbone_out；「同 adapter 同图多 prompt 浅拷贝复用」优化未做。
- **皱纹 Stage5 缺口**：SegFormer `AmirGenAI/segformer-b01-finetuned-wrinkle` + BiSeNet face-parsing 均因 HF Errno 101 拉不动；路由层（WRINKLE_PROMPTS/四类 ROI 子型）已就位，等用户手动传模型。
- **皱纹 Stage5 落地（2026-12-07）**：HF 镜像 `hf-mirror.com` 可达(200) → 装 transformers 5.26.0（清华 pip 源）+ 落盘 SegFormer 皱纹 `/root/models/segformer-wrinkle/`(53MB) + face-parsing `/root/models/face-parsing/`(323MB, jonathandinu/face-parsing 19 类)。`deploy_api/wrinkle.py` WrinkleSegmenter 实现四类 ROI（鱼尾纹/法令纹/抬头纹/眉间纹，spec §3.3）+ pure_skin_mask 交集 + 坐标逆映射；冒烟 09606 四 ROI 全出、masks(4,1024,1024)、1.70s、无 OOM。
- 剩余收尾缺口：app.py 未接皱纹分派（wrinkle prompt→WrinkleSegmenter）、高对比细线渲染未做（spec §5.2）。
- **deploy_api 5-Stage 全量闭环（2026-12-07）**：app.py 加皱纹分派（wrinkle prompt→WrinkleSegmenter，其余→Sam3Segmenter）+ serve.py 双 segmenter；皱纹高对比细线渲染（skeletonize→黑描边+白细线，thin-line ratio 0.058）；tests 16/16；冒烟 wrinkles 四 ROI 细线 overlay + speckle 红填充白框均正常。剩余仅细线颜色/线宽未按设计稿 UI 调优。
- **皱纹模型两次受阻（2026-12-07）**：① `AmirGenAI/segformer-b01-finetuned-wrinkle` 是退化模型（模型卡自报 eval_mean_iou=0.0、仅训 2.4/5 epoch）→ 弃用；② 换 `rmsandu/ffhq-wrinkle-unet`（U-Net+ResNet50，best IoU 0.3254）但权重 **CC BY-NC-SA 4.0 非商业**，用户要求商用 → **暂停**。皱纹 Stage 5 暂回退到「缺商用可用皱纹模型」，其余管线保持。
- **皱纹改纯 CV 谷线管线（2026-12-07，spec §4.3）**：弃用深度学习模型，`deploy_api/wrinkle.py` 重写为 5 步 CV（六区 ROI + face-parsing 皮肤掩码 7px 内缩 + Lab L/CLAHE + `filters.frangi(sigmas=(1.0,1.5,2.0,3.0), black_ridges=True)` + structure_tensor 方向先验 + 滞后阈值/skeletonize/丢<12px）。冒烟 09606：forehead76/glabellar15/naso_right24/其余0 共 115px；Frangi 线响应 1e-4 vs 圆斑 1e-6（100×），对毛孔/色斑不响应。无模型无 license 问题、CPU 零显存。overlay：runs/SKIN-E004/evaluation/wrinkle_cv_overlay.jpg。
- **皱纹换 Hessian 谷线检测（2026-12-07，用户指定脚本）**：换成多尺度方向性 Hessian（高斯二阶导×s² → l1/l2 → resp=max(0,l1-2max(0,l2)-0.5|min(0,l2)|)），8 区（新增左右眼下）、有效皮肤掩码（face oval 内缩 + 扣眼/眉/唇/鼻，不用 face-parsing）、Lab L+CLAHE+bilateral、动态阈值（floor+p98/p93）+hysteresis+skeletonize+remove_small_objects、sensitivity 参数。重跑 09606：**8/8 区全出、总 737px（vs Frangi 115px，6.4×）**。脚本留档 sam3work/gemini_wrinkle.py sha 4edc67dd…。overlay/heatmap：runs/SKIN-E004/evaluation/wrinkle_hessian_{overlay,heatmap}.jpg。
- **皱纹 v2（2026-12-07，用户优化脚本）**：新增 `extract_clean_curves`（分叉点切断+去闭环+弦弧比过滤+1D 高斯平滑）+ 方向性 MORPH_CLOSE + 外眼角睫毛圆圈排除 + 更严皮肤掩码 + 每区 floor/min_len_rel/min_chord_ratio/close_ksize + polylines LINE_AA 渲染。碎点→光滑曲线（09606：6 曲线/6 区；000004：额头等碎纹归 0）。修 000004 鱼尾纹漏检：根因=MORPH_CLOSE(5,5) 把放射短线并成 blob→分叉切断后短段被 min_len 丢弃；修=crow 区 close_ksize(5,5)→(3,3)+min_len_rel 0.07→0.03，恢复 crow_R2+crow_L4 共 6 条、无睫毛/鬓角误报回潮。三图：09606 6 曲线/777px、09598 8 曲线/854px、000004 9 曲线/1558px。留档 gemini_wrinkle_v2.py sha 26874c6b…。
- **皱纹 v2 性能优化（2026-12-07，用户指定）**：① `extract_clean_curves` 重写为 O(P) 端点直走（删 connectedComponents/邻接表字典，pad+切断分叉点+度=1 端点原地置零追踪，闭环天然跳过）；② 分区循环改 Tight BBox 裁切（`pad=ceil(max_sigma*3)+2` 保高斯核边界，Hessian/skeletonize 只在小框跑）。**无损验证**：09598/000004 逐区逐像素完全一致；09606 6→7 是上轮 crow 修复非优化。**提速**：09606 10s→0.99s、09598 10s→0.43s、000004(3016×4032) 3~5min→6.79s（~30-40×）。wrinkle.py sha 1a08fe79…。
- **皱纹阈值/谷深校验迭代（2026-12-07，用户指定）**：① 阈值先改 median+MAD（去 98.2 分位）→ 过检（27/24/16/50 条）；② 再改**去 CLAHE（原始 L 通道）+ 物理下限（high=floor*1.5/low=floor*0.8）+ 曲线级物理谷深校验 `filter_curves_by_depth`（法线两侧采样 L，median(depth)≥min_depth_L 且两侧都比谷底亮）** + ZONES 加 min_depth_L/调 floor（forehead 2.2/4.5、glabella 2.2/5.5、under_eye 1.8/4.5、crow 2.0/4.5、nasolabial 1.6/5.5）。结果回落（09606 27→6、09598 24→3、000004 16→4、09942 50→18），专杀年轻肌虚线/毛刺；sensitivity 同时作用 floor+min_depth_L，线性温和（09942 s1.0=18→s1.3=21）。wrinkle.py sha 8fd07acf…。
- **上线前 4 工程细节（2026-12-07）**：① segmenter 加 threading.Lock 包 _activate+_run（纵深防御）；② 确认 enable_segmentation=True + speckle 接 filter_speckle_redness；③ dark_circles 无脸→422 不静默回退全脸；④ 皱纹长边缩放 1024（后因缩放差异改回，见下）。17 tests。
- **皱纹去整图缩放 + dark_circles 单眼放宽（2026-12-07）**：① 去掉 scale=1024 整图降采样，改回分区 tight bbox 内原始分辨率 Hessian（000004 恢复 4 条/2313px，09606 不变；耗时 9.64s，因 MediaPipe+bilateral 仍作用于整张 12MP）；② dark_circles `_MIN_ROI 40→30`，单眼可用即正常处理、仅两眼全废才 422，18 tests。
- **多类别并行返回 `/analyze`（2026-12-07）**：新增批量端点，皱纹（CPU 线程）与 SAM3 链（GPU，blackheads→dark_circles→speckle 顺序走同一底座+锁）用 ThreadPoolExecutor 并行，汇合 `{"results":{...}}`；/segment 复用 finalize helper 行为不变。**真机 2.17× 提速**（串行 2.67s→并行 1.23s），21 tests。
- **selfie 分割修头发误检（2026-12-07）**：接入 MediaPipe `selfie_multiclass_256x256.tflite`（Apache 2.0，sha c6748b12…）做皮肤/头发掩码（hair=类1>0.20 外扩、skin=类3>0.45），`valid_skin = valid_skin & face_skin & ~hair_excl`；ImageSegmenter 常驻单例。09886 头发误检 11→6 条清除、09606 无退化。selfie 分割 CPU(XNNPACK) 单图 ~180-220ms，**用户接受**（要 <10ms 需 GPU delegate 与纯 CPU 路径冲突，放弃）。
- **metric 结构输出（2026-12-07）**：`deploy_api/metrics.py` 把 `/analyze` 输出改成同事 8 项里的 5 项（blackhead/wrinkle/speckle/acne/black_rim_of_eye；pore/sensitive/dehydration 不做）metric 结构，`format=metric`（默认）/`format=legacy`。必选字段全填真值；avg_size/max_size_ratio/clustering/symmetry/color_intensity（speckle/blackhead CIELAB）可填；subtypes/oxidation_degree/acne_types/acne_grade/dark_circle_type 等语义分型字段 null+not_supported。severity_grade/density 用可配占位阈值。25 单测 + e2e 09606 4.14s（3~5s 内）。
- **部署收尾（2026-12-07）**：① 部署文档全量重写对齐方式 A（DEPLOY.md/docker-compose/README/requirements/run.sh/serve docstring），清残留 model_only/segformer/face-parsing；② 打包 `/root/weights_bundle/`（deploy_api + 6 权重 symlink + manifest.json 含 sha）；③ 测试 23/23 + e2e 冒烟（/segment 三类 + /analyze all 四类 + 无脸 422）；④ 队列优化 BoundedRequestQueue（FIFO，MAX_QUEUE=32/QUEUE_TIMEOUT=30s，/healthz 暴露 queue_depth，皱纹 CPU 并行）。serve 需 PYTHONPATH=sam3-main。**全线闭环，可上线**。
