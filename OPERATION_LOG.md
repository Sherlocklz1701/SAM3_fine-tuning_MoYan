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
