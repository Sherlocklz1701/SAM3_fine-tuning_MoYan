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
