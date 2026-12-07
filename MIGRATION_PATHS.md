# 新 Docker 迁移数据清单（MIGRATION_PATHS）

> 用途：让同事把 4090 上的全部必需数据/模型/代码/环境拷贝到新 Docker。
> 生成：2026-12-04。数据机 SSH 别名 `4090`（经 proxy 跳板）。

## A. 模型权重（.pth，大文件）

| 路径 | 大小 | 用途 |
|---|---|---|
| `/root/models/sam3/sam3.pt` | 3.3GB | SAM3 唯一底座（sha `9999e234…`） |
| `/root/runs/sam3ft-muntrungca_lora_r6/final/current_r6_ep14/` | 6.4GB | 黑头 r6-ep14 适配器族（detector_prefix/model_only/lora_adapter/CURRENT_WEIGHT.json） |
| `/root/runs/skin-e004/train/round2/darkcircles/final/` | 6.4GB | 黑眼圈 v2 适配器族（lora_adapter_dark_circles_v2.pth 等） |
| `/root/runs/skin-e004/train/round2/speckle/final/` | 6.4GB | 色斑 v2 适配器族（lora_adapter_speckle_v2.pth 等） |

### 指定 checkpoint（各 3.4GB，别整目录拷——每目录 99GB）
- **darkcircles**：`checkpoint_23.pt`（部署锁定）、`checkpoint_30.pt`（best）
- **speckle**：`checkpoint_20.pt`、`checkpoint_25.pt`、`checkpoint_28.pt`（如需再加 29/30）
- 路径：`/root/runs/skin-e004/train/round2/{darkcircles,speckle}/checkpoints/`

## B. 数据集

| 路径 | 大小 | 说明 |
|---|---|---|
| `/root/darkcircles-speckles.ndjson` | 100KB | 标注，sha `1d0a7437…`（146 图，semantic segments） |
| `/root/runs/skin-e004/data/images/` | 127MB | 146 张原图 |
| `/root/runs/skin-e004/data/roi/` | — | 眼周 ROI 裁切 + gt_masks + eye_excl_masks（819 PNG + `roi_manifest.json` + `sha256sum_roi.json`） |
| `/root/runs/skin-e004/data/darkcircles-speckles/test/_annotations.coco.json` | — | COCO 测试注解 |
| `/tmp/face_landmarker.task` | 3.75MB | MediaPipe Face Landmarker 模型（sha `64184e22…`） |

## C. 代码 / 脚本

| 路径 | 大小 | 说明 |
|---|---|---|
| `/root/sam3-main/` | 89MB | SAM3 源码（含 `sam3/train/`、`sam3/model/` 等） |
| `/root/sam3work/` | 9.4GB | 脚本 + 历史输出。**关键脚本**：`cielab_redness_filter.py`、`cielab_rule_v2.py`、`e004_r2_finalize.py`、`e004_speckle_ckpt_eval.py`、`e004_speckle_ckpt28_vis.py`、`finalize_lora.py`、`merge_ckpt_ep.py` 等 |
| `/root/runs/skin-e004/eval_speckle_cielab_v2/` | — | CIELAB v2 评估脚本（`e004_speckle_cielab_v2.py`，已部署、编译通过） |

## D. 运行环境

| 路径 | 大小 | 说明 |
|---|---|---|
| `/root/models/sam3ft/env/uly_env.yml` | 6KB | conda 环境 spec（208 行，`conda env create -f uly_env.yml` 重建） |
| `/root/models/sam3ft/env/uly_pip_requirements.txt` | 3.5KB | pip 依赖清单（176 行，`pip install -r`） |
| `/root/miniconda3/envs/uly/` | 11GB | 完整 conda 环境（可选整体拷贝；spec 重建更可靠） |

关键版本：torch 2.9.1+cu128、mediapipe 1.2.3、opencv 5.1.0、numpy 2.5.4、hydra 1.3.8。
**sam3 导入**：`sam3` 包来自 `code/sam3-main/`，运行前需 `export PYTHONPATH=/root/models/sam3ft/code/sam3-main`（或把该路径加入环境）。

## 体积提示（省空间）
- `SKIN-E004` 总 337GB，其中 **checkpoints 占 198GB（darkcircles 99G + speckle 99G）** → 只拷上面列的几个 checkpoint（约 20GB）。
- `sam3work/` 9.4GB 大半是历史输出，只要 `.py` 脚本 + 必要的 eval 目录即可。
- `miniconda3/envs/uly/` 11GB 可整体拷贝，或在新 Docker 按依赖清单重建。

## 当前待续任务（task-35：speckle CIELAB v2 深色斑豁免 + 掩码测色 A/B）
在新 Docker 上需要：A（speckle ckpt28）+ B（ndjson / images / roi / coco / face_landmarker）+ C（sam3-main + sam3work 脚本 + eval_speckle_cielab_v2）+ D（uly 环境）。

## 关键 sha（迁移后校验用）
- sam3.pt：`9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`
- darkcircles-speckles.ndjson：`1d0a7437ea4ecb6879066aeff1e794d7733dc886d78fe15477936694b1416b7f`
- lora_adapter_dark_circles_v2.pth：见 `round2/darkcircles/final/finalize_darkcircles.json`
- lora_adapter_speckle_v2.pth：`2db61420c45ef1c815a4965f4df737b2550a643f7771aa711ddf277e9c72b12f`
- face_landmarker.task：`64184e22…`（以远端 sha256sum 为准）
