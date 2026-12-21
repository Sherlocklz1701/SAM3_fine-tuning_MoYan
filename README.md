# SAM3 皮肤瑕疵分割微调与部署（MoYan）

基于 SAM3 单底座 + 全量 LoRA 热切换的面部皮肤瑕疵分割系统，覆盖**黑头/白头/脓疱、黑眼圈、色斑、皱纹**，并输出结构化检测数据供上游业务使用。

- 底座：唯一一份 `sam3.pt`（3.45GB），常驻显存约 4GB。
- 插件：每类一个独立全量 LoRA（194 层，不冻结 ViT），纯增量文件约 21~43MB。
- 架构规范详见 [sam3_skin_analysis_pipeline_spec.md](sam3_skin_analysis_pipeline_spec.md)。

---

## 1. 模型权重

| 文件 | 用途 | 大小 | 说明 |
| :--- | :--- | :--- | :--- |
| `sam3.pt` | 全局唯一底座 | 3.45GB | 服务启动加载一次 |
| `lora_adapter_r6_ep14.pth` | 黑头/脓疱/白头 | 43MB | rank16/alpha32，AP50=0.720 |
| `lora_adapter_dark_circles.pth` | 黑眼圈 | 21.6MB | ckpt23，rank8/alpha16，seg head=true |
| `lora_adapter_speckle.pth` | 色斑 | 21.6MB | ckpt28，rank8/alpha16，seg head=false |
| `bpe_simple_vocab_16e6.txt.gz` | BPE 词表 | 1.36MB | — |
| `face_landmarker.task` | MediaPipe 478 点 | 3.76MB | 眼周 ROI / 皱纹分区 / 分区归属 |
| `selfie_multiclass_256x256.tflite` | 皮肤/头发分割 | 16.4MB | 皱纹皮肤掩码（Apache 2.0）|

> `model_only_*.pth` / `detector_prefix_*.pth` 已彻底废弃，线上不再读取。

## 2. λ 策略（方式 A：多支路挂载 + 动态改 λ）

统一底座 + N 份纯 LoRA 增量，切换只改 LoRA 支路参数、不重载底座（<1ms）：

```
W = base + λ·(α/r)·(B·A) = base + λ·2.0·(B·A)
```

- `sam3_lora.apply_lora(base, rank, alpha)` 给 194 层（164 线性 + 30 注意力）套 LoRA 支路；
- 所有纯 adapter 预加载进显存 dict；
- 推理时按 prompt 路由到对应 adapter + λ。

路由表：

| prompt | adapter | λ | 阈值 | 预处理/后处理 |
| :--- | :--- | :--- | :--- | :--- |
| `blackheads`（黑头）| blackheads | 1.0 | **0.55** | 鼻孔掩码排除 + max_area/max_side 大框过滤（见下）|
| `pustules`（脓疱）| blackheads | 1.0 | 0.65 | 同上 |
| `whiteheads`（白头）| blackheads | 1.0 | 0.50 | 同上 |
| `dark_circles`（黑眼圈）| dark_circles | 1.0 | **0.50** | 眼周 ROI + 眼球排除；无脸返回 422 提示 |
| `speckle`（色斑）| speckle | 1.0 | **0.50** | 全脸 + SAM3 原生掩码 + CIELAB v2 泛红剔除 |
| `acne`（痤疮）| base | 0 | **0.50** | 纯底座，无 LoRA |
| `wrinkles`（皱纹，或 `crow_feet`/`nasolabial`/`forehead`/`glabellar`）| — | — | — | 纯 CV 谷线管线（Hessian + 物理谷深校验 + 皮肤/头发掩码），非 SAM3 LoRA |

## 3. API 热切换改造与 5-Stage 调度

单底座零重载热切换（方式 A），推理期动态改 λ；5 个 Stage：

| Stage | 路由 | 输出 |
| :--- | :--- | :--- |
| S1 | 纯底座 λ=0 | 鼻孔掩码 / SAM3 原生掩码 / 通用痤疮 |
| S2 | blackheads(0.55)/pustules(0.65)/whiteheads(0.50) | 黑头/白头/脓疱 |
| S3 | dark_circles(0.50) | 眼周 ROI + 眼球排除 |
| S4 | speckle(0.50) | 全脸 + SAM3 原生掩码 + CIELAB v2 泛红剔除 |
| S5 | wrinkles（纯 CV）| 额头/眉间/鱼尾纹/法令纹骨架线条 |

关键工程点：

- **互斥锁**：`_activate + forward` 段加 `threading.Lock`，防并发请求改权重踩踏；SAM3 链串行。
- **缓存铁律**：严禁跨 adapter 复用 `backbone_out`（dc↔sp、与纯底座之间切换必须重跑 ViT）；仅同 adapter 同图多 prompt 才可浅拷贝复用。
- **并行返回**：皱纹（CPU）与 SAM3 链（GPU）在 `/analyze` 内并行，真机约 2.17× 提速。多图时 CPU 侧关键点/皮肤掩码/皱纹/后处理可跨图并行；同一 LoRA、同一 prompt 的多张图一次前向，超过 5 张按块切开。整次多图请求只占 1 个队列槽。
- **黑头后处理**（`filter_blackheads`）：
  1. **鼻孔掩码排除**：正脸用 MediaPipe 鼻部关键点（`129/358/49/279/48/278/64/294/1`）凸包 + dilate 生成鼻孔掩码，框中心落在掩码内或与掩码 IoU>0.30 则丢弃；无整脸（鼻部特写）时用经典 CV 兜底（selfie 皮肤掩码 + Lab L 暗洞检测 + 对称成对），皮肤掩码可靠时才起效，找不到则安全不剔。
  2. **异常大框过滤**：`nose_width = ‖129−358‖`，`max_side = nose_width×0.4`、`max_area = nose_width²×0.08`，超限丢弃；无关键点回退 `max_side ≤ 短边×0.2`、`max_area ≤ 短边²×0.02`。
- **有界队列**：FIFO，`DEPLOY_MAX_QUEUE`(默认 32) 满才拒、`DEPLOY_QUEUE_TIMEOUT`(默认 30s) 超时才 503。`/analyze` 多图等待超时按 `timeout × 图片数` 放宽。

### 端点

- `POST /segment`：单类检测（`file` + `prompt` + 可选 `conf`），保持单图。
- `POST /analyze`：批量多类，`categories` 逗号分隔或 `all`；`format=metric`（默认，结构化指标）或 `format=legacy`（按类别返回）。
  - 旧客户端：单个 `file`。
  - 新客户端：重复字段 `file`，或字段 `files`（多文件）。单次最多 `DEPLOY_MAX_IMAGES`（默认 8）张；缺文件 / 超限 / 任一张空文件、超体积或非图，整请求失败。
  - metric：N 张图返回 `5×N` 条 record，先按 `photo_index`（上传顺序 0..N-1）再按 blackhead → wrinkle → speckle → acne → black_rim_of_eye。单图仍为 5 条且 `photo_index=0`。
  - legacy：单图仍为 `{"results": {category: ...}}`；多图为 `{"results": [{"photo_index": i, "name": filename, "results": {category: ...}}, ...]}`。
  - 同一 prompt 的多张图走 SAM3 batch 前向（每块最多 5 张）；`/segment` 仍是单图。
  - 单张图某一 metric 失败（如黑眼圈无脸）只影响该图该条，其它图继续返回。

## 4. 输出字段（metric 结构）

`/analyze` 默认返回以下 5 项指标的量化结构化数据（每项一条 record）：

| metric | 说明 |
| :--- | :--- |
| `blackhead` | 黑头 |
| `wrinkle` | 皱纹 |
| `speckle` | 色斑 |
| `acne` | 痤疮 |
| `black_rim_of_eye` | 黑眼圈 |

每条 record 的字段：

**必选字段（全部返回）**

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `photo_index` | int | 照片索引（本次请求中的上传顺序，从 0 起）|
| `metric` | string | 上面 5 项枚举 |
| `status` | string | `detected` / `no_detection` / `failed` |
| `count` | int\|null | 检出目标数量 |
| `total_area_ratio` | float\|null | 检出目标总面积 / 有效脸面积（0~1）|
| `regions` | array | `[{"name":"鼻翼","count":8,"density":"dense"}]` |
| `severity_grade` | string\|null | `none`/`mild`/`moderate`/`severe`（占位阈值，可配）|
| `detections` | array | `[{"bbox":[x1,y1,x2,y2],"confidence":0.91,"region":"鼻翼"}]`（归一化 0~1）|
| `overlay_b64` | string\|null | 标注图 Base64 |

**建议字段（能算的返回，检不了的为 null）**

| 字段 | 支持情况 |
| :--- | :--- |
| `avg_size`（tiny/small/medium/large）| ✅ 框面积分层 |
| `max_size_ratio` | ✅ |
| `features.clustering`（scattered/clustered/diffuse）| ✅ |
| `features.symmetry`（unilateral/bilateral）| ✅ |
| `features.color_intensity`（0~1）| ⚠️ speckle/blackhead 用 CIELAB 映射，其余 null |
| `features.inflammation` | ⚠️ 仅 speckle 泛红近似，其余 null |
| `features.texture` | ❌ null |

**各指标额外字段**

| metric | 支持 | 不支持（null + `not_supported`）|
| :--- | :--- | :--- |
| `wrinkle` | `wrinkle_depth`（shallow/moderate/deep）、`wrinkle_types`（鱼尾纹/法令纹/抬头纹/眉间纹）| — |
| `black_rim_of_eye` | `left_degree`/`right_degree`（none/mild/moderate/severe）| `dark_circle_type` |
| `speckle` | `color_intensity` | `subtypes`（雀斑/晒斑/黄褐斑）|
| `blackhead` | — | `subtypes`（开放/闭合）、`oxidation_degree` |
| `acne` | — | `acne_types`、`acne_grade`、`inflammation` |

> 每条 record 带 `not_supported` 数组，列出该 metric 检不了的字段名（对应字段为 null）。`pore`/`sensitive`/`dehydration` 三项 SAM3 无法检测，不输出。

## 5. 部署

见 [deploy_api/deploy/DEPLOY.md](deploy_api/deploy/DEPLOY.md)。核心：`/root/weights_bundle/` 放置 deploy_api 代码 + 上述权重，用 `deploy/run.sh` 常驻，启动需 `PYTHONPATH` 指向 `sam3-main` checkout（`sam3_lora` 非 pip 包）。
