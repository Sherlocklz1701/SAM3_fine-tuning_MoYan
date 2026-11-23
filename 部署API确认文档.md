# 部署 API 确认文档（SAM3FT-001 推理服务）

版本：0.1（草案）· 日期：2026-11-23 · 状态：**方案已对齐，尚未动手改脚本**

> 本文档是 `/zh-grill-with-docs`（grilling + domain-modeling）的产物，记录与用户达成的共同理解。
> 目标服务器：SSH `4090`（`192.168.1.2:32922`，经 `proxy` 跳板），双卡 RTX 4090 ×2（24GB）。

---

## 1. 目标

把 `/root/weights_bundle/` 里的批处理 CLI `deploy_segment.py`，重写/新增为一个**常驻的 HTTP 推理 API**，供公司内部使用：客户把图片发给「客户端」，客户端/编排层调用本 API 得到分割产物，再交给公司内部 **LLM（多模态）** 做下游分析。

模型：SAM3 base + r6-ep14 LoRA（黑头/脓疱/白头 域内 λ=1.0，其余 λ=0.1）。

## 2. 术语（glossary，避免混淆）

| 术语 | 定义 |
|---|---|
| **检测/分割** | 本 4090 上 SAM3 模型做的事，产出框 + 分数 + 数量 + 掩码。 |
| **分析** | 内部 LLM 拿到检测/分割产物后做的下游推断（结论/报告/建议），**不在本 API 内完成**。 |
| **客户端 / 编排层** | 调用本 API 的一方（公司自研应用/编排层）；模型只在服务器跑。 |
| **λ 策略** | `W = base + λ·(LoRA合并 − base)`；`prompt ∈ {blackheads, pustules, whiteheads}` → λ=1.0，否则 λ=0.1。 |
| **域内 / 域外** | 域内 = 黑头/脓疱/白头（满 LoRA）；域外 = 其它内容（保守 0.1）。 |
| **参考级掩码** | LoRA 为纯框训练，掩码由 base 未训练分割头产出，`mask_quality=insufficient_evidence`，不得用于像素级计量。 |

## 3. 已核实的服务器事实

- SSH `4090` 可连通，`hostname=04578d3a0e1d`，GPU = `NVIDIA GeForce RTX 4090, 24564 MiB` ×2。
- `/root/weights_bundle/` 内容：
  - `sam3.pt`（base，3.45GB）
  - `detector_prefix_r6_ep14.pth`（λ=1.0 主权重，3.36GB）
  - `model_only_r6_ep14.pth`（标准键，3.36GB，λ 混合计算用）
  - `lora_adapter_r6_ep14.pth`（LoRA 增量，43MB）
  - `MANIFEST.json` / `LORA_POLICY.json` / `README.md` / `deploy_segment.py`（现有 CLI）
  - `sam3ft_weights_r6_ep14.tar`（10.22GB 打包）
- 推理环境：`python=/root/miniconda3/envs/uly/bin/python`，torch 2.9.1+cu128，PIL，numpy，sam3。

## 4. 决策清单（Q1–Q13，全部已确认）

| # | 决策 | 结论 |
|---|---|---|
| Q1 | 调用方形态 | 公司自研应用/编排层，模型只在 4090 服务器跑 |
| Q2 | 框架 | FastAPI + uvicorn，跑在 `uly` conda 环境 |
| Q3 | 输入契约 | `POST /segment`，`multipart/form-data`（`file` + `prompt`），服务端限尺寸 |
| Q4 | 输出内容 | 检测结论（框+分数+数量）+ 掩码图，消费方 = 内部 LLM |
| Q5 | 单提示 vs 多类别 | 先单 prompt 端点，多类别批量后补 |
| Q6 | 鉴权 | 至少 API Key（`X-API-Key` 头），公网再上 HTTPS |
| Q7 | 部署 | systemd 常驻 uvicorn，模型启动加载一次，nginx 反代 |
| Q8 | LLM 形态 | **多模态**（能读图） |
| Q9 | 图交付方式 | overlay 图 base64 内嵌 JSON，最长边 ≤1024、JPEG q85 |
| Q10 | 调用链 | 编排层调 API；FastAPI 自带 OpenAPI，LLM agent 可直接当工具用 |
| Q11 | 同步 vs 异步 | **同步**（单图单 prompt，约 1–2 秒直接返回） |
| Q12 | 并发/GPU | **串行化**：单 GPU worker + 互斥锁；忙时最多等 50ms，仍忙返回 503（不无限排队） |
| Q13 | 边界值 | 见下 |

## 5. 边界值（Q13，默认确认）

- 图片体积上限：**20 MB/张**，超限 `413`。
- overlay：**最长边 ≤1024、JPEG q85**，base64 内嵌。
- 监听：**`127.0.0.1:8000`**，nginx 反代。
- 端点：`POST /segment`（推理）、`GET /healthz`（存活）、`GET /readyz`（模型已加载）。
- API Key：`X-API-Key` 头，密钥放配置文件/环境变量。

## 6. 输出 JSON（已实现，单图扁平对象）

```jsonc
{
  "prompt": "blackheads",
  "lambda": 1.0,
  "lambda_reason": "in-domain -> full LoRA",
  "conf": 0.55,
  "mask_quality": "insufficient_evidence",   // 参考级掩码，无像素 GT
  "caveat": "masks are reference-level ...; out-of-domain prompt -> lambda=0.1 ...",
  "name": "skin.jpg",
  "size": [1024, 768],
  "n_ge_conf": 3,
  "boxes": [[x0,y0,x1,y1], ...],
  "scores": [0.81, 0.76, 0.60],
  "overlay_b64": "<base64 JPEG, 最长边<=1024, q85>"
}
```

## 7. 诚实边界（写入响应与文档）

- 掩码为**参考级**（base 未训练分割头，无像素 GT），不得算 IoU/Dice/面积。
- dark circles：任意 λ 均 0 激活，当前模型族不可分割 → 返回空结果并如实说明。
- acne 等域外：仅低置信弱迁移，λ=0.1 是保守默认，不代表可靠分割。

## 8. 下一步（已实现，待启用 systemd）

- [x] 新增 `deploy_api/` 包（`app.py` + `segmenter.py` + `lam_policy.py` + `serve.py` + tests）。
- [x] 在 4090 上冒烟通过（λ=1.0 黑头 32 检出 / λ=0.1 acne / 401 / healthz / readyz）。
- [ ] 启用 systemd 常驻 + nginx 反代（见 `deploy_api/deploy/DEPLOY.md`）。

> **实现说明（T1 取舍）**：`segmenter.py` 是从现有 `deploy_segment.py` **适配重写**的可复用推理核心，而非把 CLI 改为 import 它——现有 CLI 未动（保持可独立运行的工作参考）。代价是两份推理逻辑（λ 混合 / 权重加载）会随维护漂移；若之后要收敛，可把 CLI 改成 import `deploy_api.segmenter`。
