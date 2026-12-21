# 部署步骤（4090）

> 代码目录 `deploy_api/`，推理环境 `python=/root/miniconda3/envs/uly/bin/python`。
>
> **方式 A**：单底座 `sam3.pt` + N 份纯 `lora_adapter_*.pth` 插件（不读任何 `model_only` 整包）。

## 部署布局（bundle 自包含）

**一句话**：`deploy_api` 能跑，靠的是**同目录下这些文件**——搬到哪都必须整包一起搬，不能只搬 `deploy_api/`。

```
<bundle>/
├── deploy_api/                    # 部署代码（app/serve/segmenter/wrinkle/metrics/postprocess）
│   ├── deploy/run.sh              # 常驻启动（自定位 ROOT + 自动加 sam3-main 到 PYTHONPATH）
│   └── tests/
├── sam3-main/                     # SAM3 源码 + LoRA 封装（segmenter 顶层 import 依赖）
│   ├── sam3/                      #   `from sam3 import build_sam3_image_model`
│   └── sam3_lora.py               #   `import sam3_lora`（apply_lora / extract_lora_adapter）
├── sam3.pt                        # 底座（3.45GB）
├── lora_adapter_r6_ep14.pth       # 黑头/白头/脓疱
├── lora_adapter_dark_circles.pth  # 黑眼圈
├── lora_adapter_speckle.pth       # 色斑
├── bpe_simple_vocab_16e6.txt.gz
├── face_landmarker.task           # 黑眼圈 ROI / 皱纹分区
├── selfie_multiclass_256x256.tflite  # 皱纹皮肤掩码
└── uly_env.yml + uly_pip_requirements.txt  # 环境 spec
```

**三条自包含铁律**（违反会「搬走就断」）：

1. **同目录**：上述文件必须和 `deploy_api/` 同处一个 bundle 根，`deploy_api` 靠 `_BUNDLE_DIR`（自己上上级目录）定位它们。
2. **无绝对路径**：代码禁写 `/root/...` `/Users/...`，一律 `_BUNDLE_DIR` 拼接（CI 有 grep 检查拦截）。
3. **跨目录导入靠 sys.path 自定位**：`segmenter.py` 顶层 `import sam3_lora`，而 `sam3_lora.py` 在 `sam3-main/`（deploy_api 的兄弟目录，不在 deploy_api 内）——`segmenter.py` 开头把 `<bundle>/sam3-main` 塞进 `sys.path`，所以**直接 `python -m deploy_api.serve` 也能 import**，不需要手动设 PYTHONPATH。

## 权重清单（bundle 布局）

| 用途 | bundle 内文件名 | 远端真实源路径 | sha256 |
|---|---|---|---|
| 底座（SAM3） | `sam3.pt` | `/root/models/sam3/sam3.pt` | — |
| 黑头/白头/脓疱（r6 ep14, rank16/alpha32） | `lora_adapter_r6_ep14.pth` | `/root/models/sam3ft/adapters/blackheads_r6_ep14/lora_adapter_r6_ep14.pth` | — |
| 黑眼圈（ckpt23, rank8/alpha16） | `lora_adapter_dark_circles.pth` | `/root/models/sam3ft/adapters/deploy_ckpt23_ckpt28/lora_adapter_dark_circles.pth` | `29d22749…` |
| 色斑（ckpt28, rank8/alpha16） | `lora_adapter_speckle.pth` | `/root/models/sam3ft/adapters/deploy_ckpt23_ckpt28/lora_adapter_speckle.pth` | `ec39c4cb…` |
| BPE 词表 | `bpe_simple_vocab_16e6.txt.gz` | `/root/models/sam3ft/code/sam3-main/sam3/assets/bpe_simple_vocab_16e6.txt.gz` | — |
| 人脸关键点（黑眼圈 ROI / 皱纹分区） | `face_landmarker.task` | `/root/models/sam3ft/face_landmarker.task` | — |

> rank 兼容：统一 `apply_lora(rank=16, alpha=32)`，rank8 插件（dc/sp）按 rank 维零填充到 16，数学等价。

## 1. 上传代码

```bash
# 本地（deploy_api 与 sam3-main 同仓库，git clone 即得；或整体 scp）
scp -r deploy_api sam3-main 4090:/root/weights_bundle/
```

> `sam3-main/`（SAM3 源码 + `sam3_lora.py`）与 `deploy_api/` 同仓库、必须同放 bundle 根（见上方「部署布局」）；权重见权重清单表。

## 2. 安装 HTTP 依赖（一次性）

```bash
ssh 4090 '/root/miniconda3/envs/uly/bin/pip install fastapi "uvicorn[standard]" python-multipart'
```

CV 依赖（scipy / scikit-image / opencv-python / mediapipe）已在 4090 的 uly 环境，无需重装。

## 2b. 从零装环境（干净 venv，不依赖 uly）

> 一键脚本见 [`deploy/install.sh`](install.sh)，正确顺序（torch 必须最后装 + pin 死）。已验证可起 API 跑全端点。

```bash
bash deploy_api/deploy/install.sh /root/uly_test_venv /root/miniconda3/envs/uly/bin/python
```

关键点（踩过的坑）：
1. **别 `pip install -e sam3`**：会拉 `torchvision→torch 2.15`（CUDA 13.2，驱动太老 cuda=False）。sam3 传递依赖手动列：`timm tqdm ftfy==6.1.1 regex iopath huggingface_hub hydra-core omegaconf einops fvcore fairscale yacs pycocotools psutil 'setuptools<81' pandas numba decord python-rapidjson submitit tensorboard torchmetrics zstandard`。
2. **torch 最后装 + pin 死**：`torch==2.9.1+cu128`（覆盖上面 timm/fvcore 拉上来的 2.15）。
3. **torchvision 别卸**：`sam3/model/decoder.py` 要 `torchvision.ops.roi_align`，装 `torchvision==0.24.1+cu128`（匹配 torch 2.9.1）。
4. **setuptools<81**：`sam3/model_builder.py` 要 `pkg_resources`，py3.12 venv 不内置、setuptools>=81 已移除它。
5. sam3/sam3_lora 靠 `segmenter.py` 的 sys.path 自定位（`<bundle>/sam3-main`），需 `ln -s` 到真实源码；**不 `pip install -e sam3`**。

## 3. 配置密钥

```bash
ssh 4090 'cat > /root/weights_bundle/deploy_api/.env <<EOF
DEPLOY_API_KEY=<换成真实密钥>
EOF
chmod 600 /root/weights_bundle/deploy_api/.env'
```

`.env` 已 `.gitignore` 忽略，绝不提交真实密钥。

## 4. 冒烟（先手动跑，验证模型能加载）

```bash
# 所有权重默认都指向 bundle 内（_BUNDLE_DIR），直接跑、无需传任何 flag
ssh -t 4090 'cd /root/weights_bundle && DEPLOY_API_KEY=smoke /root/miniconda3/envs/uly/bin/python -m deploy_api.serve --host 127.0.0.1 --port 8000'
```

另开终端：

```bash
ssh 4090 'curl -s http://127.0.0.1:8000/healthz'
# 单类端点（SAM3 链）
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "prompt=blackheads" -F "file=@/path/to/skin.jpg" http://127.0.0.1:8000/segment'
# 皱纹端点（纯 CV，CPU）
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "prompt=wrinkles" -F "file=@/path/to/skin.jpg" http://127.0.0.1:8000/segment'
# 批量并行端点（皱纹 CPU 与 SAM3 GPU 重叠；单图）
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "categories=speckle,wrinkles" -F "file=@/path/to/skin.jpg" http://127.0.0.1:8000/analyze'
# 多图：重复 file，或改用 files 字段；metric 默认返回 5×N 条
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "categories=all" -F "file=@/path/to/a.jpg" -F "file=@/path/to/b.jpg" http://127.0.0.1:8000/analyze'
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "format=legacy" -F "files=@/path/to/a.jpg" -F "files=@/path/to/b.jpg" http://127.0.0.1:8000/analyze'
```

## 5. 常驻（容器无 systemd → nohup + 自动重启循环）

这台 4090 是 **Docker 容器**（PID 1 为 `docker-init`，无 systemd/supervisord），用 `nohup` 脱离 SSH 会话 + `run.sh` 崩溃自动重启。

```bash
# 启动（会先等模型加载 ~40s，之后 /readyz 才就绪）
ssh 4090 'nohup bash /root/weights_bundle/deploy_api/deploy/run.sh > /root/weights_bundle/deploy_api/serve.log 2>&1 &
sleep 1; cat /root/weights_bundle/deploy_api/serve.pid 2>/dev/null'

# 停止
ssh 4090 'bash /root/weights_bundle/deploy_api/deploy/stop.sh'

# 查看日志 / 状态
ssh 4090 'tail -f /root/weights_bundle/deploy_api/serve.log'
```

> ⚠️ 限制：进程在 SSH 断开后仍存活、崩溃后自动重启；但**容器整体重启时不会自启**（容器启动命令固定为 `tail -f /dev/null`）。容器重启后需重跑上面启动命令，或把 `run.sh` 加进容器的启动脚本。

## 6. 对外暴露 + HTTPS（宿主机侧，需 docker/host 权限）

> 完整可复用模板见 [`host/`](host/)：`docker-compose.yml` + `nginx.conf` + `README.md`（API 容器化 + nginx 自动 HTTPS + 健康检查 + 崩溃自启）。

服务绑定 `0.0.0.0:8000`（容器内所有接口）。客户端要够到它，需在**宿主机**发布端口并反代（API key 不能明文过网，务必上 HTTPS）：

```bash
# 宿主机：发布端口（重启容器时加 -p 8000:8000，或改 docker compose）
docker run ... -p 8000:8000 ...

# 宿主机：nginx 反代，终结 HTTPS + 保留 X-API-Key 头
```

```nginx
# 单图默认 client_max_body_size 25m、proxy_read_timeout 120s。
# 多图时按张数放大：体积约 25m×N（每张仍受 DEPLOY_MAX_BYTES 限制），
# /analyze 读超时建议 ≥ 120s×N，避免 3~5 张图被网关先断开。
client_max_body_size 25m;
location /segment/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header X-API-Key $http_x_api_key;
    proxy_read_timeout 120s;
}
location /analyze/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header X-API-Key $http_x_api_key;
    proxy_read_timeout 120s;
}
```

## 关键行为说明

- **推理互斥锁**：`Sam3Segmenter` 用 `threading.Lock` 包住 `_activate + _run` 前向，多类别切换同一底座天然串行；app 层另有队列 `Semaphore(1)` 做 SAM3 串行（纵深防御）。
- **`/analyze` 多图**：一次请求可上传多张（重复 `file` 或 `files`，默认最多 8 张），占 1 个队列槽。CPU 侧关键点、皮肤掩码、皱纹与后处理可跨图并行；MediaPipe 单例调用加锁。同一 prompt 的 SAM3 多图一次前向，每块最多 5 张，不跨 adapter 复用 backbone。`photo_index` 为上传顺序索引。队列等待超时按图片数放宽。
- **dark_circles 单眼兜底**：MediaPipe 检出脸且至少一只眼能构造合法 ROI（`_MIN_ROI=30`）即正常处理该眼；**确实无可用眼**才返回 HTTP 422（`detail="未检测到清晰眼部，请正对镜头"`），不回退全脸。
- **speckle CIELAB v2**：SAM3 原生掩码约束 + 泛红剔除（深色斑豁免），在 `/segment` 与 `/analyze` 的 speckle 分支都走同一后处理。
- **皱纹纯 CV**：多尺度方向性 Hessian 谷线 + 物理谷深校验（`filter_curves_by_depth`），CPU 无模型，分区 tight-bbox 提速。
