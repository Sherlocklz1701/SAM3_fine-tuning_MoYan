#!/usr/bin/env bash
# 从零装推理环境（不依赖 uly 环境，不 pip install -e sam3）。
# 正确顺序：HTTP/CV -> sam3 传递依赖 -> torch 最后 pin 死 -> torchvision 匹配版本。
# 用法：bash install.sh [venv路径] [uly_python路径]
set -euo pipefail

VENV="${1:-/root/uly_test_venv}"
ULY_PY="${2:-/root/miniconda3/envs/uly/bin/python}"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

# sam3 传递依赖（手动列，别 pip install -e sam3，会拉 torch 2.15 + torchvision 0.29 冲突）
# 实测逐项补齐：timm/tqdm/ftfy/regex/iopath/huggingface_hub（sam3 pyproject 主依赖）
# + hydra-core/omegaconf/einops/fvcore/fairscale/yacs（sam3 代码 import）
# + pycocotools/psutil（sam3 coco_json_loaders / video_predictor import）
# + setuptools<81（提供 pkg_resources，py3.12 venv 不内置、新版 setuptools 已移除）
# + pandas/numba/decord/python-rapidjson/submitit/tensorboard/torchmetrics/zstandard（sam3 其余 import）
SAM3_DEPS="timm tqdm ftfy==6.1.1 regex iopath huggingface_hub hydra-core omegaconf einops fvcore fairscale yacs pycocotools psutil 'setuptools<81' pandas numba decord python-rapidjson submitit tensorboard torchmetrics zstandard"

echo "=== 1. venv ==="
rm -rf "$VENV"
"$ULY_PY" -m venv "$VENV"
"$VENV/bin/pip" install -U pip

echo "=== 2. HTTP + CV ==="
"$VENV/bin/pip" install fastapi "uvicorn[standard]" python-multipart pillow numpy scipy scikit-image opencv-python mediapipe

echo "=== 3. sam3 传递依赖 ==="
"$VENV/bin/pip" install $SAM3_DEPS

echo "=== 4. torch 最后 pin 死（覆盖上面 timm/fvcore 拉上来的 torch 2.15）==="
"$VENV/bin/pip" install "torch==2.9.1+cu128" --index-url "$TORCH_INDEX" || \
  "$VENV/bin/pip" install "torch==2.9.1+cu128" --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/

echo "=== 5. torchvision 匹配版本（别卸！sam3 decoder 要 torchvision.ops.roi_align）==="
"$VENV/bin/pip" install "torchvision==0.24.1+cu128" --index-url "$TORCH_INDEX" || \
  "$VENV/bin/pip" install "torchvision==0.24.1+cu128" --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128/

echo "=== 6. 验证 torch + cuda + 关键 import ==="
"$VENV/bin/python" -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__); assert torch.__version__.startswith('2.9.1'), torch.__version__; assert torch.cuda.is_available(), 'cuda not available'; print('cuda OK', torch.cuda.get_device_name(0))"
"$VENV/bin/python" -c "import pkg_resources; from torchvision.ops.roi_align import RoIAlign; from pycocotools import mask; import psutil; print('deps OK')"

echo "=== INSTALL_DONE ==="
