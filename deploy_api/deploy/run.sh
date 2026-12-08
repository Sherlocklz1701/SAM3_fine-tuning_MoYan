#!/usr/bin/env bash
# 常驻启动脚本（无 systemd 的容器环境）：前台循环，用 nohup 调用本脚本以脱离 SSH 会话。
# 自定位 bundle 目录（本脚本位于 <bundle>/deploy_api/deploy/run.sh，bundle 根 = ../..）。
# 启动：nohup bash <bundle>/deploy_api/deploy/run.sh > <bundle>/deploy_api/serve.log 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STOP_FLAG="$ROOT/deploy_api/.stop"
cd "$ROOT"

# 强制单卡：SAM3 在多卡可见时会跨卡分摊，autocast 只在单卡生效导致 bf16/fp32 dtype 报错。
# 默认 GPU 0，可用 CUDA_VISIBLE_DEVICES=1 覆盖到别的空闲卡。
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# python 解释器：优先 PYTHON_BIN，其次 4090 的 uly 环境，最后回退 PATH 里的 python
if [ -n "${PYTHON_BIN:-}" ]; then
  : # 使用显式指定的 PYTHON_BIN
elif [ -x "/root/miniconda3/envs/uly/bin/python" ]; then
  PYTHON_BIN="/root/miniconda3/envs/uly/bin/python"
else
  PYTHON_BIN="python"
fi

# sam3 / sam3_lora 源码在 bundle 内，加入 PYTHONPATH（自定位，随 bundle 搬走仍有效）
export PYTHONPATH="$ROOT/sam3-main${PYTHONPATH:+:$PYTHONPATH}"

rm -f "$STOP_FLAG"

if [ -f "$ROOT/deploy_api/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/deploy_api/.env"
  set +a
fi

while true; do
  "$PYTHON_BIN" -m deploy_api.serve \
    --host 0.0.0.0 --port 8000 \
    --base "$ROOT/sam3.pt" \
    --adapter-blackheads "$ROOT/lora_adapter_r6_ep14.pth" \
    --adapter-dark-circles "$ROOT/lora_adapter_dark_circles.pth" \
    --adapter-speckle "$ROOT/lora_adapter_speckle.pth" \
    --bpe "$ROOT/bpe_simple_vocab_16e6.txt.gz" \
    --face-landmarker-task "$ROOT/face_landmarker.task"
  rc=$?
  echo "[$(date '+%F %T')] serve exited rc=$rc" >> "$ROOT/deploy_api/serve.log"
  if [ -f "$STOP_FLAG" ]; then
    echo "[$(date '+%F %T')] stop flag set, exiting" >> "$ROOT/deploy_api/serve.log"
    break
  fi
  echo "[$(date '+%F %T')] restart in 5s" >> "$ROOT/deploy_api/serve.log"
  sleep 5
done
