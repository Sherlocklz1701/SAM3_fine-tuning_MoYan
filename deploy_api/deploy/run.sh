#!/usr/bin/env bash
# 常驻启动脚本（无 systemd 的容器环境）：前台循环，用 nohup 调用本脚本以脱离 SSH 会话。
# 自定位 bundle 目录（本脚本位于 <bundle>/deploy_api/deploy/run.sh，bundle 根 = ../..）。
# 启动：nohup bash <bundle>/deploy_api/deploy/run.sh > <bundle>/deploy_api/serve.log 2>&1 &
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STOP_FLAG="$ROOT/deploy_api/.stop"
cd "$ROOT"

# python 解释器可覆盖：PYTHON_BIN=/path/to/python bash deploy_api/deploy/run.sh
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/uly/bin/python}"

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
