#!/bin/bash
# evaluator: run finetuned-weight eval on valid after base-valid finishes (GPU0 only).
# Uses dedicated config mun_trung_ca_eval_val_ft.yaml (ft ckpt, logdir .../valid_ft).
set -u
ENV=/root/miniconda3/envs/uly/bin/python
MAIN=/root/sam3-main
LOGBASE=/root/runs/sam3ft-muntrungca-eval
CFG=configs/mun_trung_ca_eval_val_ft.yaml
OUTDIR=$LOGBASE/valid_ft
BASE_STATS=$LOGBASE/valid/logs/mun-trung-ca/val_stats.json

log(){ echo "[$(date -u +%FT%TZ)] $*"; }

log "waiting for base-valid eval to finish ($BASE_STATS exists)..."
n=0
while :; do
  if [ -f "$BASE_STATS" ]; then
    log "base val_stats present -> base done"
    break
  fi
  sleep 60
  n=$((n+1)); [ $n -gt 120 ] && { log "timeout waiting for base"; exit 4; }
done
sleep 20

CKPT=/root/runs/sam3ft-muntrungca/checkpoints/checkpoint.pt
if [ ! -f "$CKPT" ]; then
  log "ERROR: checkpoint not found: $CKPT"; exit 5
fi
log "checkpoint: $CKPT"
sha256sum "$CKPT"
rm -rf "$OUTDIR"
log "=== RUN ft-valid ==="
cd "$MAIN" && CUDA_VISIBLE_DEVICES=0 nohup $ENV sam3/train/train.py \
  -c $CFG --use-cluster 0 --num-gpus 1 \
  > /root/sam3work/eval_ft_valid.log 2>&1
rc=$?
log "ft-valid exit=$rc  tail:"
tail -25 /root/sam3work/eval_ft_valid.log
ls -la $OUTDIR/dumps/roboflow/mun-trung-ca/ 2>/dev/null
cat $OUTDIR/logs/mun-trung-ca/val_stats.json 2>/dev/null | head -50
exit 0
