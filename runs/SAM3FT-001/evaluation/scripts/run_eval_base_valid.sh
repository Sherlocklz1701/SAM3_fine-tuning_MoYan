#!/bin/bash
# evaluator: wait for SAM3FT-001 training to finish on GPU0, then run base zero-shot
# eval on valid. Uses dedicated config mun_trung_ca_eval_val.yaml (base ckpt, logdir .../valid).
# GPU0 only; does NOT touch GPU1.
set -u
ENV=/root/miniconda3/envs/uly/bin/python
MAIN=/root/sam3-main
LOGBASE=/root/runs/sam3ft-muntrungca-eval
CFG=configs/mun_trung_ca_eval_val.yaml
OUTDIR=$LOGBASE/valid

log(){ echo "[$(date -u +%FT%TZ)] $*"; }

log "running base-valid directly (training already ended)"
rm -rf "$OUTDIR"
log "=== RUN base-valid ==="
cd "$MAIN" && CUDA_VISIBLE_DEVICES=0 nohup $ENV sam3/train/train.py \
  -c $CFG --use-cluster 0 --num-gpus 1 \
  > /root/sam3work/eval_base_valid.log 2>&1
rc=$?
log "base-valid exit=$rc  tail:"
tail -25 /root/sam3work/eval_base_valid.log
ls -la $OUTDIR/dumps/roboflow/mun-trung-ca/ 2>/dev/null
cat $OUTDIR/logs/mun-trung-ca/val_stats.json 2>/dev/null | head -50
exit 0
