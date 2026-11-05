#!/bin/bash
# evaluator: run eval on HELD-OUT test split. Only for final judgement per
# EVALUATION.md; must not be used for tuning. GPU0 only.
# usage: run_eval_test.sh base|ft
set -u
ENV=/root/miniconda3/envs/uly/bin/python
MAIN=/root/sam3-main
LOGBASE=/root/runs/sam3ft-muntrungca-eval
MODE="${1:-base}"
if [ "$MODE" = "base" ]; then
  CFG=configs/mun_trung_ca_eval_test.yaml; OUTDIR=$LOGBASE/test
else
  CFG=configs/mun_trung_ca_eval_test_ft.yaml; OUTDIR=$LOGBASE/test_ft
fi
log(){ echo "[$(date -u +%FT%TZ)] $*"; }

log "=== RUN held-out test ($MODE) cfg=$CFG ==="
rm -rf "$OUTDIR"
cd "$MAIN" && CUDA_VISIBLE_DEVICES=0 nohup $ENV sam3/train/train.py \
  -c $CFG --use-cluster 0 --num-gpus 1 \
  > /root/sam3work/eval_test_$MODE.log 2>&1
rc=$?
log "test($MODE) exit=$rc  tail:"
tail -25 /root/sam3work/eval_test_$MODE.log
ls -la $OUTDIR/dumps/roboflow/mun-trung-ca/ 2>/dev/null
cat $OUTDIR/logs/mun-trung-ca/val_stats.json 2>/dev/null | head -50
exit 0
