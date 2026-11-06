#!/bin/bash
# round2-eval2 GPU runners (run AFTER trainer task-5 notifies; confirm GPU0 free first).
# Usage: run_eval_round2.sh <valid_base|valid_ft|test_ft|test_base>
set -e
MODE=$1
case $MODE in
  valid_base) CFG=configs/mun_trung_ca_eval_val_round2_base.yaml; LOG=/root/sam3work/eval_r2_valid_base.log
     OUT=/root/runs/sam3ft-muntrungca-eval/round2/valid_base ;;
  valid_ft)   CFG=configs/mun_trung_ca_eval_val_round2_ft.yaml;  LOG=/root/sam3work/eval_r2_valid_ft.log
     OUT=/root/runs/sam3ft-muntrungca-eval/round2/valid_ft ;;
  test_ft)    CFG=configs/mun_trung_ca_eval_test_round2_ft.yaml; LOG=/root/sam3work/eval_r2_test_ft.log
     OUT=/root/runs/sam3ft-muntrungca-eval/round2/test_ft ;;
  test_base)  CFG=configs/mun_trung_ca_eval_test_round2_base.yaml; LOG=/root/sam3work/eval_r2_test_base.log
     OUT=/root/runs/sam3ft-muntrungca-eval/round2/test_base ;;
  *) echo "unknown mode $MODE"; exit 64 ;;
esac
echo "[$(date -u +%FT%TZ)] === RUN round2-eval2 modal=$MODE cfg=$CFG ===" >> "$LOG"
# fresh output dir (avoid checkpoint resume)
rm -rf "$OUT"
cd /root/sam3-main
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/uly/bin/python sam3/train/train.py -c "$CFG" --use-cluster 0 --num-gpus 1 >> "$LOG" 2>&1
RC=$?
echo "[$(date -u +%FT%TZ)] round2-eval2 $MODE exit=$RC" >> "$LOG"
tail -5 "$LOG"
exit $RC
