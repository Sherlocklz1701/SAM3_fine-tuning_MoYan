#!/usr/bin/env bash
# Trainer monitoring loop for round-2 SAM3 finetune on 4090 GPU0.
# Polls remote every 60s, appends status to runs/SAM3FT-001/train_round2/monitor.log
# Exits when the training python process (train.py round2 config) is gone.
LOGFILE="$(dirname "$0")/monitor.log"
PROC_PATTERN="train.py -c configs/mun_trung_ca_round2.yaml"
ENDED=""
while true; do
  TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  STATUS_OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=20 4090 '
    P=$(pgrep -af "train.py -c configs/mun_trung_ca_round2.yaml" | grep -v pgrep);
    if [ -n "$P" ]; then A=ALIVE; else A=GONE; fi;
    date -u +"utc=%H:%M:%S";
    tail -n 1 /root/sam3work/ft_round2.log 2>/dev/null | sed "s/^INFO //";
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | grep "^0,";
    ls /root/runs/sam3ft-muntrungca_round2/checkpoints/ 2>/dev/null | tr "\n" " ";
    echo "";
  ' 2>&1)
  echo "$TS $STATUS_OUT"
  echo "$TS [$(date -u +%H:%M:%S)] $STATUS_OUT" >> "$LOGFILE"
  if echo "$STATUS_OUT" | grep -q "proc=GONE"; then
    echo "TRAIN_ENDED $TS" >> "$LOGFILE"
    exit 0
  fi
  sleep 60
done
