#!/usr/bin/env bash
# Trainer monitoring loop for SAM3 finetune run on 4090 GPU0.
# Polls remote every 60s, appends one status line to runs/SAM3FT-001/train/monitor.log
# Exits when the training python process (train.py) is no longer running.
LOGFILE="$(dirname "$0")/monitor.log"
PROC_PATTERN="envs/uly/bin/python sam3/train/train.py"
while true; do
  TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  STATUS_OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=20 4090 '
    P=$(pgrep -af "envs/uly/bin/python sam3/train/train.py" | grep -v pgrep);
    if [ -n "$P" ]; then A=ALIVE; else A=GONE; fi;
    echo "proc=$A";
    date -u +"utc=%H:%M:%S";
    tail -n 1 /root/sam3work/ft_run4.log 2>/dev/null | sed "s/^INFO //";
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | grep "^0,";
    ls /root/runs/sam3ft-muntrungca/checkpoints/ 2>/dev/null | tr "\n" " ";
    echo "";
    echo "procid: $(pgrep -f "train.py -c configs/mun_trung_ca.yaml" | grep -v pgrep | head -1)"
  ' 2>&1)
  echo "$TS $STATUS_OUT"
  echo "$TS [$(date -u +%H:%M:%S)] $STATUS_OUT" >> "$LOGFILE"
  if echo "$STATUS_OUT" | grep -q "proc=GONE"; then
    echo "TRAIN_ENDED $TS" >> "$LOGFILE"
    exit 0
  fi
  sleep 60
done
