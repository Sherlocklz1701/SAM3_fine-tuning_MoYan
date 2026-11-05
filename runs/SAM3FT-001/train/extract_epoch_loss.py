#!/usr/bin/env python3
"""Extract per-epoch train loss summary from SAM3 ft_run4.log (train_utils.py lines)."""
import re, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "/root/sam3work/ft_run4.log"
# lines like: Train Epoch: [0][300/694] | Batch Time: 1.03 (0.98) | ... | Losses/train_all_loss: 6.17e+01 (1.50e+02)
pat = re.compile(r"Train Epoch: \[(\d+)\]\[(\d+)/(\d+)\].*Losses/train_all_loss: [0-9.eE+-]+ \(([0-9.eE+-]+)\)")
by_epoch = collections.defaultdict(list)
last_info = {}
with open(path) as f:
    for line in f:
        m = pat.search(line)
        if not m:
            continue
        ep, step, tot, avg = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        if step == 0:
            by_epoch[ep].clear()
        by_epoch[ep].append((step, avg))
        last_info[ep] = avg

print(f"{'epoch':>6} {'steps':>6} {'final_avg_loss':>14}")
for ep in sorted(by_epoch):
    vals = by_epoch[ep]
    final = vals[-1][1] if vals else None
    print(f"{ep:>6} {len(vals):>6} {final:>14.4g}")

print("\nlast_train_line:")
try:
    lines = open(path).readlines()
    for l in reversed(lines):
        if "Train Epoch:" in l:
            print(l.rstrip())
            break
except Exception as e:
    print("err", e)
