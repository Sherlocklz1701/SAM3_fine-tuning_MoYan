#!/usr/bin/env python
"""SAM3FT-001: 画 训练 loss 下降曲线 + 召回率图（round1 vs round2）。
在 4090 的 uly env 运行（有 matplotlib），输出 PNG 到 /root/sam3work/sam3ft_figures/。
数据来源：ft_run4.log(round1) / ft_round2.log(round2) 的 rolling train_all_loss；
round2_ft_comparison.md 与 round2_blackheads_fp.md 的召回率表。
"""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/root/sam3work/sam3ft_figures"
os.makedirs(OUT, exist_ok=True)

def parse_loss(logpath, marker):
    rows = []  # (global step, rolling mean)
    gstep = 0
    for line in open(logpath, errors="ignore"):
        m = re.search(r"Train Epoch: \[(\d+)\]\[(\d+)/(\d+)\]", line)
        lm = re.search(r"Losses/train_all_loss: [\d.eE+-]+ \(([\d.eE+-]+)\)", line)
        if m and lm:
            ep, step, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
            gstep = ep * total + step
            rows.append((gstep, float(lm.group(1))))
    return rows

r1 = parse_loss("/root/sam3work/ft_run4.log", "r1")
r2 = parse_loss("/root/sam3work/ft_round2.log", "r2")
print("r1 points:", len(r1), "r2 points:", len(r2))

# ---------- Fig 1: training losses ----------
fig, ax = plt.subplots(figsize=(9, 5))
for rows, lab, col in [(r1, "round-1 (694 img/ep)", "tab:blue"), (r2, "round-2 (729 img/ep, +oversample)", "tab:orange")]:
    xs = np.array([x for x, _ in rows]) / 1000.0
    ys = np.array([y for _, y in rows])
    # light scatter + rolling smoothed line
    ax.plot(xs, ys, lw=1.2, alpha=0.25, color=col)
    k = max(1, min(40, len(ys) // 40))
    # rolling mean over window k
    sm = np.convolve(ys, np.ones(k) / k, mode="valid")
    xs_sm = xs[k // 2: k // 2 + len(sm)]
    ax.plot(xs_sm, sm, lw=2.2, color=col, label=lab)
ax.set_xlabel("global training step (×1000)")
ax.set_ylabel("train_all_loss (rolling mean)")
ax.set_title("SAM3 fine-tune: training loss descent (round-1 vs round-2)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/loss_curves.png", dpi=150)
print("saved", f"{OUT}/loss_curves.png")

# ---------- Fig 2: recall charts ----------
# test recall @thr0.6 per class, round1-ft vs round2-ft (round2_ft_comparison.md)
classes = ["blackheads", "pustules", "whiteheads"]
r1_test_R = [0.511, 0.672, 0.232]
r2_test_R = [0.597, 0.504, 0.219]
r1_valid_R = [0.867, 0.586, 0.751]
r2_valid_R = [0.843, 0.428, 0.753]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(classes)); w = 0.38
for ax, (v1, v2, title) in zip(axes, [(r1_test_R, r2_test_R, "test recall @ thr=0.6"),
                                      (r1_valid_R, r2_valid_R, "valid recall @ thr=0.6")]):
    b1 = ax.bar(x - w / 2, v1, w, label="round-1 ft", color="tab:blue")
    b2 = ax.bar(x + w / 2, v2, w, label="round-2 ft", color="tab:orange")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(classes)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1.05)
    ax.set_title(title); ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/recall_per_class.png", dpi=150)
print("saved", f"{OUT}/recall_per_class.png")

# ---------- Fig 3: blackheads recall vs threshold ----------
# round-1 ft test/valid threshold scan (round2_blackheads_fp.md); round-2 only @0.6 points
thrs = [0.3, 0.4, 0.5, 0.6, 0.7]
r1_test = {0.3: 0.862, 0.4: 0.785, 0.5: 0.757, 0.7: 0.175}
r1_valid = {0.3: 0.880, 0.4: 0.880, 0.5: 0.880, 0.7: 0.747}
r2_test = {0.6: 0.597}
r2_valid = {0.6: 0.843}
fig, ax = plt.subplots(figsize=(8, 5))
xs = [t for t in thrs]
ax.plot(xs, [r1_test.get(t, np.nan) for t in thrs], "o-", color="tab:blue", label="round-1 ft (test)")
ax.plot(xs, [r1_valid.get(t, np.nan) for t in thrs], "s--", color="tab:blue", alpha=0.55, label="round-1 ft (valid)")
ax.plot(list(r2_test), list(r2_test.values()), "o", markersize=10, color="tab:orange", label="round-2 ft (test, thr0.6)")
ax.plot(list(r2_valid), list(r2_valid.values()), "s", markersize=10, color="tab:orange", alpha=0.75, label="round-2 ft (valid, thr0.6)")
ax.set_xlabel("confidence threshold"); ax.set_ylabel("blackheads recall")
ax.set_title("blackheads recall vs confidence threshold")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/blackheads_recall_vs_thr.png", dpi=150)
print("saved", f"{OUT}/blackheads_recall_vs_thr.png")
print("ALL DONE")
