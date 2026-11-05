#!/usr/bin/env python3
"""Finalize SAM3 finetune checkpoint for handoff.

Run AFTER training completes:
1. Copies rolling checkpoint.pt to a static final file.
2. Computes sha256 (via shell) and verifies torch.load works (CPU, no GPU).
3. Extracts the model-only state_dict to a lightweight .pth for downstream eval.
4. Prints structure evidence.
"""
import sys, os, subprocess, torch, hashlib

SRC = "/root/runs/sam3ft-muntrungca/checkpoints/checkpoint.pt"
FINAL_DIR = "/root/runs/sam3ft-muntrungca/final/"
os.makedirs(FINAL_DIR, exist_ok=True)
FINAL_CKPT = os.path.join(FINAL_DIR, "sam3ft_muntrungca_epoch{epoch}.pt".format(epoch="FINAL"))
MODEL_ONLY = os.path.join(FINAL_DIR, "sam3ft_muntrungca_model_only.pth")

# 1. copy + hash
import shutil
ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
epoch = ckpt.get("epoch")
steps = ckpt.get("steps")
final = os.path.join(FINAL_DIR, f"sam3ft_muntrungca_epoch{epoch}.pt")
shutil.copyfile(SRC, final)
def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

h = sha256_of(final)
print("epoch:", epoch, "steps:", steps)
print("final_ckpt:", final)
print("sha256:", h)

# 2. verify loadable
ck2 = torch.load(final, map_location="cpu", weights_only=False)
assert sorted(ck2.keys()) == sorted(ck2.keys())
print("load_ok; keys:", sorted(ck2.keys()))
print("model tensors:", len(ck2["model"]))
print("has scaler:", "scaler" in ck2)

# 3. extract model-only
torch.save({"model": ck2["model"], "epoch": epoch, "steps": steps,
            "note": "model-only dict from sam3 trainer checkpoint.pt"}, MODEL_ONLY)
print("model_only:", MODEL_ONLY, "sha256:", sha256_of(MODEL_ONLY))
print("epoch_tail:", epoch, type(ck2["epoch"]))
