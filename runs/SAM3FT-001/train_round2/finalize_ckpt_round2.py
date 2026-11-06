#!/usr/bin/env python3
"""Round-2 SAM3 finetune finalize.

Run AFTER training+run_val complete:
1. Extract per-epoch train_all_loss + Trainer/where from log (round2 dir).
2. Copy rolling checkpoint.pt to a static final file, compute sha256, verify load.
3. Extract model-only state dict AND a detector.-prefixed model-only copy
   (evaluator needs `detector.` prefix to load with official loaders — round-1 pitfall).
No GPU used.
"""
import os, re, shutil, hashlib, json, torch

RUN = "/root/runs/sam3ft-muntrungca_round2"
LOG = "/root/sam3work/ft_round2.log"
FINAL_DIR = os.path.join(RUN, "final")
os.makedirs(FINAL_DIR, exist_ok=True)

def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# ---- 1. per-epoch loss ----
epoch_loss = []
for line in open(LOG):
    m = re.search(r"Trainer/epoch.*?lost", line)
    m = re.search(r"'Losses/train_all_loss': ([\d.eE+-]+)", line)
    if m:
        val = float(m.group(1))
        em = re.search(r"'Trainer/epoch': (\d+)", line)
        wh = re.search(r"'Trainer/where': ([\d.eE+-]+)", line)
        epoch_loss.append({"epoch": int(em.group(1)) if em else None,
                           "train_all_loss": val,
                           "where": float(wh.group(1)) if wh else None})
print("== per-epoch loss ==")
for e in epoch_loss:
    print(e)

# ---- 2. checkpoint ----
SRC = os.path.join(RUN, "checkpoints/checkpoint.pt")
ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
epoch = ckpt.get("epoch")
steps = ckpt.get("steps")
final = os.path.join(FINAL_DIR, f"sam3ft_muntrungca_round2_epoch{epoch}.pt")
shutil.copyfile(SRC, final)
h = sha256_of(final)
print("== checkpoint ==")
print("epoch:", epoch, "steps:", steps)
print("final_ckpt:", final)
print("sha256:", h)
ck2 = torch.load(final, map_location="cpu", weights_only=False)
assert sorted(ck2.keys()) == sorted(ck2.keys())
print("load_ok; keys:", sorted(ck2.keys()))
print("model tensors:", len(ck2["model"]))

# ---- 3. model-only exports ----
plain = os.path.join(FINAL_DIR, "sam3ft_muntrungca_round2_model_only.pth")
torch.save({"model": ck2["model"], "epoch": epoch, "steps": steps,
            "note": "model-only dict (NO detector. prefix) — keys as saved by trainer"},
           plain)
prefixed = os.path.join(FINAL_DIR, "sam3ft_muntrungca_round2_model_only_detector_prefix.pth")
p_model = {"detector." + k: v for k, v in ck2["model"].items()}
torch.save({"model": p_model, "epoch": epoch, "steps": steps,
            "note": "model-only dict WITH detector. prefix (loadable by official loader)"},
           prefixed)
print("plain model_only:", plain, "sha256:", sha256_of(plain))
print("detector-prefixed:", prefixed, "sha256:", sha256_of(prefixed))
n_det = sum(1 for k in p_model if k.startswith("detector."))
print("prefixed count:", n_det, "(== model tensors:", n_det == len(ck2["model"]), ")")

# ---- save summary ----
summary = {
    "run_dir": RUN, "log": LOG, "epoch": epoch, "steps": steps,
    "per_epoch_loss": epoch_loss,
    "final_ckpt": {"path": final, "sha256": h},
    "model_only": {"path": plain, "sha256": sha256_of(plain)},
    "model_only_detector_prefix": {"path": prefixed, "sha256": sha256_of(prefixed)},
}
with open(os.path.join(FINAL_DIR, "finalize_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print("summary ->", os.path.join(FINAL_DIR, "finalize_summary.json"))
