#!/usr/bin/env python
"""SAM3FT-001: 用微调后的 SAM3 对 3 张照片做 blackheads 语义分割（掩码）可视化。

原理（如实标注）：
- 本轮微调是【纯框微调】(enable_segmentation=False)，没训练掩码头。
- 因此这里使用 基础 sam3.pt（含分割头）的全模型，再叠加微调权重覆盖共享检测部分：
  model = build_sam3_image_model(enable_segmentation=True, checkpoint_path=base)
  model.load_state_dict(ft, strict=False)  # 微调覆盖检测权重；分割头保持 base
- 结果掩码由 base 分割头生成（prompt=文本 "blackheads"），
  掩码质量按协议 = 未验证 (insufficient_evidence)，仅供可视化参考。

用法:
  python segment_blackheads.py \
    --imgdir /root/data/sam3_vl/mun-trung-ca/test \
    --annpath /root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json \
    --base /root/models/sam3/sam3.pt \
    --ft /root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only.pth \
    --bpe /root/sam3-main/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
    --out /root/sam3work/sam3ft_blackheads_masks
"""
import argparse
import json
import os
import numpy as np
import torch
from PIL import Image

FILES = [  # (file_name, GT blackheads count) -- 从 held-out test 挑选：高/中/低密度
    ("a0fcc782c97afaa2ad40530d6d19637c_58.jpg", 34),
    ("fcb70d0814dbae62d2599d4725dd8187_99.jpg", 13),
    ("e6cce32c252fcfb48e74b1c3a7059362_90.jpg", 3),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgdir", required=True)
    ap.add_argument("--annpath", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--conf", type=float, default=0.4)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- 模型：base(含分割头) + 微调权重覆盖 ----
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    print("[load] building base model with segmentation head + ft overlay ...")
    model = build_sam3_image_model(
        bpe_path=args.bpe,
        device="cuda",
        eval_mode=True,
        checkpoint_path=args.base,  # /root/models/sam3/sam3.pt (含分割头)
        enable_segmentation=True,
        enable_inst_interactivity=False,
    )
    ft_raw = torch.load(args.ft, map_location="cpu", weights_only=True)
    if "model" in ft_raw and isinstance(ft_raw["model"], dict):
        ft_raw = ft_raw["model"]
    ft = {k[9:] if k.startswith("detector.") else k: v for k, v in ft_raw.items()}
    missing, unexpected = model.load_state_dict(ft, strict=False)
    print(f"[load] ft overlay: missing={len(missing)} unexpected={len(unexpected)}")
    if len(missing) > 0:
        print("  missing keys:", missing[:10])

    ann = json.load(open(args.annpath))
    print("[data] categories:", [(c["id"], c["name"]) for c in ann["categories"]])

    processor = Sam3Processor(
        model, resolution=args.resolution, device="cuda",
        confidence_threshold=args.conf,
    )

    os.makedirs(args.out, exist_ok=True)
    manifest = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for fname, gt_count in FILES:
            path = os.path.join(args.imgdir, fname)
            if not os.path.exists(path):
                print(f"[skip] {fname} not found"); continue
            img = Image.open(path).convert("RGB")
            w, h = img.size
            print(f"\n[img] {fname}  size=({w}x{h}) gt_blackheads={gt_count}")

            state = processor.set_image(img)
            state = processor.set_text_prompt("blackheads", state)

            boxes = state["boxes"].float().cpu().numpy()      # [N,4] xyxy 绝对像素
            masks = state["masks"].cpu().numpy()      # [N,1,H,W] bool
            scores = state["scores"].float().cpu().numpy()    # [N]
            n = len(boxes)
            print(f"[pred] instances={n} conf_thr={args.conf} "
                  f"score[min={scores.min():.3f} max={scores.max():.3f}]" if n else f"[pred] instances=0")

            base = np.array(img).astype(np.uint8).copy()
            union = np.zeros((h, w), dtype=np.uint8)
            colors = [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 140, 0),
                      (255, 0, 255), (0, 255, 255), (128, 128, 255)]
            for i in range(n):
                m = masks[i, 0]  # [H,W] bool
                union = np.maximum(union, m.astype(np.uint8))
                col = colors[i % len(colors)]
                base[m] = (base[m].astype(np.int16) * 0.55 + np.array(col) * 0.45).astype(np.uint8)
            ov = Image.fromarray(base)
            from PIL import ImageDraw
            d = ImageDraw.Draw(ov)
            for i in range(n):
                x0, y0, x1, y1 = boxes[i]
                d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=3)
                d.rectangle([x0, y0, x1, y1], outline=colors[i % len(colors)], width=1)
            stem = os.path.splitext(fname)[0]
            ov.save(os.path.join(args.out, f"overlay_{stem}.png"))
            mask_img = Image.fromarray(union * 255).convert("L")
            mask_img.save(os.path.join(args.out, f"mask_{stem}.png"))
            # 原图副本便于对比
            img.save(os.path.join(args.out, f"orig_{stem}.png"))
            manifest[fname] = {"gt_blackheads": gt_count, "size": [w, h],
                               "detected_instances": int(n),
                               "scores": [round(float(s), 4) for s in scores] if n else []}
            print(f"[save] overlay/mask/orig -> {args.out}")

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("\n[done] all images processed.")


if __name__ == "__main__":
    main()
