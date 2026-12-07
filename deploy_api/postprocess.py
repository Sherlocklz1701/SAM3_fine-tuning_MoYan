"""CIELAB v2 泛红兜底**剔除**（speckle Stage4 下游后处理，spec §5.1.4）。

语义是**剔除**，不是补充：色斑 LoRA 输出经 thr=0.50 后，在 SAM3 原生掩码区域取
CIELAB 测色，把显著偏红的红痘印/潮红/红血丝**剔除**，防止被误判成色素斑；没有独立
的「泛红」输出类别。

规则（CIELAB v2，task-35 已验证，参考远端 cielab_rule_v2.py / cielab_redness_filter.py）：
  深色斑豁免：-ΔL* (darkness) ≥ 5.0 → 真色斑/深痘印，无论带不带红都豁免不剔除。
  泛红剔除：  Δa* (redness) ≥ 3.0 且 (-ΔL* < 5.0) 且 (-ΔL* < 2.5 或 Δa*/(-ΔL*) ≥ 1.2)
              → 浅色偏红，判定为泛红误报，剔除。

测色方式：inner 用掩码区域（mask 内像素）中位数，ring 用框外一圈正常皮肤参考环
（外扩 40%，排除其他框），中位数抗毛发/高光。逐框输出 darkness/redness/red_dark_ratio
与 decision/reason 供审计。
"""
import numpy as np

DARK_EXEMPT = 5.0      # -ΔL* ≥ 5.0 → 豁免（真色斑/深痘印）
RED_THRESHOLD = 3.0    # Δa* ≥ 3.0 → 明显偏红
LIGHT_DARK = 2.5       # -ΔL* < 2.5 → 浅色
RED_DARK_RATIO = 1.2   # Δa*/(-ΔL*) ≥ 1.2 → 红度压过暗度
RING_EXPAND = 0.4      # 参考环外扩比例（4~32px 内裁剪）
MIN_RING_PIXELS = 10   # 参考环可用像素下限，不足则保守保留


def _to_lab(image_rgb):
    """RGB uint8 (H,W,3) -> CIELAB float32 [0,100]/[-127,127]（经 BGR 对齐 cv2）。"""
    import cv2
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def filter_speckle_redness(image_rgb, boxes, scores=None, masks=None):
    """对 speckle 候选执行 CIELAB v2 泛红剔除。

    Args:
        image_rgb: np.ndarray (H,W,3) uint8，RGB 顺序
        boxes: np.ndarray (N,4) float，xyxy 像素
        scores: 可选 np.ndarray (N,)
        masks: 可选 np.ndarray (N,H,W) uint8，SAM3 原生掩码（mask 区域测色更精准）

    Returns:
        kept_indices: list[int] 保留的框索引
        stats: list[dict] 每框测色诊断（含 decision 与 reason）
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(boxes) == 0:
        return [], []
    h, w = image_rgb.shape[:2]
    lab_img = _to_lab(image_rgb)

    # 全局框占用掩码：参考环排除其他预测框，防止密集斑块互相污染
    global_box_mask = np.zeros((h, w), dtype=bool)
    for b in boxes:
        bx1 = int(np.clip(b[0], 0, w - 1)); by1 = int(np.clip(b[1], 0, h - 1))
        bx2 = int(np.clip(b[2], 0, w)); by2 = int(np.clip(b[3], 0, h))
        global_box_mask[by1:by2, bx1:bx2] = True

    kept, stats = [], []
    for i, box in enumerate(boxes):
        x1 = int(np.clip(np.floor(box[0]), 0, w - 1))
        y1 = int(np.clip(np.floor(box[1]), 0, h - 1))
        x2 = int(np.clip(np.ceil(box[2]), x1 + 1, w))
        y2 = int(np.clip(np.ceil(box[3]), y1 + 1, h))
        bw, bh = x2 - x1, y2 - y1

        # 1. inner 像素：优先掩码区域，否则框内
        if masks is not None and i < len(masks) and masks[i] is not None:
            m = np.asarray(masks[i], dtype=bool)
            if m.shape == (h, w):
                inner_mask = m[y1:y2, x1:x2]
                inner_pixels = lab_img[y1:y2, x1:x2][inner_mask]
            else:
                inner_mask = None
                inner_pixels = lab_img[y1:y2, x1:x2].reshape(-1, 3)
        else:
            inner_mask = None
            inner_pixels = lab_img[y1:y2, x1:x2].reshape(-1, 3)
        if len(inner_pixels) < 4:
            inner_pixels = lab_img[y1:y2, x1:x2].reshape(-1, 3)

        # 2. 参考环（框外一圈正常皮肤）
        pad = int(np.clip(max(bw, bh) * RING_EXPAND, 4, 32))
        rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
        rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
        ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        ring_mask &= ~global_box_mask[ry1:ry2, rx1:rx2]
        ring_pixels = lab_img[ry1:ry2, rx1:rx2][ring_mask]

        if len(ring_pixels) < MIN_RING_PIXELS:
            kept.append(i)
            stats.append({"index": int(i), "decision": "kept",
                          "reason": "no_ring_reference"})
            continue

        inner_L, inner_a, _ = np.median(inner_pixels, axis=0)
        ring_L, ring_a, _ = np.median(ring_pixels, axis=0)

        darkness = float(ring_L - inner_L)   # -ΔL*，>0 比周围更暗
        redness = float(inner_a - ring_a)    # Δa*，>0 比周围更红
        red_dark_ratio = redness / (max(darkness, 0.0) + 1e-3)

        # 3. CIELAB v2 规则
        is_redness_fp = (
            (darkness < DARK_EXEMPT)
            and (redness >= RED_THRESHOLD)
            and ((darkness < LIGHT_DARK) or (red_dark_ratio >= RED_DARK_RATIO))
        )
        if is_redness_fp:
            decision = "removed"
            reason = "redness_fp"
        elif darkness >= DARK_EXEMPT:
            decision = "kept"
            reason = "dark_speckle_exempt"
        else:
            decision = "kept"
            reason = "not_red"

        stat = {
            "index": int(i),
            "score": float(scores[i]) if scores is not None else None,
            "darkness(-dL)": round(darkness, 2),
            "redness(da)": round(redness, 2),
            "red_dark_ratio": round(red_dark_ratio, 2),
            "decision": decision,
            "reason": reason,
        }
        stats.append(stat)
        if decision == "kept":
            kept.append(i)

    return kept, stats
