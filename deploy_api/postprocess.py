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


# ---- 黑头后处理（spec §5.1.2）：鼻孔掩码排除 + max_area/max_side 大框过滤 ----
NOSTRIL_LM = [129, 358, 49, 279, 48, 278, 64, 294, 1]   # 鼻翼/鼻孔/鼻翼沟/鼻尖
NOSTRIL_DILATE_RATIO = 0.05   # 鼻孔掩码膨胀：max(2, nose_width*0.05)
NOSTRIL_IOU_THRESH = 0.30     # 框与鼻孔掩码 IoU 阈值
K_SIDE = 0.4                  # max_side = nose_width * K_SIDE（占位，待业务侧定）
K_AREA = 0.08                 # max_area = nose_width² * K_AREA（占位，待业务侧定）
FALLBACK_SIDE_RATIO = 0.2     # 无关键点回退：max_side ≤ 短边×0.2
FALLBACK_AREA_RATIO = 0.02    # 无关键点回退：max_area ≤ 短边²×0.02

# ---- 经典 CV 鼻孔检测（无整脸关键点兜底，补鼻部特写场景）----
NOSTRIL_DARK_PERCENTILE = 20   # 皮肤区域内 Lab L 低于该分位 → 暗区候选
NOSTRIL_ASPECT_MIN = 0.5       # 椭圆洞宽高比下限
NOSTRIL_ASPECT_MAX = 2.0       # 椭圆洞宽高比上限
NOSTRIL_SOLIDITY_MIN = 0.6     # 轮廓 solidity（面积/凸包面积）下限
NOSTRIL_AREA_MIN_RATIO = 0.0002  # 相对皮肤面积下限
NOSTRIL_AREA_MAX_RATIO = 0.02    # 相对皮肤面积上限
NOSTRIL_DILATE_RATIO = 0.15    # 鼻孔掩码膨胀：max(3, 鼻孔宽×0.15)


def detect_nostrils_cv(image_rgb, skin_mask):
    """经典 CV 鼻孔检测：皮肤区域 Lab L 暗洞 + 椭圆形状过滤 + 对称成对。

    Args:
        image_rgb: np.ndarray (H,W,3) uint8 RGB
        skin_mask: np.ndarray (H,W) bool，selfie 分割 face-skin（skin_prob>0.45）

    Returns:
        nostril_mask: np.ndarray (H,W) bool；未找到对称双洞返回 None
    """
    import cv2
    h, w = image_rgb.shape[:2]
    if skin_mask is None or not np.asarray(skin_mask).any():
        return None
    skin = np.asarray(skin_mask, dtype=bool)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32)  # 0~255
    dark_th = float(np.percentile(L[skin], NOSTRIL_DARK_PERCENTILE))
    dark = (L < dark_th) & skin
    if dark.sum() < 20:
        return None

    contours, _ = cv2.findContours(dark.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    skin_area = float(skin.sum())
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < NOSTRIL_AREA_MIN_RATIO * skin_area or area > NOSTRIL_AREA_MAX_RATIO * skin_area:
            continue
        hull = cv2.convexHull(c)
        solidity = area / max(cv2.contourArea(hull), 1.0)
        if solidity < NOSTRIL_SOLIDITY_MIN:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        aspect = cw / max(ch, 1.0)
        if aspect < NOSTRIL_ASPECT_MIN or aspect > NOSTRIL_ASPECT_MAX:
            continue
        m = cv2.moments(c)
        cx = m["m10"] / m["m00"] if m["m00"] > 0 else x + cw / 2
        cy = m["m01"] / m["m00"] if m["m00"] > 0 else y + ch / 2
        cands.append({"cx": cx, "cy": cy, "area": area, "w": cw, "h": ch, "contour": c})

    if len(cands) < 2:
        return None

    best = None
    best_score = np.inf
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            dx = abs(a["cx"] - b["cx"])
            avg_w = (a["w"] + b["w"]) / 2
            if dx < 0.5 * avg_w:          # 水平要分开（中间鼻梁）
                continue
            dy = abs(a["cy"] - b["cy"])
            if dy > 0.5 * max(a["h"], b["h"]):   # y 接近
                continue
            ar = a["area"] / max(b["area"], 1.0)
            if ar < 0.4 or ar > 2.5:       # 尺寸接近
                continue
            score = dy / max(avg_w, 1.0) + abs(np.log(ar))
            if score < best_score:
                best_score = score
                best = (a, b)

    if best is None:
        return None
    a, b = best
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(m, [a["contour"], b["contour"]], -1, 255, -1)
    # 两洞凸包 + 轻微 dilate
    ys, xs = np.where(m > 0)
    hull = cv2.convexHull(np.column_stack([xs, ys]))
    cv2.fillPoly(m, [hull], 255)
    nostril_w = float(max(a["w"], b["w"]))
    d = max(3, int(nostril_w * NOSTRIL_DILATE_RATIO))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d * 2 + 1, d * 2 + 1))
    return (cv2.dilate(m, k) > 0)


def filter_blackheads(image_rgb, boxes, scores=None, masks=None, landmarks=None, skin_mask=None):
    """黑头候选后处理：剔除鼻孔暗洞误检 + 异常大框。

    Args:
        image_rgb: np.ndarray (H,W,3) uint8 RGB
        boxes: np.ndarray (N,4) float xyxy 像素
        scores: 可选 np.ndarray (N,)
        masks: 可选 np.ndarray (N,H,W) uint8
        landmarks: 可选 np.ndarray (478,2)，归一化 0~1 或像素；有则用 MediaPipe 鼻部关键点
        skin_mask: 可选 np.ndarray (H,W) bool，selfie 分割 face-skin；landmarks 为 None 时用
                   detect_nostrils_cv 兜底

    Returns:
        kept: list[int] 保留索引
        stats: list[dict] 每框决策（nostril / large_box / kept）
    """
    import cv2
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(boxes) == 0:
        return [], []
    h, w = image_rgb.shape[:2]

    nostril_mask = None
    nose_width = None
    if landmarks is not None and len(np.asarray(landmarks)) >= 478:
        lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        if lm.max() <= 1.0:
            lm = lm * np.array([w, h], dtype=np.float32)
        nose_width = float(np.linalg.norm(lm[129] - lm[358]))
        pts = lm[NOSTRIL_LM].astype(np.int32)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 255)
        d = max(2, int(nose_width * NOSTRIL_DILATE_RATIO))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d * 2 + 1, d * 2 + 1))
        nostril_mask = (cv2.dilate(m, k) > 0)
    elif skin_mask is not None:
        nostril_mask = detect_nostrils_cv(image_rgb, skin_mask)

    if nose_width is not None:
        max_side = nose_width * K_SIDE
        max_area = nose_width * nose_width * K_AREA
    else:
        short = float(min(h, w))
        max_side = short * FALLBACK_SIDE_RATIO
        max_area = short * short * FALLBACK_AREA_RATIO

    kept, stats = [], []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        area = bw * bh
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

        # 1. 鼻孔排除：中心点在掩码内 或 IoU 较大
        if nostril_mask is not None:
            cx_i = int(np.clip(cx, 0, w - 1)); cy_i = int(np.clip(cy, 0, h - 1))
            center_in = bool(nostril_mask[cy_i, cx_i])
            bx1 = int(np.clip(x1, 0, w - 1)); by1 = int(np.clip(y1, 0, h - 1))
            bx2 = int(np.clip(x2, 0, w)); by2 = int(np.clip(y2, 0, h))
            box_region = np.zeros((h, w), dtype=bool)
            box_region[by1:by2, bx1:bx2] = True
            inter = float((box_region & nostril_mask).sum())
            union = float((box_region | nostril_mask).sum())
            iou = inter / max(union, 1.0)
            if center_in or iou > NOSTRIL_IOU_THRESH:
                stats.append({"index": int(i), "decision": "removed",
                              "reason": "nostril", "center_in": center_in, "iou": round(iou, 3)})
                continue

        # 2. 大框过滤
        side = max(bw, bh)
        if side > max_side or area > max_area:
            stats.append({"index": int(i), "decision": "removed", "reason": "large_box",
                          "side": round(side, 1), "max_side": round(max_side, 1),
                          "area": round(area, 1), "max_area": round(max_area, 1)})
            continue

        stats.append({"index": int(i), "decision": "kept", "reason": "ok"})
        kept.append(int(i))

    return kept, stats
