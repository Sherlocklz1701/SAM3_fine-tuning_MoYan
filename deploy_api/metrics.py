"""metric 结构输出：把 /analyze 原始检测结果转成 5 项 metric record。

5 项：blackhead / wrinkle / speckle / acne / black_rim_of_eye。
(pore / sensitive / dehydration 不做，模型版本与字段见 algorithm_requirements.md)
"""
import numpy as np

MODEL_VERSION = "skin-detect-v2.1"

# ---- 占位阈值（待业务侧定），做成常量可配 ----
# count 分级：<=mild 边界 mild、<=moderate 边界 moderate、else severe
COUNT_GRADES = {
    "blackhead": (5, 20, 50),
    "speckle": (5, 15, 30),
    "acne": (5, 15, 30),
    "wrinkle": (5, 10, 20),
}
# 黑眼圈按面积比分位
AREA_GRADES = {"black_rim_of_eye": (0.01, 0.03, 0.06)}
# avg_size 分层（单目标面积/脸面积）
AVG_SIZE_BINS = {"tiny": 0.0005, "small": 0.002, "medium": 0.008}
# region density：区 count 阈值
DENSITY_SPARSE = 3
DENSITY_MODERATE = 8

# 脸轮廓 landmark（MediaPipe 478 点，纯索引，不依赖 mediapipe）
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# 区域参考 landmark（MediaPipe 478 点）
REGION_LM = {
    "额头": [10, 108, 151, 9, 337, 299, 109],
    "眼周": [33, 133, 159, 145, 263, 362, 386, 374],
    "鼻翼": [98, 327, 209, 429, 129, 358],
    "鼻头": [2, 4, 48, 64, 250, 245],
    "两颊": [50, 280, 234, 454, 21, 251, 132, 361],
    "下巴": [152, 148, 176, 377, 400],
}

# 皱纹分区 -> 中文类型
WRINKLE_TYPE_MAP = {
    "crow_R": "鱼尾纹", "crow_L": "鱼尾纹",
    "nasolabial_R": "法令纹", "nasolabial_L": "法令纹",
    "forehead": "抬头纹", "glabella": "眉间纹",
    "under_eye_R": "眼下细纹", "under_eye_L": "眼下细纹",
}

# 各 metric 检不了的顶层字段（列进 not_supported + null）
NOT_SUPPORTED = {
    "blackhead": ["subtypes", "oxidation_degree"],
    "wrinkle": ["subtypes", "oxidation_degree"],
    "speckle": ["subtypes"],
    "acne": ["acne_types", "acne_grade", "subtypes", "oxidation_degree"],
    "black_rim_of_eye": ["dark_circle_type"],
}


def _face_area(lm, w, h):
    import cv2
    if lm is None:
        return float(w * h)  # 无脸：回退整图面积
    pts = (lm[FACE_OVAL] * np.array([w, h])).astype(np.int32)
    hull = cv2.convexHull(pts)
    return float(cv2.contourArea(hull))


def _region_centroids(lm, w, h):
    if lm is None:
        return {}  # 无脸：无分区质心，_region_for 回退默认区
    cents = {}
    for name, idxs in REGION_LM.items():
        cents[name] = lm[idxs].mean(axis=0) * np.array([w, h])
    return cents


def _region_for(pt, cents):
    x, y = pt
    best, bd = "两颊", 1e18
    for name, c in cents.items():
        d = (x - c[0]) ** 2 + (y - c[1]) ** 2
        if d < bd:
            bd, best = d, name
    return best


def _severity_count(count, grades):
    if count == 0:
        return "none"
    mild, moderate, _ = grades
    if count <= mild:
        return "mild"
    if count <= moderate:
        return "moderate"
    return "severe"


def _severity_area(ratio, grades):
    if ratio == 0:
        return "none"
    mild, moderate, _ = grades
    if ratio <= mild:
        return "mild"
    if ratio <= moderate:
        return "moderate"
    return "severe"


def _avg_size(ratios):
    if not ratios:
        return None
    r = float(np.mean(ratios))
    if r < AVG_SIZE_BINS["tiny"]:
        return "tiny"
    if r < AVG_SIZE_BINS["small"]:
        return "small"
    if r < AVG_SIZE_BINS["medium"]:
        return "medium"
    return "large"


def _density(count):
    if count < DENSITY_SPARSE:
        return "sparse"
    if count < DENSITY_MODERATE:
        return "moderate"
    return "dense"


def _clustering(boxes, w, h):
    if len(boxes) < 2:
        return "scattered" if len(boxes) == 1 else None
    cs = np.array([[(b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h] for b in boxes])
    d = np.linalg.norm(cs[:, None, :] - cs[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    med = float(np.median(nn))
    if med < 0.05:
        return "clustered"
    if med < 0.15:
        return "scattered"
    return "diffuse"


def _symmetry(boxes, lm, w, h):
    if len(boxes) < 2:
        return "unilateral"
    if lm is None:
        return "unilateral"  # 无脸：无法分左右
    nose_x = float(lm[1][0] * w)
    left = sum(1 for b in boxes if (b[0] + b[2]) / 2 < nose_x)
    right = len(boxes) - left
    if left > 0 and right > 0:
        return "bilateral"
    return "unilateral"


def _build_boxes_record(img, boxes, scores, masks, lm, w, h, face_area,
                        metric, count_override=None, photo_index=0):
    """SAM3 类（blackhead/speckle/acne/black_rim_of_eye）通用 record 构造。"""
    import cv2
    rgb = np.asarray(img)
    cents = _region_centroids(lm, w, h)
    n = len(boxes)
    count = n if count_override is None else count_override
    status = "detected" if count > 0 else "no_detection"

    ratios = []
    for b in boxes:
        area = (b[2] - b[0]) * (b[3] - b[1])
        ratios.append(area / max(face_area, 1.0))
    total_area_ratio = float(min(1.0, sum(ratios))) if count > 0 else 0.0

    region_counts = {}
    detections = []
    for i, b in enumerate(boxes):
        reg = _region_for(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), cents)
        region_counts[reg] = region_counts.get(reg, 0) + 1
        detections.append({
            "bbox": [round(float(b[0]) / w, 4), round(float(b[1]) / h, 4),
                     round(float(b[2]) / w, 4), round(float(b[3]) / h, 4)],
            "confidence": round(float(scores[i]), 4),
            "region": reg,
        })
    regions = [{"name": k, "count": v, "density": _density(v)}
               for k, v in sorted(region_counts.items(), key=lambda kv: -kv[1])]

    if metric in AREA_GRADES:
        severity = _severity_area(total_area_ratio, AREA_GRADES[metric])
    else:
        severity = _severity_count(count, COUNT_GRADES[metric])

    avg_size = _avg_size(ratios) if count > 0 else None
    max_size_ratio = round(float(max(ratios)), 4) if count > 0 else None

    # features：clustering/symmetry 可算；color_intensity/inflammation 由调用方覆盖
    features = {
        "clustering": _clustering(boxes, w, h) if count > 0 else None,
        "symmetry": _symmetry(boxes, lm, w, h) if count > 0 else None,
        "color_intensity": None,
        "inflammation": None,
        "texture": None,
    }

    overlay_b64 = _metric_overlay(rgb, masks, boxes, w, h)

    rec = {
        "photo_index": photo_index,
        "metric": metric,
        "status": status,
        "count": count,
        "total_area_ratio": total_area_ratio,
        "regions": regions if count > 0 else [],
        "severity_grade": severity,
        "detections": detections if count > 0 else [],
        "overlay_b64": overlay_b64,
        "avg_size": avg_size,
        "max_size_ratio": max_size_ratio,
        "subtypes": None,
        "features": features,
        "oxidation_degree": None,
        "not_supported": list(NOT_SUPPORTED.get(metric, [])),
    }
    return rec


def _metric_overlay(rgb, masks, boxes, w, h):
    import cv2
    import base64, io
    from PIL import Image, ImageDraw
    base = rgb.copy()
    if masks is not None and masks.ndim == 3 and masks.shape[0] == len(boxes) and len(boxes) > 0:
        union = (masks.max(axis=0) > 0)
        base[union] = (base[union] * 0.55 + np.array([90, 90, 255]) * 0.45).astype(np.uint8)
    ov = Image.fromarray(base)
    d = ImageDraw.Draw(ov)
    for b in boxes:
        d.rectangle([int(b[0]), int(b[1]), int(b[2]), int(b[3])], outline=(255, 255, 255), width=2)
    buf = io.BytesIO()
    ov.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _color_intensity_from_cielab(cielab_stats):
    """把 CIELAB darkness/redness 映射到 0~1。"""
    if not cielab_stats:
        return None
    vals = [abs(s.get("darkness(-dL)", 0.0)) for s in cielab_stats]
    v = float(np.mean(vals)) if vals else 0.0
    return round(min(1.0, v / 12.0), 3)


def _inflammation_from_cielab(cielab_stats):
    if not cielab_stats:
        return None
    return any(s.get("redness(da)", 0.0) >= 3.0 and s.get("darkness(-dL)", 0.0) < 5.0
               for s in cielab_stats)


def build_metric_records(img, raw, lm, w, h, photo_index=0):
    """raw: {metric: raw_result}；返回 5 条 metric record（固定顺序）。"""
    face_area = _face_area(lm, w, h)
    recs = []

    for metric in ["blackhead", "wrinkle", "speckle", "acne", "black_rim_of_eye"]:
        r = raw.get(metric)
        no_face = isinstance(r, dict) and bool(r.get("no_face"))
        if r is None or no_face:
            recs.append({
                "photo_index": photo_index, "metric": metric, "status": "failed",
                "detail": "未检测到清晰眼部，请正对镜头" if no_face else None,
                "count": None, "total_area_ratio": None, "regions": None,
                "severity_grade": None, "detections": None, "overlay_b64": None,
                "avg_size": None, "max_size_ratio": None, "subtypes": None,
                "features": None, "oxidation_degree": None,
                "not_supported": list(NOT_SUPPORTED.get(metric, [])),
            })
            continue

        if metric == "wrinkle":
            recs.append(_build_wrinkle_record(img, r, lm, w, h, face_area,
                                              photo_index=photo_index))
        else:
            recs.append(_build_boxes_record(
                img, r["boxes"], r["scores"], r["masks"], lm, w, h, face_area, metric,
                count_override=r.get("count_override"), photo_index=photo_index))

    # speckle / blackhead color_intensity + speckle inflammation + metric 额外字段
    for rec in recs:
        if rec.get("status") == "failed":
            continue
        m = rec["metric"]
        if m == "speckle":
            cs = raw["speckle"].get("cielab")
            rec["features"]["color_intensity"] = _color_intensity_from_cielab(cs)
            rec["features"]["inflammation"] = _inflammation_from_cielab(cs)
        elif m == "blackhead":
            rec["features"]["color_intensity"] = _color_intensity_from_cielab(raw["blackhead"].get("cielab"))
        elif m == "black_rim_of_eye":
            rec["left_degree"], rec["right_degree"] = _eye_degrees(raw["black_rim_of_eye"], lm, w, h)
            rec["dark_circle_type"] = None
        elif m == "acne":
            rec["acne_types"] = None
            rec["acne_grade"] = None

    return recs


def _eye_degrees(r, lm, w, h):
    """黑眼圈左右眼程度：按每眼检出框面积比粗分（占位阈值）。"""
    if not r or r.get("boxes") is None or len(r.get("boxes", [])) == 0:
        return "none", "none"
    if lm is None:
        return "none", "none"  # 无脸：无法分左右
    nose_x = float(lm[1][0] * w)
    left_area = right_area = 0.0
    for b in r["boxes"]:
        cx = (b[0] + b[2]) / 2
        area = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
        if cx < nose_x:
            left_area += area
        else:
            right_area += area

    def grade(a):
        if a < 0.001:
            return "none"
        if a < 0.003:
            return "mild"
        if a < 0.006:
            return "moderate"
        return "severe"

    return grade(left_area), grade(right_area)


def _build_wrinkle_record(img, r, lm, w, h, face_area, photo_index=0):
    import cv2
    import base64, io
    from PIL import Image
    rgb = np.asarray(img)
    line_mask = r.get("line_mask")
    n_curves = int(r.get("n_curves", 0))
    zone_curves = r.get("zone_curves", {}) or {}

    status = "detected" if n_curves > 0 else "no_detection"
    severity = _severity_count(n_curves, COUNT_GRADES["wrinkle"]) if n_curves > 0 else "none"

    # regions：按皱纹类型聚合（左右同名合并）
    type_counts = {}
    for zone, c in (zone_curves or {}).items():
        if c > 0:
            t = WRINKLE_TYPE_MAP.get(zone, zone)
            type_counts[t] = type_counts.get(t, 0) + c
    regions = [{"name": t, "count": c, "density": _density(c)}
               for t, c in sorted(type_counts.items(), key=lambda kv: -kv[1])]

    # wrinkle_types + wrinkle_depth
    wrinkle_types = sorted(type_counts.keys())
    depth = r.get("depth_grade") or ("moderate" if n_curves > 0 else None)

    # 细线 overlay
    if line_mask is not None and line_mask.any():
        skel = line_mask  # 已由 wrinkle 返回平滑曲线 mask
        base = rgb.copy()
        outline = cv2.dilate((skel > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        base[outline > 0] = (15, 15, 15)
        base[(skel > 0)] = (255, 255, 255)
        ov = Image.fromarray(base)
        buf = io.BytesIO(); ov.save(buf, format="JPEG", quality=85)
        overlay_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    else:
        overlay_b64 = None

    total_area_ratio = None  # 皱纹按曲线数计，不按面积（弥漫型）
    rec = {
        "photo_index": photo_index, "metric": "wrinkle", "status": status,
        "count": n_curves if n_curves > 0 else 0,
        "total_area_ratio": total_area_ratio,
        "regions": regions if n_curves > 0 else [],
        "severity_grade": severity,
        "detections": [],  # 皱纹无框
        "overlay_b64": overlay_b64,
        "avg_size": None, "max_size_ratio": None, "subtypes": None,
        "features": {"color_intensity": None, "inflammation": None,
                     "clustering": None, "symmetry": None, "texture": None},
        "oxidation_degree": None,
        "wrinkle_depth": depth,
        "wrinkle_types": wrinkle_types if n_curves > 0 else [],
        "not_supported": list(NOT_SUPPORTED.get("wrinkle", [])),
    }
    return rec
