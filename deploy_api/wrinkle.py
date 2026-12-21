"""皱纹 Stage 5 —— 多尺度方向性 Hessian 谷线检测 v2（商用安全、纯 CV、CPU）。

优化版：
- extract_clean_curves：O(P) 端点直走（无 connectedComponents/adj 字典），4 邻域优先 8 邻域追踪，
  分叉点切断后重算度数，只从端点出发原地置零追踪，闭环无端点天然跳过，弦弧比 + gaussian_filter1d 平滑。
- 分区循环：tight bbox 裁切跑 hessian（pad=ceil(max_sigma*3)+2，结果与全图严格一致），避免全图 gaussian_filter。

保持 WrinkleSegmenter.segment()/wrinkle_segment_fn seam、app.py 分派、细线渲染兼容；sensitivity 保留。
"""
import os
import threading

import numpy as np

import mediapipe as mp  # noqa: F401
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
NOSE_BASE = [129, 98, 97, 2, 326, 327, 358, 294, 278, 4, 48, 64, 115, 344, 209, 429]

ZONES = {
    "forehead": {
        "pts": [103, 67, 109, 10, 338, 297, 332, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300],
        "sigmas_rel": (0.010, 0.016, 0.024, 0.032),
        "angle_ranges": [(-22, 22)],
        "floor": 2.2,
        "min_depth_L": 4.5,
        "min_len_rel": 0.11,
        "min_chord_ratio": 0.82,
        "close_ksize": (9, 3),
        "color": (0, 255, 255),
    },
    "glabella": {
        "pts": [107, 66, 105, 151, 9, 296, 334, 336, 55, 285, 8],
        "sigmas_rel": (0.010, 0.018, 0.028),
        "angle_ranges": [(55, 90), (-90, -55)],
        "floor": 2.2,
        "min_depth_L": 5.5,
        "min_len_rel": 0.06,
        "min_chord_ratio": 0.78,
        "close_ksize": (3, 9),
        "color": (0, 165, 255),
    },
    "under_eye_R": {
        "pts": [33, 130, 25, 110, 24, 23, 22, 26, 112, 243, 133, 111, 117, 118, 119, 120, 121, 128],
        "sigmas_rel": (0.006, 0.010, 0.016),
        "angle_ranges": [(-35, 35)],
        "floor": 1.8,
        "min_depth_L": 4.5,
        "min_len_rel": 0.07,
        "min_chord_ratio": 0.78,
        "close_ksize": (7, 3),
        "color": (0, 255, 0),
    },
    "under_eye_L": {
        "pts": [362, 463, 341, 256, 252, 253, 254, 339, 255, 359, 263, 340, 346, 347, 348, 349, 350, 357],
        "sigmas_rel": (0.006, 0.010, 0.016),
        "angle_ranges": [(-35, 35)],
        "floor": 1.8,
        "min_depth_L": 4.5,
        "min_len_rel": 0.07,
        "min_chord_ratio": 0.78,
        "close_ksize": (7, 3),
        "color": (0, 255, 0),
    },
    "crow_R": {
        "pts": [226, 113, 46, 156, 35, 31, 111, 116, 143, 127, 162, 21, 71],
        "sigmas_rel": (0.007, 0.012, 0.020, 0.028),
        "angle_ranges": [(-50, 50)],
        "floor": 2.0,
        "min_depth_L": 4.5,
        "min_len_rel": 0.065,
        "min_chord_ratio": 0.76,
        "close_ksize": (7, 5),
        "color": (255, 200, 0),
    },
    "crow_L": {
        "pts": [446, 342, 276, 383, 265, 261, 340, 345, 372, 356, 389, 251, 301],
        "sigmas_rel": (0.007, 0.012, 0.020, 0.028),
        "angle_ranges": [(-50, 50)],
        "floor": 2.0,
        "min_depth_L": 4.5,
        "min_len_rel": 0.065,
        "min_chord_ratio": 0.76,
        "close_ksize": (7, 5),
        "color": (255, 200, 0),
    },
    "nasolabial_R": {
        "pts": [203, 206, 216, 212, 202, 210, 57, 186, 92, 165, 98, 209, 142, 36, 205, 207],
        "sigmas_rel": (0.014, 0.024, 0.036),
        "angle_ranges": [(-85, -18)],
        "floor": 1.6,
        "min_depth_L": 5.5,
        "min_len_rel": 0.08,
        "min_chord_ratio": 0.75,
        "close_ksize": (7, 7),
        "color": (255, 0, 255),
    },
    "nasolabial_L": {
        "pts": [423, 426, 436, 432, 422, 430, 287, 410, 322, 391, 327, 429, 371, 266, 425, 427],
        "sigmas_rel": (0.014, 0.024, 0.036),
        "angle_ranges": [(18, 85)],
        "floor": 1.6,
        "min_depth_L": 5.5,
        "min_len_rel": 0.08,
        "min_chord_ratio": 0.75,
        "close_ksize": (7, 7),
        "color": (255, 0, 255),
    },
}

ROI_TO_ZONES = {
    "wrinkles": None,
    "crow_feet": ["crow_R", "crow_L"],
    "nasolabial": ["nasolabial_R", "nasolabial_L"],
    "forehead": ["forehead"],
    "glabellar": ["glabella"],
}

_OFFSETS_8 = (
    (-1, 0), (1, 0), (0, -1), (0, 1),   # 4 邻域优先，避免跳过拐角像素
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
_K3 = np.ones((3, 3), dtype=np.uint8)


def _hull_mask(shape, pts, dilate_px=0):
    import cv2
    mask = np.zeros(shape, dtype=np.uint8)
    hull = cv2.convexHull(pts.astype(np.int32))
    cv2.fillPoly(mask, [hull], 255)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k)
    elif dilate_px < 0:
        d = abs(dilate_px)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d * 2 + 1, d * 2 + 1))
        mask = cv2.erode(mask, k)
    return mask > 0


def _build_valid_skin_mask(shape, lm, iod):
    import cv2
    h, w = shape
    skin = _hull_mask(shape, lm[FACE_OVAL], dilate_px=-max(5, int(iod * 0.045)))
    excl = np.zeros(shape, dtype=np.uint8)
    excl |= _hull_mask(shape, lm[RIGHT_EYE], dilate_px=max(7, int(iod * 0.062))).astype(np.uint8)
    excl |= _hull_mask(shape, lm[LEFT_EYE], dilate_px=max(7, int(iod * 0.062))).astype(np.uint8)
    r_outer = lm[33]; l_outer = lm[263]
    lash_r = max(8, int(iod * 0.085))
    cv2.circle(excl, (int(r_outer[0] - iod * 0.03), int(r_outer[1] - iod * 0.025)), lash_r, 1, -1)
    cv2.circle(excl, (int(l_outer[0] + iod * 0.03), int(l_outer[1] - iod * 0.025)), lash_r, 1, -1)
    excl |= _hull_mask(shape, lm[RIGHT_BROW], dilate_px=max(6, int(iod * 0.055))).astype(np.uint8)
    excl |= _hull_mask(shape, lm[LEFT_BROW], dilate_px=max(6, int(iod * 0.055))).astype(np.uint8)
    excl |= _hull_mask(shape, lm[LIPS], dilate_px=max(8, int(iod * 0.055))).astype(np.uint8)
    excl |= _hull_mask(shape, lm[NOSE_BASE], dilate_px=max(7, int(iod * 0.060))).astype(np.uint8)
    return skin & (excl == 0)


def get_mediapipe_skin_and_hair_masks(bgr, image_segmenter, iod):
    """用 selfie_multiclass_256x256（Apache 2.0）返回 (face_skin_mask, dilated_hair_mask)。

    hair=类1、face-skin=类3；hair_prob>0.20 外扩 max(8, iod*0.045) 得 hair_excl；
    skin_prob>0.45 得 face_skin。image_segmenter 为常驻单例（调用方建一次复用）。
    """
    h, w = bgr.shape[:2]
    import cv2
    rgb = bgr[:, :, ::-1]
    res = image_segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    hair_prob = res.confidence_masks[1].numpy_view().squeeze()
    skin_prob = res.confidence_masks[3].numpy_view().squeeze()
    if hair_prob.shape[:2] != (h, w):
        hair_prob = cv2.resize(hair_prob, (w, h), interpolation=cv2.INTER_LINEAR)
        skin_prob = cv2.resize(skin_prob, (w, h), interpolation=cv2.INTER_LINEAR)
    hair_bin = (hair_prob > 0.20).astype(np.uint8)
    hair_dilate = max(8, int(iod * 0.045))
    k_hair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hair_dilate * 2 + 1, hair_dilate * 2 + 1))
    hair_excl = cv2.dilate(hair_bin, k_hair) > 0
    face_skin = skin_prob > 0.45
    return face_skin, hair_excl


def _multiscale_valley_hessian(gray_f32, sigmas, angle_ranges):
    from scipy.ndimage import gaussian_filter
    best_resp = np.zeros_like(gray_f32, dtype=np.float32)
    for s in sigmas:
        s = max(0.8, float(s))
        hyy = gaussian_filter(gray_f32, sigma=s, order=(2, 0)) * (s ** 2)
        hxx = gaussian_filter(gray_f32, sigma=s, order=(0, 2)) * (s ** 2)
        hxy = gaussian_filter(gray_f32, sigma=s, order=(1, 1)) * (s ** 2)
        trace = hxx + hyy
        diff = hxx - hyy
        root = np.sqrt(diff * diff + 4.0 * hxy * hxy)
        l1 = 0.5 * (trace + root)
        l2 = 0.5 * (trace - root)
        resp = np.maximum(0.0, l1 - 2.2 * np.maximum(0.0, l2) - 0.5 * np.abs(np.minimum(0.0, l2)))
        phi = 0.5 * np.arctan2(2.0 * hxy, diff)
        theta_deg = np.degrees(phi) + 90.0
        theta_deg = ((theta_deg + 90.0) % 180.0) - 90.0
        dir_ok = np.zeros_like(resp, dtype=bool)
        for lo, hi in angle_ranges:
            dir_ok |= (theta_deg >= lo) & (theta_deg <= hi)
        resp = np.where(dir_ok, resp, 0.0)
        best_resp = np.maximum(best_resp, resp)
    return best_resp


def _extract_clean_curves(bw, min_len_px, min_chord_ratio=0.78, smooth_sigma=2.0):
    """O(P) 端点直走：无 connectedComponents / adj 字典。"""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from skimage.morphology import skeletonize
    skel = skeletonize(bw).astype(np.uint8)
    if not skel.any():
        return []
    skel_pad = np.pad(skel, 1, mode="constant")
    deg = cv2.filter2D(skel_pad, cv2.CV_8U, _K3, borderType=cv2.BORDER_CONSTANT) - skel_pad
    branch_pts = (skel_pad == 1) & (deg > 2)
    if branch_pts.any():
        skel_pad[branch_pts] = 0
        deg = cv2.filter2D(skel_pad, cv2.CV_8U, _K3, borderType=cv2.BORDER_CONSTANT) - skel_pad
    ep_ys, ep_xs = np.where((skel_pad == 1) & (deg == 1))
    curves = []
    for sy, sx in zip(ep_ys.tolist(), ep_xs.tolist()):
        if skel_pad[sy, sx] == 0:
            continue
        ordered = []
        y, x = sy, sx
        while True:
            skel_pad[y, x] = 0
            ordered.append((x - 1, y - 1))
            moved = False
            for dy, dx in _OFFSETS_8:
                ny, nx = y + dy, x + dx
                if skel_pad[ny, nx]:
                    y, x = ny, nx
                    moved = True
                    break
            if not moved:
                break
        if len(ordered) < min_len_px:
            continue
        arr = np.asarray(ordered, dtype=np.float32)
        diffs = np.diff(arr, axis=0)
        arc_len = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
        if arc_len < min_len_px:
            continue
        chord_len = float(np.linalg.norm(arr[-1] - arr[0]))
        if (chord_len / (arc_len + 1e-6)) < min_chord_ratio:
            continue
        xs_s = gaussian_filter1d(arr[:, 0], sigma=smooth_sigma, mode="nearest")
        ys_s = gaussian_filter1d(arr[:, 1], sigma=smooth_sigma, mode="nearest")
        curves.append(np.stack([xs_s, ys_s], axis=1).astype(np.int32))
    return curves


def filter_curves_by_depth(curves, L_img, offset_px, min_depth_L):
    """沿曲线法线两侧采样 L 亮度，depth = 0.5*(L_left+L_right) - L_center；
    保留 median(depth)>=min_depth_L 且 median(side_min)>=min_depth_L*0.35 的真实凹陷暗沟。"""
    h, w = L_img.shape[:2]
    kept = []
    for pts in curves:
        if len(pts) < 5:
            continue
        p = pts.astype(np.float32)
        dx = np.gradient(p[:, 0])
        dy = np.gradient(p[:, 1])
        norm = np.hypot(dx, dy) + 1e-6
        nx, ny = -dy / norm, dx / norm
        cx = np.clip(np.round(p[:, 0]).astype(np.int32), 0, w - 1)
        cy = np.clip(np.round(p[:, 1]).astype(np.int32), 0, h - 1)
        x1 = np.clip(np.round(p[:, 0] + offset_px * nx).astype(np.int32), 0, w - 1)
        y1 = np.clip(np.round(p[:, 1] + offset_px * ny).astype(np.int32), 0, h - 1)
        x2 = np.clip(np.round(p[:, 0] - offset_px * nx).astype(np.int32), 0, w - 1)
        y2 = np.clip(np.round(p[:, 1] - offset_px * ny).astype(np.int32), 0, h - 1)
        depth = 0.5 * (L_img[y1, x1] + L_img[y2, x2]) - L_img[cy, cx]
        side_min = np.minimum(L_img[y1, x1], L_img[y2, x2]) - L_img[cy, cx]
        if float(np.median(depth)) >= min_depth_L and float(np.median(side_min)) >= min_depth_L * 0.35:
            kept.append(pts)
    return kept


class WrinkleSegmenter:
    """纯 CV 多尺度方向性 Hessian 谷线检测 v2（优化版）。"""

    def __init__(self, face_landmarker_task=None, device="cpu", sensitivity=1.0,
                 seg_model_path=None):
        self.face_landmarker_task = face_landmarker_task
        self.device = device
        self.sensitivity = sensitivity
        self._landmarker = None
        self._image_segmenter = None
        # MediaPipe FaceLandmarker / ImageSegmenter 的 detect/segment 非线程安全
        self._landmarker_lock = threading.RLock()
        self._segmenter_lock = threading.RLock()
        if seg_model_path and os.path.exists(seg_model_path):
            opts = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=seg_model_path),
                output_category_mask=False,
                output_confidence_masks=True)
            self._image_segmenter = mp_vision.ImageSegmenter.create_from_options(opts)

    def _get_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        if not self.face_landmarker_task or not os.path.exists(self.face_landmarker_task):
            return None
        with self._landmarker_lock:
            if self._landmarker is not None:
                return self._landmarker
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.face_landmarker_task),
                num_faces=1)
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
            return self._landmarker

    def _detect(self, bgr):
        landmarker = self._get_landmarker()
        if landmarker is None:
            return None
        h, w = bgr.shape[:2]
        rgb = bgr[:, :, ::-1]
        with self._landmarker_lock:
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        return np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)

    def segment(self, image, roi_type="wrinkles"):
        import cv2
        from skimage.filters import apply_hysteresis_threshold

        rgb = np.asarray(image.convert("RGB"))
        bgr = rgb[:, :, ::-1]
        h, w = bgr.shape[:2]
        lm = self._detect(bgr)
        if lm is None:
            return {"masks": np.zeros((0, h, w), np.uint8), "rois": [], "n_px": [],
                    "n_curves": 0, "fallback": "no_face"}

        right_eye_c = lm[RIGHT_EYE].mean(axis=0)
        left_eye_c = lm[LEFT_EYE].mean(axis=0)
        iod = float(np.linalg.norm(left_eye_c - right_eye_c))
        valid_skin = _build_valid_skin_mask((h, w), lm, iod)
        if self._image_segmenter is not None:
            with self._segmenter_lock:
                mp_face_skin, mp_hair_excl = get_mediapipe_skin_and_hair_masks(
                    bgr, self._image_segmenter, iod)
            valid_skin = valid_skin & mp_face_skin & (~mp_hair_excl)

        L_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        L_smooth = cv2.bilateralFilter(L_raw, d=5, sigmaColor=10, sigmaSpace=5)

        target_zones = ROI_TO_ZONES.get(roi_type, ROI_TO_ZONES["wrinkles"])
        zones_to_run = target_zones if target_zones is not None else list(ZONES.keys())

        line_mask = np.zeros((h, w), dtype=np.uint8)
        rois, n_px, zone_curves = [], [], {}
        for name in zones_to_run:
            cfg = ZONES[name]
            roi = _hull_mask((h, w), lm[cfg["pts"]], dilate_px=0) & valid_skin
            ys, xs = np.where(roi)
            if ys.size < 100:
                continue

            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            sigmas = [iod * r for r in cfg["sigmas_rel"]]
            pad = int(np.ceil(max(sigmas) * 3.0)) + 2
            py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
            px0, px1 = max(0, x0 - pad), min(w, x1 + pad)

            L_crop = L_smooth[py0:py1, px0:px1]
            resp_pad = _multiscale_valley_hessian(L_crop, sigmas, cfg["angle_ranges"])
            resp_crop = resp_pad[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
            roi_crop = roi[y0:y1, x0:x1]
            resp_roi = np.where(roi_crop, resp_crop, 0.0)

            vals = resp_roi[roi_crop]
            floor = cfg["floor"] / max(0.3, self.sensitivity)
            high_th = floor * 1.50
            low_th = floor * 0.80

            bw = apply_hysteresis_threshold(resp_roi, low_th, high_th) & roi_crop
            if not bw.any():
                continue
            kw, kh = cfg["close_ksize"]
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
            bw_closed = cv2.morphologyEx(bw.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
            bw_closed &= roi_crop

            min_len_px = max(14, int(iod * cfg["min_len_rel"]))
            curves = _extract_clean_curves(bw_closed, min_len_px=min_len_px,
                                           min_chord_ratio=cfg["min_chord_ratio"], smooth_sigma=2.0)
            curves_full = [pts + np.array([x0, y0], dtype=np.int32) for pts in curves]
            offset_px = max(3, int(max(sigmas) * 1.4))
            min_depth_L = cfg.get("min_depth_L", 4.5) / max(0.3, self.sensitivity)
            curves_full = filter_curves_by_depth(curves_full, L_raw, offset_px=offset_px, min_depth_L=min_depth_L)
            zone_curves[name] = len(curves_full)
            for pts_full in curves_full:
                cv2.polylines(line_mask, [pts_full], isClosed=False, color=255, thickness=2)
            if curves_full:
                rois.append(name)
                n_px.append(int((line_mask > 0).sum()))

        total_curves = sum(zone_curves.values())
        if line_mask.any():
            masks = line_mask[None, :, :].astype(np.uint8)
        else:
            masks = np.zeros((0, h, w), np.uint8)
        return {"masks": masks, "rois": rois, "n_px": n_px,
                "n_curves": total_curves, "zone_curves": zone_curves, "fallback": None}
