"""真实 SAM3 分割器（常驻推理核心）——方式 A：单底座 + 多支路 LoRA + 动态 λ。

spec v2 §四.4.1：线上只保留 1 份 `sam3.pt`（唯一底座）+ N 份纯 `lora_adapter_*.pth`
（只含 (lora_A, lora_B) 增量）。启动时 `sam3_lora.apply_lora(base, rank, alpha)` 给
194 层（164 线性 + 30 注意力）套 LoRA 支路，把 N 个纯 adapter 预加载进显存 dict；
推理时按路由表切换「当前 adapter 的 (B·A) + λ」：
    W = base + (λ·α/r)·(B·A)
切换只 load 增量参数（<1ms），不读任何 3.36GB model_only 整包。

rank 兼容：黑头 r6_ep14 = rank16/alpha32，dark_circles/speckle = rank8/alpha16（二者
α/r 均为 2.0）。统一 apply_lora(rank=16, alpha=32)，rank8 插件按 rank 维零填充到 16
（零填充不改变 B·A，数学等价）。

路由（lam_policy.route_for_prompt）：
- blackheads/pustules/whiteheads → adapter=blackheads, λ=1.0（全脸）
- dark_circles → adapter=dark_circles, λ=1.0 + 眼周 ROI + 眼球排除（spec §3.3 Stage3）
- speckle → adapter=speckle, λ=1.0（全脸；SAM3 原生掩码约束 + CIELAB v2 泛红**剔除**在
  下游后处理完成，本模块不实现、也不做“补充泛红”分支）
- 其余 → λ=0（纯底座）

缓存铁律（spec §四.4.2）：本模块每个 segment() / segment_batch() 调用在 `_activate`
（切权重）之后 **总是重新计算 32 层 ViT 的 backbone_out**，天然不跨 adapter 复用；
`backbone_out` 是局部 state，请求结束即释放。同一 LoRA、同一 prompt 的多张图走
`set_image_batch()` 一次前向；超过 `MAX_SAM3_BATCH`（默认 5）时按块切开，避免 batch=8
把显存顶满。未实现“同 adapter 同图多 prompt 的浅拷贝复用”优化。

只在装有 sam3 + torch(cuda) 的推理机（4090）上导入本模块。
"""
import os
import sys
import threading

# 自定位 sam3-main 源码（sam3 包 + sam3_lora.py）到 sys.path，不依赖 PYTHONPATH：
# 本文件位于 <bundle>/deploy_api/segmenter.py，sam3-main 在 <bundle>/sam3-main。
# 这样直接 `python -m deploy_api.serve` 也能 import sam3_lora / from sam3 import ...
_SAM3_MAIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sam3-main")
if os.path.isdir(_SAM3_MAIN) and _SAM3_MAIN not in sys.path:
    sys.path.insert(0, _SAM3_MAIN)

import numpy as np

from .lam_policy import lambda_for_prompt, route_for_prompt

# MediaPipe 478 点眼周 ROI（与 e004_r1_roi.py / spec §3.3 一致）
_RIGHT_ARC_TOP = list(range(33, 134))          # 33..133
_RIGHT_LOWER = [111, 117, 118, 119, 100]
_LEFT_ARC_TOP = list(range(362, 262, -1))      # 362..263
_LEFT_LOWER = [329, 348, 347, 346, 340]
_RIGHT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_LEFT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 381, 380, 374, 373, 390, 249]
_BOTTOM_PAD = 0.20
_SIDE_MARGIN = 0.04
_MIN_ROI = 30  # 单眼 ROI 最小边长（放宽，允许侧脸/小脸的可用单眼）
MAX_SAM3_BATCH = 5  # 4090 实测 batch=5 仍留约 2.5GB；batch=8 只剩约 0.7GB


def _pad_lora_pair(A, B, target_rank):
    """把 (A, B) 沿 rank 维零填充到 target_rank（A 补行、B 补列），B·A 不变。"""
    r = int(A.shape[0])
    if r >= target_rank:
        return A, B
    pad = target_rank - r
    A_pad = np.pad(A, ((0, pad), (0, 0)))
    B_pad = np.pad(B, ((0, 0), (0, pad)))
    return A_pad, B_pad


class Sam3Segmenter:
    """加载一次底座 + 预载 N 个纯 LoRA 插件，按请求做单图分割。

    seam contract（与 app.py 约定）：
        segment(image, prompt, conf) -> dict
            "boxes":  np.ndarray (N,4) float32   # xyxy，全部候选
            "scores": np.ndarray (N,)  float32   # 全部候选分数
            "masks":  np.ndarray (N,H,W) uint8   # 每候选二值掩码（H,W=原图尺寸）
    """

    def __init__(self, base_path, adapter_paths, bpe_path,
                 device="cuda", resolution=1008, face_landmarker_task=None):
        import torch
        import sam3_lora
        from sam3 import build_sam3_image_model

        self._torch = torch
        self.device = device
        self.resolution = resolution
        self.face_landmarker_task = face_landmarker_task

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if os.environ.get("DEPLOY_DISABLE_CUDNN", "").lower() in ("1", "true", "yes", "on"):
            torch.backends.cudnn.enabled = False

        self.model = build_sam3_image_model(
            bpe_path=bpe_path, device=device, eval_mode=True,
            checkpoint_path=base_path, enable_segmentation=True,
            enable_inst_interactivity=False)

        # 预载 N 个纯 adapter，取最大 rank 作为统一支路 rank（黑头 rank16、dc/sp rank8）
        self.adapters = {}
        max_rank = 16
        for route, path in (adapter_paths or {}).items():
            if not path or not os.path.exists(path):
                continue
            ad = torch.load(path, map_location="cpu", weights_only=False)
            max_rank = max(max_rank, int(ad.get("rank", 0)))
            self.adapters[route] = ad
        self.rank = max_rank
        self.alpha = self.rank * 2.0  # α/r = 2.0（黑头 32/16、dc/sp 16/8 均为 2.0）

        self._lora_info = sam3_lora.apply_lora(self.model, self.rank, self.alpha)

        # λ=0 的零增量 + 各 adapter 的 (lora_A, lora_B) 统一 pad 到 self.rank
        self._zero_sd = {}
        self._adapter_sd = {}
        for name, p in self.model.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                self._zero_sd[name] = torch.zeros(p.shape, dtype=p.dtype, device=p.device)
        for route, ad in self.adapters.items():
            A, B = ad["lora_A"], ad["lora_B"]
            sd = {}
            for k, t in A.items():
                a = t.float().numpy()
                bkey = k.replace("lora_A", "lora_B", 1)
                b = B[bkey].float().numpy()
                a, b = _pad_lora_pair(a, b, self.rank)
                sd[k] = torch.from_numpy(a)
                sd[bkey] = torch.from_numpy(b)
            self._adapter_sd[route] = sd

        self.current = None

        from sam3.model.sam3_image_processor import Sam3Processor
        self.processor = Sam3Processor(self.model, resolution=self.resolution,
                                       device=self.device, confidence_threshold=0.0)

        self._landmarker = None
        # 进程内互斥锁：防止并发请求同时改 LoRA 权重/前向踩踏（纵深防御，app 层另有 semaphore）
        self._lock = threading.Lock()
        # FaceLandmarker.detect 非线程安全；与 SAM3 前向锁分开，避免 CPU ROI 堵住 GPU
        self._mp_lock = threading.RLock()

    def _activate(self, route, lam):
        key = (route, lam)
        if key == self.current:
            return
        if lam <= 0 or route not in self._adapter_sd:
            self.model.load_state_dict(self._zero_sd, strict=False)
        else:
            sd = self._adapter_sd[route]
            if lam == 1.0:
                self.model.load_state_dict(sd, strict=False)
            else:
                self.model.load_state_dict(
                    {n: lam * t for n, t in sd.items()}, strict=False)
        self.current = key

    def _run(self, image, prompt):
        # 缓存铁律：每次 _run 都重新 set_image（重算当前激活权重下的 ViT backbone_out），
        # 不跨 adapter 复用。backbone_out 是局部 state，函数返回即释放。
        with self._torch.inference_mode(), \
                self._torch.autocast(self.device, dtype=self._torch.bfloat16):
            state = self.processor.set_image(image)
            state = self.processor.set_text_prompt(prompt, state)
            boxes = state["boxes"].float().cpu().numpy()
            scores = state["scores"].float().cpu().numpy()
            masks = state["masks"].cpu().numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]
        masks = (masks > 0).astype(np.uint8)
        return boxes, scores, masks

    def _decode_grounding_item(self, outputs, index, img_h, img_w):
        """把 batched grounding 的第 index 张图解码成与 _run 相同的 boxes/scores/masks。"""
        torch = self._torch
        from sam3.model import box_ops
        from sam3.model.data_misc import interpolate

        pred_boxes = outputs["pred_boxes"]
        pred_logits = outputs["pred_logits"]
        pred_masks = outputs["pred_masks"]
        presence = outputs["presence_logit_dec"]
        if pred_boxes.ndim == 2:
            out_bbox, out_logits, out_masks = pred_boxes, pred_logits, pred_masks
            presence_i = presence
        else:
            out_bbox = pred_boxes[index]
            out_logits = pred_logits[index]
            out_masks = pred_masks[index]
            presence_i = presence[index]

        out_probs = out_logits.sigmoid()
        presence_score = presence_i.sigmoid()
        if presence_score.ndim == 0:
            presence_score = presence_score.view(1, 1)
        elif presence_score.ndim == 1:
            presence_score = presence_score.unsqueeze(-1)
        out_probs = (out_probs * presence_score).squeeze(-1)

        keep = out_probs > self.processor.confidence_threshold
        out_probs = out_probs[keep]
        out_masks = out_masks[keep]
        out_bbox = out_bbox[keep]

        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        scale = torch.tensor([img_w, img_h, img_w, img_h], device=boxes.device)
        boxes = boxes * scale[None, :]
        if out_masks.numel() == 0:
            masks = np.zeros((0, img_h, img_w), dtype=np.uint8)
        else:
            up = interpolate(
                out_masks.unsqueeze(1), (img_h, img_w),
                mode="bilinear", align_corners=False,
            ).sigmoid()
            masks = (up[:, 0] > 0.5).detach().cpu().numpy().astype(np.uint8)
        return (
            boxes.float().detach().cpu().numpy(),
            out_probs.float().detach().cpu().numpy(),
            masks,
        )

    def _run_batch_chunk(self, images, prompt):
        """同一 prompt 的一小块图一次前向；调用方已持锁并完成 _activate。"""
        torch = self._torch
        from sam3.model.data_misc import FindStage

        n = len(images)
        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            state = self.processor.set_image_batch(images)
            text_outputs = self.model.backbone.forward_text([prompt], device=self.device)
            state["backbone_out"].update(text_outputs)
            find = FindStage(
                img_ids=torch.arange(n, device=self.device, dtype=torch.long),
                text_ids=torch.zeros(n, device=self.device, dtype=torch.long),
                input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                input_points=None, input_points_mask=None,
            )
            outputs = self.model.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=find,
                geometric_prompt=self.model._get_dummy_prompt(num_prompts=n),
                find_target=None,
            )
            decoded = []
            for i, image in enumerate(images):
                decoded.append(self._decode_grounding_item(
                    outputs, i, image.height, image.width))
        return decoded

    def _run_batch(self, images, prompt):
        if len(images) == 1:
            return [self._run(images[0], prompt)]
        out = []
        for start in range(0, len(images), MAX_SAM3_BATCH):
            chunk = images[start:start + MAX_SAM3_BATCH]
            if len(chunk) == 1:
                out.append(self._run(chunk[0], prompt))
            else:
                out.extend(self._run_batch_chunk(chunk, prompt))
        return out

    # ---- dark_circles 眼周 ROI + 眼球排除（MediaPipe，失败回退全脸） ----
    def _get_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        if not self.face_landmarker_task or not os.path.exists(self.face_landmarker_task):
            return None
        with self._mp_lock:
            if self._landmarker is not None:
                return self._landmarker
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import vision
                opts = vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=self.face_landmarker_task),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=4, min_face_detection_confidence=0.2, min_tracking_confidence=0.2)
                self._landmarker = vision.FaceLandmarker.create_from_options(opts)
            except Exception:
                self._landmarker = None
            return self._landmarker

    def _eye_rois(self, image):
        """返回 list[(crop_PIL, x0, y0, eyeball_mask_uint8)]；无脸/异常返回 None。"""
        landmarker = self._get_landmarker()
        if landmarker is None:
            return None
        try:
            import cv2
            import mediapipe as mp
            rgb = np.asarray(image.convert("RGB"))
            h, w = rgb.shape[:2]
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with self._mp_lock:
                res = landmarker.detect(mp_img)
            faces = [np.array([[lm.x, lm.y] for lm in fl], dtype=np.float32)
                     for fl in (res.face_landmarks or [])]
            if not faces:
                return None
            prim = max(faces, key=lambda f: (f[:, 0].max() - f[:, 0].min())
                                             * (f[:, 1].max() - f[:, 1].min()))
            pts_px = prim * np.array([w, h])
            rois = []
            for arc, low, eye_ids in ((_LEFT_ARC_TOP, _LEFT_LOWER, _LEFT_EYE),
                                      (_RIGHT_ARC_TOP, _RIGHT_LOWER, _RIGHT_EYE)):
                top = pts_px[arc]
                bot = pts_px[low]
                x0 = min(top[:, 0].min(), bot[:, 0].min())
                y0 = top[:, 1].min()
                x1 = max(top[:, 0].max(), bot[:, 0].max())
                y1 = bot[:, 1].max()
                span = max(y1 - y0, 1.0)
                y1 = y1 + _BOTTOM_PAD * span
                m = _SIDE_MARGIN * (x1 - x0)
                x0, x1 = x0 - m, x1 + m
                xi0, yi0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
                xi1, yi1 = min(w, int(np.ceil(x1)) + 1), min(h, int(np.ceil(y1)) + 1)
                if (xi1 - xi0) < _MIN_ROI or (yi1 - yi0) < _MIN_ROI:
                    continue
                crop = image.crop((xi0, yi0, xi1, yi1))
                # 眼球排除掩码（crop 坐标）：眼睑多边形 fillPoly -> dilate k3
                eye_poly = pts_px[eye_ids].astype(np.int32).reshape(-1, 1, 2)
                excl_full = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(excl_full, [eye_poly], 255)
                excl = excl_full[yi0:yi1, xi0:xi1]
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                excl = cv2.dilate(excl, k, iterations=1)
                excl = (excl > 0).astype(np.uint8)
                rois.append((crop, xi0, yi0, excl))
            return rois if rois else None
        except Exception:
            return None

    def segment(self, image, prompt, conf):
        route = route_for_prompt(prompt)
        lam = lambda_for_prompt(prompt)

        if route == "dark_circles":
            rois = self._eye_rois(image)
            if rois is None:
                # 无脸/无清晰眼部：不回退全脸，直接返回明确提示码
                w, h = image.size
                return {"boxes": np.zeros((0, 4), np.float32),
                        "scores": np.zeros((0,), np.float32),
                        "masks": np.zeros((0, h, w), np.uint8),
                        "status": "no_face",
                        "detail": "未检测到清晰眼部，请正对镜头"}
            with self._lock:
                self._activate(route, lam)
                boxes_list, scores_list, masks_list = [], [], []
                w, h = image.size
                for (crop, x0, y0, excl) in rois:
                    cw, ch = crop.size
                    b, s, m = self._run(crop, prompt)
                    # 硬扣除眼球排除掩码（spec §3.3 Stage3）
                    if m.shape[0] == len(s) and excl.shape == (ch, cw):
                        m = m * (1 - excl[None, :, :])
                    if b.size:
                        b = b.copy()
                        b[:, [0, 2]] += x0
                        b[:, [1, 3]] += y0
                    full = np.zeros((len(s), h, w), dtype=np.uint8)
                    full[:, y0:y0 + ch, x0:x0 + cw] = m
                    boxes_list.append(b); scores_list.append(s); masks_list.append(full)
                boxes = np.concatenate(boxes_list) if boxes_list else np.zeros((0, 4), np.float32)
                scores = np.concatenate(scores_list) if scores_list else np.zeros((0,), np.float32)
                masks = np.concatenate(masks_list) if masks_list else np.zeros((0, h, w), np.uint8)
                return {"boxes": boxes, "scores": scores, "masks": masks}

        with self._lock:
            self._activate(route, lam)
            boxes, scores, masks = self._run(image, prompt)
        return {"boxes": boxes, "scores": scores, "masks": masks}

    def _dark_circles_from_rois(self, image, rois, decoded_iter):
        boxes_list, scores_list, masks_list = [], [], []
        w, h = image.size
        for (crop, x0, y0, excl), (b, s, m) in zip(rois, decoded_iter):
            cw, ch = crop.size
            if m.shape[0] == len(s) and excl.shape == (ch, cw):
                m = m * (1 - excl[None, :, :])
            if b.size:
                b = b.copy()
                b[:, [0, 2]] += x0
                b[:, [1, 3]] += y0
            full = np.zeros((len(s), h, w), dtype=np.uint8)
            full[:, y0:y0 + ch, x0:x0 + cw] = m
            boxes_list.append(b)
            scores_list.append(s)
            masks_list.append(full)
        boxes = np.concatenate(boxes_list) if boxes_list else np.zeros((0, 4), np.float32)
        scores = np.concatenate(scores_list) if scores_list else np.zeros((0,), np.float32)
        masks = np.concatenate(masks_list) if masks_list else np.zeros((0, h, w), np.uint8)
        return {"boxes": boxes, "scores": scores, "masks": masks}

    def segment_batch(self, images, prompt, conf):
        """同一 prompt 的多图分割。返回与逐张 segment() 相同结构的 list。"""
        del conf  # 与 segment() 一样返回全部候选，阈值由上层过滤
        if not images:
            return []
        route = route_for_prompt(prompt)
        lam = lambda_for_prompt(prompt)

        if route == "dark_circles":
            rois_per = [self._eye_rois(im) for im in images]
            crops = []
            owners = []
            for i, rois in enumerate(rois_per):
                if not rois:
                    continue
                for crop, x0, y0, excl in rois:
                    crops.append(crop)
                    owners.append(i)
            decoded = []
            if crops:
                with self._lock:
                    self._activate(route, lam)
                    decoded = self._run_batch(crops, prompt)
            grouped = {i: [] for i in range(len(images))}
            for item, owner in zip(decoded, owners):
                grouped[owner].append(item)
            results = []
            for i, image in enumerate(images):
                if not rois_per[i]:
                    w, h = image.size
                    results.append({
                        "boxes": np.zeros((0, 4), np.float32),
                        "scores": np.zeros((0,), np.float32),
                        "masks": np.zeros((0, h, w), np.uint8),
                        "status": "no_face",
                        "detail": "未检测到清晰眼部，请正对镜头",
                    })
                    continue
                results.append(self._dark_circles_from_rois(
                    image, rois_per[i], grouped[i]))
            return results

        with self._lock:
            self._activate(route, lam)
            decoded = self._run_batch(images, prompt)
        return [{"boxes": b, "scores": s, "masks": m} for b, s, m in decoded]
