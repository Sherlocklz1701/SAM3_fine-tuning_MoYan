"""SAM3FT-001 分割服务 FastAPI 应用工厂。

seam：HTTP 边界 + 可注入的 `segment(image, prompt, conf) -> dict`。
测试注入 fake segmenter；生产注入 Sam3Segmenter.segment。
"""
import asyncio
import base64
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, ImageDraw
from starlette.concurrency import run_in_threadpool

from .lam_policy import is_wrinkle, lambda_for_prompt, lambda_reason, threshold_for_prompt
from .postprocess import filter_speckle_redness, filter_blackheads
from .metrics import build_metric_records, MODEL_VERSION

DEFAULT_MAX_BYTES = 20 * 1024 * 1024
DEFAULT_OVERLAY_MAX_EDGE = 1024
DEFAULT_OVERLAY_QUALITY = 85
DEFAULT_MAX_QUEUE = 32
DEFAULT_QUEUE_TIMEOUT = 30.0
DEFAULT_MAX_IMAGES = 8
OVERLAY_COLOR = (255, 90, 90)
# 掩码由 base 未训练分割头产出，无像素 GT（对齐 AGENTS.md 的 mask_quality_status 口径）
MASK_QUALITY = "insufficient_evidence"

_BASE_CAVEAT = ("masks are reference-level (base un-fine-tuned segmentation head; "
                "no pixel GT) — do not use for pixel-level metric / IoU / area")


class BoundedRequestQueue:
    """有界 FIFO 请求准入队列（threading 级别，共享于 /segment 与 /analyze）。

    - 执行槽（Semaphore(1)）保证同一时刻只有一个 SAM3 前向在跑（与 segmenter 的
      threading.Lock 形成双层串行）。
    - `_waiting` 计数为「已通过准入、仍在排队等执行槽」的请求数；达到 max_queue 即拒绝。
    - 等待执行槽超过 timeout 返回 "timeout"。
    """

    def __init__(self, max_queue: int = DEFAULT_MAX_QUEUE):
        self._max_queue = max(0, int(max_queue))
        self._exec = threading.Semaphore(1)
        self._waiting = 0
        self._cond = threading.Condition(threading.Lock())

    def acquire(self, timeout: float) -> str:
        """返回 'acquired' / 'full' / 'timeout'。"""
        # 执行槽空闲 → 直接执行（不占等待位）
        if self._exec.acquire(blocking=False):
            return "acquired"
        # 执行槽被占 → 进入等待队列（满则拒绝）
        with self._cond:
            if self._waiting >= self._max_queue:
                return "full"
            self._waiting += 1
        if self._exec.acquire(timeout=timeout):
            with self._cond:
                self._waiting -= 1
            return "acquired"
        with self._cond:
            self._waiting -= 1
        return "timeout"

    def release(self):
        self._exec.release()

    def depth(self) -> int:
        with self._cond:
            return self._waiting


def _open_rgb(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}")


def _render_overlay(img, union_mask, boxes, max_edge=DEFAULT_OVERLAY_MAX_EDGE,
                    quality=DEFAULT_OVERLAY_QUALITY) -> str:
    base = np.array(img).astype(np.uint8).copy()
    if union_mask is not None and int(union_mask.sum()) > 0:
        col = np.array(OVERLAY_COLOR, dtype=np.int16)
        blend = base.astype(np.int16)
        base[union_mask > 0] = (blend[union_mask > 0] * 0.55 + col * 0.45).astype(np.uint8)
    ov = Image.fromarray(base)
    d = ImageDraw.Draw(ov)
    for box in boxes:
        x0, y0, x1, y1 = [int(v) for v in box]
        d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=2)
    w, h = ov.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        ov = ov.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    ov.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _skeletonize(mask):
    """二值掩码 -> 单像素骨架（皱纹高对比细线用）。"""
    mask = (mask > 0).astype(np.uint8)
    if not mask.any():
        return mask
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask > 0).astype(np.uint8)
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2
        return cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    except Exception:  # noqa: BLE001
        pass
    import cv2
    skel = np.zeros_like(mask)
    img = mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while img.any():
        eroded = cv2.erode(img, k)
        opened = cv2.dilate(eroded, k)
        skel |= cv2.subtract(img, opened)
        img = eroded.copy()
    return skel


def _render_wrinkle_overlay(img, masks, max_edge=DEFAULT_OVERLAY_MAX_EDGE,
                            quality=DEFAULT_OVERLAY_QUALITY) -> str:
    """皱纹高对比细线描边（黑描边 + 白细线核心），非红色填充块。"""
    import cv2
    base = np.array(img).astype(np.uint8).copy()
    if masks is not None and masks.ndim == 3 and masks.shape[0] > 0:
        union = masks.max(axis=0)
        skel = _skeletonize(union)
        k = np.ones((3, 3), np.uint8)
        outline = cv2.dilate(skel, k, iterations=1)
        base[outline > 0] = (20, 20, 20)      # 近黑描边
        base[skel > 0] = (255, 255, 255)      # 白细线核心
    ov = Image.fromarray(base)
    w, h = ov.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        ov = ov.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    ov.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _caveat(prompt: str) -> str:
    caveat = _BASE_CAVEAT
    if lambda_for_prompt(prompt) < 1.0:
        caveat += ("; out-of-domain prompt -> lambda=0 pure base "
                   "(no LoRA adapter; generic acne / nostril / SAM3 native mask path)")
    return caveat


def _finalize_sam3_result(img, prompt, conf_val, result, name, overlay_max_edge, overlay_quality,
                          landmarks=None, skin_mask=None):
    """把 SAM3 segment_fn 原始结果处理成 /segment 响应结构；no_face 返回状态 dict。"""
    if result.get("status") == "no_face":
        return {"status": "no_face",
                "detail": result.get("detail", "未检测到清晰眼部，请正对镜头")}
    boxes = np.asarray(result["boxes"], dtype=np.float32)
    scores = np.asarray(result["scores"], dtype=np.float32)
    masks = np.asarray(result["masks"], dtype=np.uint8)
    sel = [i for i in range(len(scores)) if scores[i] >= conf_val]
    blackhead_stats = None
    if prompt == "blackheads" and sel and (landmarks is not None or skin_mask is not None):
        kept, blackhead_stats = filter_blackheads(
            np.asarray(img), boxes[sel], scores[sel], masks[sel], landmarks, skin_mask)
        sel = [sel[i] for i in kept]
    cielab_stats = None
    if prompt == "speckle" and sel:
        try:
            sel_masks = masks[sel] if (masks.ndim == 3 and masks.shape[0] == len(scores)) else None
            kept, cielab_stats = filter_speckle_redness(
                np.asarray(img, dtype=np.uint8), boxes[sel], scores[sel], sel_masks)
            sel = [sel[i] for i in kept]
        except Exception:  # noqa: BLE001
            cielab_stats = None
    sel_boxes = [boxes[i].tolist() for i in sel]
    sel_scores = [round(float(scores[i]), 4) for i in sel]
    union = None
    if sel and masks.ndim == 3 and masks.shape[0] == len(scores):
        union = masks[sel].max(axis=0) if len(sel) else None
        if union is not None:
            union = (union > 0).astype(np.uint8)
    overlay_b64 = _render_overlay(img, union, sel_boxes,
                                  max_edge=overlay_max_edge, quality=overlay_quality)
    w, h = img.size
    return {
        "prompt": prompt,
        "lambda": lambda_for_prompt(prompt),
        "lambda_reason": lambda_reason(prompt),
        "conf": conf_val,
        "mask_quality": MASK_QUALITY,
        "caveat": _caveat(prompt),
        "name": name,
        "size": [w, h],
        "n_ge_conf": len(sel),
        "cielab": cielab_stats,
        "blackhead_filter": blackhead_stats,
        "boxes": sel_boxes,
        "scores": sel_scores,
        "overlay_b64": overlay_b64,
    }


def _finalize_wrinkle_result(img, prompt, wrinkle_result, name, overlay_max_edge, overlay_quality):
    """把 WrinkleSegmenter 原始结果处理成 /segment 皱纹响应结构。"""
    wm = np.asarray(wrinkle_result["masks"], dtype=np.uint8)
    wrois = wrinkle_result.get("rois") or []
    wnpx = wrinkle_result.get("n_px") or []
    overlay_b64 = _render_wrinkle_overlay(img, wm, max_edge=overlay_max_edge, quality=overlay_quality)
    w, h = img.size
    return {
        "prompt": prompt,
        "lambda": None,  # 皱纹走纯 CV 谷线管线，非 SAM3 LoRA，λ 不适用
        "lambda_reason": lambda_reason(prompt),
        "conf": threshold_for_prompt(prompt),
        "mask_quality": MASK_QUALITY,
        "caveat": _caveat(prompt),
        "name": name,
        "size": [w, h],
        "n_ge_conf": len(wrois),
        "cielab": None,
        "wrinkle_rois": wrois,
        "wrinkle_n_px": wnpx,
        "boxes": [],
        "scores": [],
        "overlay_b64": overlay_b64,
    }


_ALL_CATEGORIES = ["blackheads", "dark_circles", "speckle", "wrinkles"]
_SAM3_STAGE_ORDER = {"blackheads": 0, "pustules": 0, "whiteheads": 0,
                     "dark_circles": 1, "speckle": 2}
_METRIC_SAM3_STAGES = [("blackheads", "blackhead"), ("speckle", "speckle"),
                       ("dark_circles", "black_rim_of_eye"), ("acne", "acne")]
_METRIC_SAM3_KEYS = ["blackhead", "speckle", "acne", "black_rim_of_eye"]


def _queue_timeout_for(n_images, queue_timeout):
    """多图一次请求只占 1 个队列槽；等待超时按图片数放宽。"""
    return float(queue_timeout) * max(1, int(n_images))


def _is_upload(item) -> bool:
    return hasattr(item, "read") and hasattr(item, "filename")


async def _collect_analyze_uploads(request: Request):
    """同时接受旧字段 file、重复 file、以及 files。"""
    form = await request.form()
    uploads = []
    for key in ("file", "files"):
        for item in form.getlist(key):
            if _is_upload(item):
                uploads.append(item)
    return uploads


async def _decode_upload(upload, max_bytes):
    data = await upload.read(max_bytes + 1) if max_bytes else await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    if max_bytes and len(data) > max_bytes:
        raise HTTPException(status_code=413,
                            detail=f"file exceeds {max_bytes} bytes")
    return _open_rgb(data), (getattr(upload, "filename", None) or "image")


def _prep_metric_cpu(img, landmark_fn, skin_mask_fn):
    lm = landmark_fn(img) if landmark_fn is not None else None
    skin = skin_mask_fn(img) if (lm is None and skin_mask_fn is not None) else None
    return lm, skin


def _prep_legacy_cpu(img, sam3_cats, landmark_fn, skin_mask_fn):
    lm = landmark_fn(img) if (landmark_fn is not None and "blackheads" in sam3_cats) else None
    skin = (skin_mask_fn(img) if (lm is None and skin_mask_fn is not None
                                  and "blackheads" in sam3_cats) else None)
    return lm, skin


def _postprocess_metric_sam3(img, prompt, conf, result, lm, skin):
    """SAM3 原始结果 → metric raw 条目（阈值过滤 / 黑头 / CIELAB）。"""
    if result is None:
        return None
    if result.get("status") == "no_face":
        return {"no_face": True}
    if result.get("status") in ("error", "busy"):
        return None
    sel = [i for i in range(len(result["scores"])) if result["scores"][i] >= conf]
    if prompt == "speckle" and sel:
        kept, stats = filter_speckle_redness(
            np.asarray(img), result["boxes"][sel], result["scores"][sel], result["masks"][sel])
        sel = [sel[i] for i in kept]
        return {"boxes": result["boxes"][sel], "scores": result["scores"][sel],
                "masks": result["masks"][sel], "cielab": stats}
    if prompt == "blackheads" and sel and (lm is not None or skin is not None):
        kept, bh_stats = filter_blackheads(
            np.asarray(img), result["boxes"][sel], result["scores"][sel], result["masks"][sel],
            lm, skin)
        sel = [sel[i] for i in kept]
        return {"boxes": result["boxes"][sel], "scores": result["scores"][sel],
                "masks": result["masks"][sel], "blackhead_filter": bh_stats}
    return {"boxes": result["boxes"][sel], "scores": result["scores"][sel],
            "masks": result["masks"][sel]}


def _run_wrinkle_metric(img, wrinkle_segment_fn):
    if wrinkle_segment_fn is None:
        return None
    rw = wrinkle_segment_fn(img, "wrinkles")
    return {"line_mask": rw["masks"][0] if rw["masks"].size else None,
            "n_curves": rw["n_curves"],
            "zone_curves": rw.get("zone_curves", {})}


def _run_stage_batch(images, prompt, conf, segment_fn, segment_batch_fn):
    """同一 prompt 优先一次 batch 前向；没有 batch 入口时逐张调用。"""
    if segment_batch_fn is not None and len(images) > 1:
        return segment_batch_fn(images, prompt, conf)
    return [segment_fn(img, prompt, conf) for img in images]


def _analyze_metric_batch(images, segment_fn, wrinkle_segment_fn, landmark_fn,
                          queue=None, queue_timeout=DEFAULT_QUEUE_TIMEOUT,
                          skin_mask_fn=None, segment_batch_fn=None):
    """跨图流水线：CPU（关键点/皱纹）并行；同一 prompt 的 SAM3 多图一次前向。"""
    n = len(images)
    timeout = _queue_timeout_for(n, queue_timeout)
    landmarks = [None] * n
    skins = [None] * n
    wrinkle_raw = [None] * n
    gpu_raw = [{} for _ in range(n)]

    def run_prep(i):
        try:
            landmarks[i], skins[i] = _prep_metric_cpu(images[i], landmark_fn, skin_mask_fn)
        except Exception:  # noqa: BLE001
            landmarks[i], skins[i] = None, None

    def run_wrinkle(i):
        try:
            wrinkle_raw[i] = _run_wrinkle_metric(images[i], wrinkle_segment_fn)
        except Exception:  # noqa: BLE001
            wrinkle_raw[i] = None

    def run_gpu():
        acquired = False
        if queue is not None:
            if queue.acquire(timeout) != "acquired":
                for i in range(n):
                    for key in _METRIC_SAM3_KEYS:
                        gpu_raw[i][key] = None
                return
            acquired = True
        try:
            for prompt, key in _METRIC_SAM3_STAGES:
                conf = threshold_for_prompt(prompt)
                try:
                    outs = _run_stage_batch(
                        images, prompt, conf, segment_fn, segment_batch_fn)
                except Exception:  # noqa: BLE001
                    outs = [{"status": "error"}] * n
                for i in range(n):
                    gpu_raw[i][key] = outs[i] if i < len(outs) else {"status": "error"}
        finally:
            if acquired:
                queue.release()

    workers = max(2, n * 2 + 1)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_gpu)]
        for i in range(n):
            futs.append(ex.submit(run_prep, i))
            futs.append(ex.submit(run_wrinkle, i))
        for fut in futs:
            fut.result()

    def build_one(i):
        img = images[i]
        w, h = img.size
        lm, skin = landmarks[i], skins[i]
        raw = {"wrinkle": wrinkle_raw[i]}
        for prompt, key in _METRIC_SAM3_STAGES:
            conf = threshold_for_prompt(prompt)
            try:
                raw[key] = _postprocess_metric_sam3(
                    img, prompt, conf, gpu_raw[i].get(key), lm, skin)
            except Exception:  # noqa: BLE001
                raw[key] = None
        try:
            return build_metric_records(img, raw, lm, w, h, photo_index=i)
        except Exception:  # noqa: BLE001
            failed = {k: None for k in ["blackhead", "wrinkle", "speckle", "acne",
                                        "black_rim_of_eye"]}
            return build_metric_records(img, failed, lm, w, h, photo_index=i)

    with ThreadPoolExecutor(max_workers=max(1, n)) as ex:
        per_image = list(ex.map(build_one, range(n)))
    records = []
    for recs in per_image:
        records.extend(recs)
    return records


def _analyze_legacy_batch(images, names, categories, segment_fn, wrinkle_segment_fn,
                          overlay_max_edge, overlay_quality, queue=None,
                          queue_timeout=DEFAULT_QUEUE_TIMEOUT, landmark_fn=None,
                          skin_mask_fn=None, segment_batch_fn=None):
    """legacy 跨图流水线；返回与上传顺序一致的 per-image 类别 dict 列表。"""
    sam3_cats = [c for c in categories if not is_wrinkle(c)]
    sam3_cats = sorted(sam3_cats, key=lambda c: _SAM3_STAGE_ORDER.get(c, 3))
    wrinkle_cats = [c for c in categories if is_wrinkle(c)]
    n = len(images)
    timeout = _queue_timeout_for(n, queue_timeout)
    landmarks = [None] * n
    skins = [None] * n
    gpu_raw = [{} for _ in range(n)]
    wrinkle_raw = [{} for _ in range(n)]

    def run_prep(i):
        try:
            landmarks[i], skins[i] = _prep_legacy_cpu(
                images[i], sam3_cats, landmark_fn, skin_mask_fn)
        except Exception:  # noqa: BLE001
            landmarks[i], skins[i] = None, None

    def run_wrinkles(i):
        for c in wrinkle_cats:
            try:
                wrinkle_raw[i][c] = wrinkle_segment_fn(images[i], c)
            except Exception as exc:  # noqa: BLE001
                wrinkle_raw[i][c] = {"status": "error", "detail": str(exc)}

    def run_gpu():
        if not sam3_cats:
            return
        acquired = False
        if queue is not None:
            status = queue.acquire(timeout)
            if status != "acquired":
                detail = ("server busy / queue timeout" if status == "timeout"
                          else "queue full")
                for i in range(n):
                    for c in sam3_cats:
                        gpu_raw[i][c] = {"status": "busy", "detail": detail}
                return
            acquired = True
        try:
            for c in sam3_cats:
                conf = threshold_for_prompt(c)
                try:
                    outs = _run_stage_batch(
                        images, c, conf, segment_fn, segment_batch_fn)
                    for i in range(n):
                        gpu_raw[i][c] = (conf, outs[i])
                except Exception as exc:  # noqa: BLE001
                    for i in range(n):
                        gpu_raw[i][c] = {"status": "error", "detail": str(exc)}
        finally:
            if acquired:
                queue.release()

    workers = max(2, n * 2 + 1)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = []
        if sam3_cats:
            futs.append(ex.submit(run_gpu))
        for i in range(n):
            if "blackheads" in sam3_cats:
                futs.append(ex.submit(run_prep, i))
            if wrinkle_cats:
                futs.append(ex.submit(run_wrinkles, i))
        for fut in futs:
            fut.result()

    def finalize_one(i):
        img, name = images[i], names[i]
        results = {}
        for c in sam3_cats:
            item = gpu_raw[i].get(c)
            if isinstance(item, dict) and item.get("status") in ("busy", "error"):
                results[c] = item
                continue
            try:
                conf, raw = item
                results[c] = _finalize_sam3_result(
                    img, c, conf, raw, name, overlay_max_edge, overlay_quality,
                    landmarks[i] if c == "blackheads" else None,
                    skins[i] if c == "blackheads" else None)
            except Exception as exc:  # noqa: BLE001
                results[c] = {"status": "error", "detail": str(exc)}
        for c in wrinkle_cats:
            raw = wrinkle_raw[i].get(c)
            if isinstance(raw, dict) and raw.get("status") == "error" and "masks" not in raw:
                results[c] = raw
                continue
            try:
                results[c] = _finalize_wrinkle_result(
                    img, c, raw, name, overlay_max_edge, overlay_quality)
            except Exception as exc:  # noqa: BLE001
                results[c] = {"status": "error", "detail": str(exc)}
        return results

    with ThreadPoolExecutor(max_workers=max(1, n)) as ex:
        return list(ex.map(finalize_one, range(n)))


def _analyze_sync(img, categories, segment_fn, wrinkle_segment_fn, name,
                  overlay_max_edge, overlay_quality, queue=None,
                  queue_timeout=DEFAULT_QUEUE_TIMEOUT, landmark_fn=None,
                  skin_mask_fn=None, segment_batch_fn=None):
    """单图 legacy 入口，内部走跨图流水线（N=1）。"""
    return _analyze_legacy_batch(
        [img], [name], categories, segment_fn, wrinkle_segment_fn,
        overlay_max_edge, overlay_quality, queue, queue_timeout,
        landmark_fn, skin_mask_fn, segment_batch_fn)[0]


def _analyze_metric_sync(img, segment_fn, wrinkle_segment_fn, landmark_fn,
                         queue=None, queue_timeout=DEFAULT_QUEUE_TIMEOUT,
                         skin_mask_fn=None, segment_batch_fn=None):
    """单图 metric 入口，内部走跨图流水线（N=1）。"""
    return _analyze_metric_batch(
        [img], segment_fn, wrinkle_segment_fn, landmark_fn,
        queue, queue_timeout, skin_mask_fn, segment_batch_fn)


def create_app(segment_fn: Callable, *, wrinkle_segment_fn: Optional[Callable] = None,
               landmark_fn: Optional[Callable] = None,
               skin_mask_fn: Optional[Callable] = None,
               segment_batch_fn: Optional[Callable] = None,
               api_key: Optional[str] = None,
               max_bytes: int = DEFAULT_MAX_BYTES,
               overlay_max_edge: int = DEFAULT_OVERLAY_MAX_EDGE,
               overlay_quality: int = DEFAULT_OVERLAY_QUALITY,
               max_queue: int = DEFAULT_MAX_QUEUE,
               queue_timeout: float = DEFAULT_QUEUE_TIMEOUT,
               max_images: int = DEFAULT_MAX_IMAGES) -> FastAPI:
    app = FastAPI(title="SAM3FT-001 segmentation API")
    # 有界 FIFO 准入队列：SAM3 串行（/segment 与 /analyze 共用），皱纹 CPU 不占队列
    queue = BoundedRequestQueue(max_queue)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "queue_depth": queue.depth()}

    @app.get("/readyz")
    def readyz():
        # 模型在 serve.py 启动阶段已加载完毕，服务才开始对外；故恒为 ready。
        return {"status": "ready"}

    @app.post("/segment")
    async def segment(request: Request,
                      file: Optional[UploadFile] = File(None),
                      prompt: str = Form(""),
                      conf: Optional[float] = Form(None)):
        # 鉴权
        if api_key:
            provided = request.headers.get("x-api-key")
            if not provided or provided != api_key:
                raise HTTPException(status_code=401,
                                    detail="invalid or missing X-API-Key")
        # 校验
        if file is None:
            raise HTTPException(status_code=400, detail="file is required")
        prompt = (prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        # 置信度：请求没显式给 conf 时用该 prompt 的分档默认值；给了就沿用请求值。
        conf_val = float(conf) if conf is not None else threshold_for_prompt(prompt)

        # 流式限额读取：只读 max_bytes+1 字节，超限即拒，避免超大文件先吃满内存。
        data = await file.read(max_bytes + 1) if max_bytes else await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty file")
        if max_bytes and len(data) > max_bytes:
            raise HTTPException(status_code=413,
                                detail=f"file exceeds {max_bytes} bytes")
        img = _open_rgb(data)

        w, h = img.size
        is_wr = is_wrinkle(prompt) and wrinkle_segment_fn is not None
        # 皱纹纯 CPU 不走 SAM3 队列（并行）；SAM3 走有界 FIFO 准入队列（排队而非立即 503）
        if is_wr:
            wrinkle_result = await run_in_threadpool(wrinkle_segment_fn, img, prompt)
        else:
            status = await run_in_threadpool(queue.acquire, queue_timeout)
            if status != "acquired":
                detail = ("server busy / queue timeout" if status == "timeout"
                          else "queue full, retry later")
                raise HTTPException(status_code=503, detail=detail)
            try:
                result = await run_in_threadpool(segment_fn, img, prompt, conf_val)
            finally:
                queue.release()

        # 皱纹分支：纯 CV 谷线掩码，高对比细线渲染
        if is_wr:
            return _finalize_wrinkle_result(img, prompt, wrinkle_result,
                                            file.filename or "image",
                                            overlay_max_edge, overlay_quality)

        # SAM3 分支（原有逻辑）
        if result.get("status") == "no_face":
            raise HTTPException(status_code=422,
                                detail=result.get("detail", "未检测到清晰眼部，请正对镜头"))
        lm = None
        skin = None
        if prompt == "blackheads" and landmark_fn is not None:
            lm = await run_in_threadpool(landmark_fn, img)
            if lm is None and skin_mask_fn is not None:
                skin = await run_in_threadpool(skin_mask_fn, img)
        return _finalize_sam3_result(img, prompt, conf_val, result,
                                     file.filename or "image",
                                     overlay_max_edge, overlay_quality, lm, skin)

    @app.post("/analyze")
    async def analyze(request: Request,
                      categories: str = Form("all"),
                      format: str = Form("metric")):
        # 鉴权 + 校验（与 /segment 同）
        if api_key:
            provided = request.headers.get("x-api-key")
            if not provided or provided != api_key:
                raise HTTPException(status_code=401,
                                    detail="invalid or missing X-API-Key")

        uploads = await _collect_analyze_uploads(request)
        if not uploads:
            raise HTTPException(status_code=400, detail="file is required")
        if len(uploads) > max_images:
            raise HTTPException(
                status_code=400,
                detail=f"too many files: {len(uploads)} exceeds max {max_images}")

        cats = [c.strip() for c in categories.split(",") if c.strip()]
        if not cats or "all" in cats:
            cats = list(_ALL_CATEGORIES)

        images, names = [], []
        for upload in uploads:
            img, name = await _decode_upload(upload, max_bytes)
            images.append(img)
            names.append(name)

        # 多图一次请求占 1 个队列槽；同一 prompt 的 SAM3 多图一次前向，皱纹 CPU 并行
        if format == "legacy":
            per_image = await run_in_threadpool(
                _analyze_legacy_batch, images, names, cats, segment_fn,
                wrinkle_segment_fn, overlay_max_edge, overlay_quality,
                queue, queue_timeout, landmark_fn, skin_mask_fn, segment_batch_fn)
            if len(images) == 1:
                return {"results": per_image[0]}
            return {"results": [
                {"photo_index": i, "name": names[i], "results": per_image[i]}
                for i in range(len(images))
            ]}
        records = await run_in_threadpool(
            _analyze_metric_batch, images, segment_fn, wrinkle_segment_fn,
            landmark_fn, queue, queue_timeout, skin_mask_fn, segment_batch_fn)
        return {"model_version": MODEL_VERSION, "results": records}

    return app
