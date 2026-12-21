"""生产入口：加载模型 → 创建 app → 单 worker 跑 uvicorn。

方式 A：单底座 sam3.pt + N 份纯 lora_adapter_*.pth（不读 model_only 整包）。
皱纹 Stage 5：纯 CV 谷线管线（Hessian + 谷深校验，CPU 无模型），与 SAM3 并行。

环境变量：
  DEPLOY_API_KEY           客户端 X-API-Key（为空则关闭鉴权，生产必填）
  DEPLOY_MAX_BYTES         图片体积上限（默认 20971520）
  DEPLOY_OVERLAY_MAX_EDGE  overlay 最长边（默认 1024）
  DEPLOY_OVERLAY_QUALITY   overlay JPEG 质量（默认 85）
  DEPLOY_DISABLE_CUDNN     置 1 禁用 cuDNN（个别环境 CUDNN 报错时用）
  DEPLOY_MAX_QUEUE         有界请求队列上限（默认 32，满则 503）
  DEPLOY_QUEUE_TIMEOUT     队列等待超时秒（默认 30，超时 503；/analyze 多图按张数放宽）
  DEPLOY_MAX_IMAGES        /analyze 单次最多图片数（默认 8）
"""
import argparse
import os

from .app import (DEFAULT_MAX_BYTES, DEFAULT_MAX_IMAGES, DEFAULT_MAX_QUEUE,
                  DEFAULT_OVERLAY_MAX_EDGE, DEFAULT_OVERLAY_QUALITY,
                  DEFAULT_QUEUE_TIMEOUT, create_app)
from .lam_policy import wrinkle_roi_for_prompt
from .segmenter import Sam3Segmenter

# 权重与词表默认放在 deploy_api 包的上一级目录（即 weights_bundle/），
# 使 bundle 自包含：底座 + 纯 adapter + bpe + deploy_api 同放一个目录即可跑。
_BUNDLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="SAM3FT-001 分割 API 服务")
    ap.add_argument("--base", default=os.path.join(_BUNDLE_DIR, "sam3.pt"))
    ap.add_argument("--adapter-blackheads",
                    default=os.path.join(_BUNDLE_DIR, "lora_adapter_r6_ep14.pth"),
                    help="黑头/白头/脓疱 纯 LoRA 插件（r6 ep14, rank16/alpha32）")
    ap.add_argument("--adapter-dark-circles",
                    default=os.path.join(_BUNDLE_DIR, "lora_adapter_dark_circles.pth"),
                    help="黑眼圈 纯 LoRA 插件（ckpt23, rank8/alpha16）")
    ap.add_argument("--adapter-speckle",
                    default=os.path.join(_BUNDLE_DIR, "lora_adapter_speckle.pth"),
                    help="色斑 纯 LoRA 插件（ckpt28, rank8/alpha16）")
    ap.add_argument("--face-landmarker-task",
                    default=os.path.join(_BUNDLE_DIR, "face_landmarker.task"),
                    help="MediaPipe FaceLandmarker .task 路径（dark_circles 眼周 ROI / 皱纹 ROI 用）")
    ap.add_argument("--seg-model",
                    default=os.path.join(_BUNDLE_DIR, "selfie_multiclass_256x256.tflite"),
                    help="MediaPipe selfie 分割模型（皮肤/头发掩码，清皱纹头发误检；置空字符串则关闭）")
    ap.add_argument("--bpe",
                    default=os.path.join(_BUNDLE_DIR, "bpe_simple_vocab_16e6.txt.gz"))
    ap.add_argument("--wrinkle-sensitivity", type=float, default=1.0,
                    help="皱纹检测灵敏度（默认 1.0，浅纹可 1.3~1.5）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    api_key = os.environ.get("DEPLOY_API_KEY") or None
    max_bytes = int(os.environ.get("DEPLOY_MAX_BYTES", DEFAULT_MAX_BYTES))
    overlay_max_edge = int(os.environ.get("DEPLOY_OVERLAY_MAX_EDGE", DEFAULT_OVERLAY_MAX_EDGE))
    overlay_quality = int(os.environ.get("DEPLOY_OVERLAY_QUALITY", DEFAULT_OVERLAY_QUALITY))
    max_queue = int(os.environ.get("DEPLOY_MAX_QUEUE", DEFAULT_MAX_QUEUE))
    queue_timeout = float(os.environ.get("DEPLOY_QUEUE_TIMEOUT", DEFAULT_QUEUE_TIMEOUT))
    max_images = int(os.environ.get("DEPLOY_MAX_IMAGES", DEFAULT_MAX_IMAGES))

    adapter_paths = {
        "blackheads": args.adapter_blackheads,
        "dark_circles": args.adapter_dark_circles,
        "speckle": args.adapter_speckle,
    }

    # 启动时加载底座 + 预载 N 个纯 adapter（阻塞；加载完才对外服务）
    seg = Sam3Segmenter(base_path=args.base, adapter_paths=adapter_paths,
                        bpe_path=args.bpe, device=args.device,
                        resolution=args.resolution,
                        face_landmarker_task=args.face_landmarker_task)

    # 皱纹 Stage 5：纯 CV 多尺度方向性 Hessian 谷线（无模型、CPU）
    wrinkle_segment_fn = None
    landmark_fn = None
    skin_mask_fn = None
    if args.face_landmarker_task and os.path.exists(args.face_landmarker_task):
        from .wrinkle import WrinkleSegmenter, get_mediapipe_skin_and_hair_masks
        wrinkle = WrinkleSegmenter(
            face_landmarker_task=args.face_landmarker_task,
            device=args.device, sensitivity=args.wrinkle_sensitivity,
            seg_model_path=args.seg_model or None)

        def wrinkle_segment_fn(image, prompt):
            roi = wrinkle_roi_for_prompt(prompt) or "wrinkles"
            return wrinkle.segment(image, roi)

        import numpy as _np

        # 与 wrinkle 内部 RLock 共用，避免 landmark_fn / 皱纹 detect 并发打同一单例
        def landmark_fn(image):
            bgr = _np.asarray(image.convert("RGB"))[:, :, ::-1]
            h, w = bgr.shape[:2]
            with wrinkle._landmarker_lock:
                lm = wrinkle._detect(bgr)
            if lm is None:
                return None
            return lm / _np.array([w, h], dtype=_np.float32)  # 归一化 0~1

        def skin_mask_fn(image):
            if wrinkle._image_segmenter is None:
                return None
            bgr = _np.asarray(image.convert("RGB"))[:, :, ::-1]
            with wrinkle._segmenter_lock:
                face_skin, _ = get_mediapipe_skin_and_hair_masks(
                    bgr, wrinkle._image_segmenter, 100.0)
            return face_skin

    app = create_app(seg.segment, segment_batch_fn=seg.segment_batch,
                     wrinkle_segment_fn=wrinkle_segment_fn,
                     landmark_fn=landmark_fn if wrinkle_segment_fn else None,
                     skin_mask_fn=skin_mask_fn if wrinkle_segment_fn else None,
                     api_key=api_key, max_bytes=max_bytes,
                     overlay_max_edge=overlay_max_edge,
                     overlay_quality=overlay_quality,
                     max_queue=max_queue, queue_timeout=queue_timeout,
                     max_images=max_images)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
