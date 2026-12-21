"""HTTP 边界测试：用 fake segmenter 验证 /segment 契约（无 GPU）。"""
import asyncio
import base64
import io
import threading
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deploy_api.app import create_app

def make_png_bytes(w=100, h=80, color=(200, 200, 200)):
    img = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


PNG_BYTES = make_png_bytes()


def fake_segment(image, prompt, conf):
    w, h = image.size
    masks = np.zeros((2, h, w), dtype=np.uint8)
    masks[0, 10:40, 10:40] = 1
    masks[1, 50:80, 50:80] = 1
    return {
        "boxes": np.array([[10, 10, 40, 40], [50, 50, 80, 80]], dtype=np.float32),
        "scores": np.array([0.9, 0.5], dtype=np.float32),
        "masks": masks,
    }


def fake_wrinkle_segment(image, prompt):
    w, h = image.size
    masks = np.zeros((2, h, w), dtype=np.uint8)
    masks[0, 5:25, 5:25] = 1
    masks[1, 60:90, 60:90] = 1
    return {"masks": masks, "rois": ["forehead", "glabellar"],
            "n_px": [100, 200], "fallback": None}


def make_client(segment_fn=fake_segment, **kwargs):
    app = create_app(segment_fn, **kwargs)
    return TestClient(app)


def _post(client, prompt="blackheads", png=PNG_BYTES, conf=None, api_key=None):
    headers = {"X-API-Key": api_key} if api_key else {}
    data = {"prompt": prompt}
    if conf is not None:
        data["conf"] = str(conf)
    return client.post(
        "/segment",
        files={"file": ("skin.png", png, "image/png")},
        data=data,
        headers=headers,
    )


def test_healthz():
    body = make_client().get("/healthz").json()
    assert body["status"] == "ok"
    assert body["queue_depth"] == 0


def test_readyz():
    assert make_client().get("/readyz").json() == {"status": "ready"}


def test_segment_success_shape():
    # 显式给 conf=0.3，验证请求值覆盖分档默认值
    r = _post(make_client(), prompt="blackheads", conf=0.3)
    assert r.status_code == 200
    body = r.json()
    assert body["prompt"] == "blackheads"
    assert body["lambda"] == 1.0
    assert body["conf"] == 0.3
    assert body["mask_quality"] == "insufficient_evidence"
    assert "reference-level" in body["caveat"]
    assert body["size"] == [100, 80]
    assert body["n_ge_conf"] == 2
    assert body["boxes"] == [[10.0, 10.0, 40.0, 40.0], [50.0, 50.0, 80.0, 80.0]]
    assert body["scores"] == [0.9, 0.5]


def test_threshold_defaults_per_prompt():
    for prompt, thr in [("blackheads", 0.55), ("pustules", 0.65), ("whiteheads", 0.50),
                        ("dark_circles", 0.50), ("speckle", 0.50), ("acne", 0.50),
                        ("wrinkles", 0.50)]:
        body = _post(make_client(), prompt=prompt).json()
        assert body["conf"] == thr, (prompt, body["conf"])


def test_overlay_is_valid_jpeg():
    body = _post(make_client()).json()
    raw = base64.b64decode(body["overlay_b64"])
    img = Image.open(io.BytesIO(raw))
    assert img.format == "JPEG"


def test_lambda_out_of_domain():
    body = _post(make_client(), prompt="acne").json()
    assert body["lambda"] == 0.0
    assert "pure base" in body["lambda_reason"]
    assert "out-of-domain" in body["caveat"]


def test_wrinkle_dispatch():
    calls = {"wrinkle": 0, "sam3": 0}

    def track_segment(image, prompt, conf):
        calls["sam3"] += 1
        return fake_segment(image, prompt, conf)

    def track_wrinkle(image, prompt):
        calls["wrinkle"] += 1
        return fake_wrinkle_segment(image, prompt)

    c = make_client(segment_fn=track_segment, wrinkle_segment_fn=track_wrinkle)
    body = _post(c, prompt="wrinkles").json()
    assert calls["wrinkle"] == 1 and calls["sam3"] == 0
    assert body["wrinkle_rois"] == ["forehead", "glabellar"]
    assert body["wrinkle_n_px"] == [100, 200]
    assert body["lambda"] is None
    assert body["boxes"] == []
    assert body["scores"] == []


def test_wrinkle_dispatch_falls_back_when_no_wrinkle_fn():
    # 未注入 wrinkle_segment_fn 时，wrinkle prompt 回退到 SAM3 segment_fn
    calls = {"sam3": 0}

    def track_segment(image, prompt, conf):
        calls["sam3"] += 1
        return fake_segment(image, prompt, conf)

    c = make_client(segment_fn=track_segment)  # 无 wrinkle_segment_fn
    body = _post(c, prompt="wrinkles").json()
    assert calls["sam3"] == 1
    assert "wrinkle_rois" not in body
    assert body["lambda"] == 0.0  # wrinkle 归 base，λ=0


def test_dark_circles_no_face_returns_422():
    def fake_no_face(image, prompt, conf):
        w, h = image.size
        return {"boxes": np.zeros((0, 4), np.float32),
                "scores": np.zeros((0,), np.float32),
                "masks": np.zeros((0, h, w), np.uint8),
                "status": "no_face",
                "detail": "未检测到清晰眼部，请正对镜头"}

    c = make_client(segment_fn=fake_no_face)
    r = _post(c, prompt="dark_circles")
    assert r.status_code == 422
    assert "眼部" in r.json()["detail"]


def test_dark_circles_single_eye_ok():
    # 单眼可用：fake segmenter 返回正常结果（无 no_face status）→ 不 422，正常返回
    def fake_single_eye(image, prompt, conf):
        w, h = image.size
        return {"boxes": np.array([[10, 10, 40, 40]], dtype=np.float32),
                "scores": np.array([0.9], dtype=np.float32),
                "masks": np.ones((1, h, w), dtype=np.uint8)}

    c = make_client(segment_fn=fake_single_eye)
    r = _post(c, prompt="dark_circles")
    assert r.status_code == 200
    body = r.json()
    assert body["n_ge_conf"] == 1
    assert body["boxes"] == [[10.0, 10.0, 40.0, 40.0]]


def test_analyze_parallel():
    sam3_running = threading.Event()
    wrinkle_seen_sam3 = threading.Event()

    def fake_segment_slow(image, prompt, conf):
        sam3_running.set()
        time.sleep(0.15)
        sam3_running.clear()
        return fake_segment(image, prompt, conf)

    def fake_wrinkle_slow(image, prompt):
        time.sleep(0.05)  # 等 SAM3 启动
        if sam3_running.is_set():
            wrinkle_seen_sam3.set()
        return fake_wrinkle_segment(image, prompt)

    c = make_client(segment_fn=fake_segment_slow, wrinkle_segment_fn=fake_wrinkle_slow)
    r = c.post("/analyze",
               files={"file": ("skin.png", PNG_BYTES, "image/png")},
               data={"categories": "speckle,wrinkles", "format": "legacy"})
    assert r.status_code == 200
    body = r.json()
    assert "speckle" in body["results"]
    assert "wrinkles" in body["results"]
    assert body["results"]["speckle"]["boxes"] is not None
    assert body["results"]["wrinkles"]["wrinkle_rois"] == ["forehead", "glabellar"]
    # 皱纹线程执行时 SAM3 仍在跑 → 两条线程确实并发
    assert wrinkle_seen_sam3.is_set()


def test_analyze_no_wrinkle_only_sam3():
    calls = {"sam3": 0, "wrinkle": 0}

    def track_segment(image, prompt, conf):
        calls["sam3"] += 1
        return fake_segment(image, prompt, conf)

    def track_wrinkle(image, prompt):
        calls["wrinkle"] += 1
        return fake_wrinkle_segment(image, prompt)

    c = make_client(segment_fn=track_segment, wrinkle_segment_fn=track_wrinkle)
    r = c.post("/analyze",
               files={"file": ("skin.png", PNG_BYTES, "image/png")},
               data={"categories": "speckle", "format": "legacy"})
    assert r.status_code == 200
    body = r.json()
    assert list(body["results"].keys()) == ["speckle"]
    assert calls["sam3"] == 1 and calls["wrinkle"] == 0


def test_analyze_single_category_equiv_segment():
    c = make_client()
    r = c.post("/analyze",
               files={"file": ("skin.png", PNG_BYTES, "image/png")},
               data={"categories": "blackheads", "format": "legacy"})
    assert r.status_code == 200
    body = r.json()
    seg = _post(make_client(), prompt="blackheads").json()  # 默认 conf=0.55，与 analyze 一致
    assert body["results"]["blackheads"]["boxes"] == seg["boxes"]
    assert body["results"]["blackheads"]["n_ge_conf"] == seg["n_ge_conf"]


def test_conf_filters_candidates():
    body = _post(make_client(), conf=0.7).json()
    assert body["n_ge_conf"] == 1
    assert body["scores"] == [0.9]


def test_auth_required():
    c = make_client(api_key="secret")
    assert _post(c).status_code == 401
    assert _post(c, api_key="wrong").status_code == 401
    assert _post(c, api_key="secret").status_code == 200


def test_auth_disabled_when_no_key():
    c = make_client(api_key=None)
    assert _post(c).status_code == 200


def test_missing_file():
    c = make_client()
    r = c.post("/segment", data={"prompt": "blackheads"})
    assert r.status_code == 400


def test_missing_prompt():
    c = make_client()
    r = c.post("/segment", files={"file": ("skin.png", PNG_BYTES, "image/png")})
    assert r.status_code == 400


def test_size_limit():
    c = make_client(max_bytes=10)
    r = _post(c)
    assert r.status_code == 413


def test_invalid_image():
    c = make_client()
    r = c.post(
        "/segment",
        files={"file": ("bad.png", b"not-an-image", "image/png")},
        data={"prompt": "blackheads"},
    )
    assert r.status_code == 400


def test_queue_waits_not_immediate_503():
    started = threading.Event()
    release = threading.Event()

    def blocking_segment(image, prompt, conf):
        started.set()
        release.wait(timeout=5)
        return fake_segment(image, prompt, conf)

    app = create_app(blocking_segment)  # 默认 max_queue=32, timeout=30

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            async def post():
                return await c.post(
                    "/segment",
                    files={"file": ("skin.png", PNG_BYTES, "image/png")},
                    data={"prompt": "blackheads"},
                )

            t1 = asyncio.create_task(post())
            for _ in range(500):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()
            t2 = asyncio.create_task(post())  # 第二个请求排队，不立即 503
            await asyncio.sleep(0.1)
            assert not t2.done()  # 仍在排队
            release.set()
            r1 = await t1
            r2 = await t2
            return r1.status_code, r2.status_code

    s1, s2 = asyncio.run(run())
    assert s1 == 200
    assert s2 == 200  # 排队后逐个完成


def test_queue_full_rejects():
    started = threading.Event()
    release = threading.Event()

    def blocking_segment(image, prompt, conf):
        started.set()
        release.wait(timeout=5)
        return fake_segment(image, prompt, conf)

    app = create_app(blocking_segment, max_queue=0)  # 无等待位：满即拒

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            async def post():
                return await c.post(
                    "/segment",
                    files={"file": ("skin.png", PNG_BYTES, "image/png")},
                    data={"prompt": "blackheads"},
                )

            t1 = asyncio.create_task(post())
            for _ in range(500):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()
            r2 = await post()  # 队列满（max_queue=0）→ 立即 503
            release.set()
            r1 = await t1
            return r1.status_code, r2.status_code, r2.json()

    s1, s2, body2 = asyncio.run(run())
    assert s1 == 200
    assert s2 == 503
    assert "queue full" in body2["detail"]


def test_queue_timeout_503():
    started = threading.Event()
    release = threading.Event()

    def blocking_segment(image, prompt, conf):
        started.set()
        release.wait(timeout=5)
        return fake_segment(image, prompt, conf)

    app = create_app(blocking_segment, queue_timeout=0.1)

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            async def post():
                return await c.post(
                    "/segment",
                    files={"file": ("skin.png", PNG_BYTES, "image/png")},
                    data={"prompt": "blackheads"},
                )

            t1 = asyncio.create_task(post())
            for _ in range(500):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()
            r2 = await post()  # 排队超时 → 503
            release.set()
            r1 = await t1
            return r1.status_code, r2.status_code, r2.json()

    s1, s2, body2 = asyncio.run(run())
    assert s1 == 200
    assert s2 == 503
    assert "queue timeout" in body2["detail"]


def _fake_landmarks(image):
    lm = np.zeros((478, 2), np.float32)
    for i in range(478):
        ang = i / 478.0 * 2 * np.pi
        lm[i] = [0.5 + 0.25 * np.cos(ang), 0.5 + 0.35 * np.sin(ang)]
    # 鼻部关键点给合理位置（鼻翼 129/358 水平分开）
    lm[129] = [0.42, 0.60]; lm[358] = [0.58, 0.60]
    lm[49] = [0.47, 0.62]; lm[279] = [0.53, 0.62]
    lm[48] = [0.44, 0.58]; lm[278] = [0.56, 0.58]
    lm[64] = [0.46, 0.64]; lm[294] = [0.54, 0.64]
    lm[1] = [0.50, 0.55]
    return lm


def _fake_metric_segment(image, prompt, conf):
    w, h = image.size
    boxes = {"blackheads": [[10, 10, 40, 40], [50, 50, 80, 80]],
             "speckle": [[20, 20, 45, 45]],
             "dark_circles": [[30, 30, 60, 60]],
             "acne": []}.get(prompt, [])
    b = np.array(boxes, np.float32).reshape(-1, 4) if boxes else np.zeros((0, 4), np.float32)
    n = len(b)
    return {"boxes": b, "scores": np.full(n, 0.9, np.float32),
            "masks": np.ones((n, h, w), np.uint8) if n else np.zeros((0, h, w), np.uint8)}


def _fake_metric_wrinkle(image, prompt):
    w, h = image.size
    return {"masks": np.ones((1, h, w), np.uint8), "n_curves": 6,
            "zone_curves": {"forehead": 2, "crow_R": 1, "crow_L": 1, "nasolabial_L": 2}}


_METRIC_PNG = make_png_bytes(1000, 800)


def test_analyze_metric_structure():
    c = make_client(segment_fn=_fake_metric_segment, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files={"file": ("skin.png", _METRIC_PNG, "image/png")},
               data={"categories": "all"})
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "skin-detect-v2.1"
    results = body["results"]
    assert [rec["metric"] for rec in results] == \
        ["blackhead", "wrinkle", "speckle", "acne", "black_rim_of_eye"]
    required = ["photo_index", "metric", "status", "count", "total_area_ratio",
                "regions", "severity_grade", "detections", "overlay_b64"]
    for rec in results:
        for f in required:
            assert f in rec, (rec["metric"], f)
    assert results[0]["status"] == "detected" and results[0]["count"] == 2
    assert results[3]["status"] == "no_detection" and results[3]["count"] == 0


def test_analyze_metric_not_supported():
    c = make_client(segment_fn=_fake_metric_segment, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files={"file": ("skin.png", _METRIC_PNG, "image/png")},
               data={"categories": "all"})
    body = r.json()
    for rec in body["results"]:
        for f in rec.get("not_supported", []):
            assert f in rec and rec[f] is None, (rec["metric"], f)
    bh = body["results"][0]
    assert bh["subtypes"] is None and bh["oxidation_degree"] is None
    assert "subtypes" in bh["not_supported"] and "oxidation_degree" in bh["not_supported"]


def test_analyze_metric_no_face():
    """无脸（landmarks=None）时 metric 构建不崩（回归：_face_area 曾 lm[FACE_OVAL] 崩）。"""
    def seg_no_face(image, prompt, conf):
        if prompt == "dark_circles":
            return {"status": "no_face"}  # 无脸 → 黑眼圈返回 no_face
        return _fake_metric_segment(image, prompt, conf)
    c = make_client(segment_fn=seg_no_face, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=lambda img: None)
    r = c.post("/analyze", files={"file": ("skin.png", _METRIC_PNG, "image/png")},
               data={"categories": "all"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 5
    for rec in results:
        assert rec["status"] in ("detected", "no_detection", "failed")
        # 无脸时 total_area_ratio 用整图面积兜底，不因 lm=None 崩
        assert rec["total_area_ratio"] is None or isinstance(rec["total_area_ratio"], (int, float))
    # 黑眼圈无脸 → failed + 友好提示
    eye = results[4]
    assert eye["metric"] == "black_rim_of_eye"
    assert eye["status"] == "failed"
    assert eye["detail"] == "未检测到清晰眼部，请正对镜头"


def test_filter_blackheads():
    from deploy_api.postprocess import filter_blackheads
    h, w = 1000, 800
    img = np.full((h, w, 3), 200, np.uint8)
    lm = np.zeros((478, 2), np.float32)
    lm[129] = [0.42, 0.60]; lm[358] = [0.58, 0.60]
    lm[49] = [0.47, 0.62]; lm[279] = [0.53, 0.62]
    lm[48] = [0.44, 0.58]; lm[278] = [0.56, 0.58]
    lm[64] = [0.46, 0.64]; lm[294] = [0.54, 0.64]
    lm[1] = [0.50, 0.55]
    # 鼻孔内（鼻尖/鼻翼附近）、大框、小框
    boxes = np.array([
        [380, 560, 420, 620],   # 鼻孔内 → nostril
        [100, 100, 700, 700],   # 大框 → large_box
        [100, 100, 110, 110],   # 小框 → kept
    ], np.float32)
    kept, stats = filter_blackheads(img, boxes, None, None, lm)
    reasons = {s["index"]: s["reason"] for s in stats}
    assert kept == [2]
    assert reasons[0] == "nostril"
    assert reasons[1] == "large_box"
    assert reasons[2] == "ok"


def test_detect_nostrils_cv():
    import cv2
    from deploy_api.postprocess import detect_nostrils_cv, filter_blackheads
    h, w = 200, 200
    img = np.full((h, w, 3), (200, 160, 140), np.uint8)  # 皮肤色
    cv2.ellipse(img, (80, 100), (12, 9), 0, 0, 360, (60, 50, 45), -1)   # 左鼻孔
    cv2.ellipse(img, (120, 100), (12, 9), 0, 0, 360, (60, 50, 45), -1)  # 右鼻孔
    skin = np.ones((h, w), bool)
    nostril_mask = detect_nostrils_cv(img, skin)
    assert nostril_mask is not None
    assert bool(nostril_mask[100, 80]) and bool(nostril_mask[100, 120])
    boxes = np.array([[75, 95, 85, 105], [40, 40, 60, 60]], np.float32)  # 洞内 + 保留
    kept, stats = filter_blackheads(img, boxes, None, None, None, skin)
    assert kept == [1]
    assert stats[0]["reason"] == "nostril"


def test_analyze_single_file_metric_and_legacy_shape_unchanged():
    c = make_client(segment_fn=_fake_metric_segment, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    metric = c.post("/analyze", files={"file": ("skin.png", _METRIC_PNG, "image/png")},
                    data={"categories": "all"})
    assert metric.status_code == 200
    body = metric.json()
    assert body["model_version"] == "skin-detect-v2.1"
    assert len(body["results"]) == 5
    assert [rec["photo_index"] for rec in body["results"]] == [0, 0, 0, 0, 0]
    assert [rec["metric"] for rec in body["results"]] == \
        ["blackhead", "wrinkle", "speckle", "acne", "black_rim_of_eye"]

    legacy_client = make_client(wrinkle_segment_fn=fake_wrinkle_segment)
    legacy = legacy_client.post("/analyze", files={"file": ("skin.png", PNG_BYTES, "image/png")},
                                data={"categories": "all", "format": "legacy"})
    assert legacy.status_code == 200
    results = legacy.json()["results"]
    assert isinstance(results, dict)
    assert "photo_index" not in results
    for cat in ("blackheads", "dark_circles", "speckle", "wrinkles"):
        assert cat in results


def _two_png_files(field="file"):
    a = make_png_bytes(100, 80, (200, 200, 200))
    b = make_png_bytes(100, 80, (180, 180, 180))
    return [
        (field, ("a.png", a, "image/png")),
        (field, ("b.png", b, "image/png")),
    ]


def test_analyze_multi_file_metric_repeated_file():
    c = make_client(segment_fn=_fake_metric_segment, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files=_two_png_files("file"), data={"categories": "all"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 10
    assert [rec["photo_index"] for rec in results] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert [rec["metric"] for rec in results] == \
        ["blackhead", "wrinkle", "speckle", "acne", "black_rim_of_eye"] * 2


def test_analyze_multi_file_metric_files_field():
    c = make_client(segment_fn=_fake_metric_segment, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files=_two_png_files("files"), data={"categories": "all"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 10
    assert [rec["photo_index"] for rec in results] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_analyze_multi_file_legacy_order():
    c = make_client(wrinkle_segment_fn=fake_wrinkle_segment)
    r = c.post("/analyze", files=_two_png_files("file"),
               data={"categories": "speckle,wrinkles", "format": "legacy"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert isinstance(results, list)
    assert [item["photo_index"] for item in results] == [0, 1]
    assert [item["name"] for item in results] == ["a.png", "b.png"]
    for item in results:
        assert "speckle" in item["results"]
        assert "wrinkles" in item["results"]


def test_analyze_multi_image_parallel_faster_than_serial():
    sam3_s = 0.08
    wrinkle_s = 0.22
    n = 2
    sam3_running = threading.Event()
    wrinkle_saw_other_sam3 = threading.Event()
    wrinkle_calls = {"n": 0}

    def slow_segment(image, prompt, conf):
        sam3_running.set()
        time.sleep(sam3_s)
        sam3_running.clear()
        return fake_segment(image, prompt, conf)

    def slow_wrinkle(image, prompt):
        wrinkle_calls["n"] += 1
        time.sleep(0.03)
        if sam3_running.is_set():
            wrinkle_saw_other_sam3.set()
        time.sleep(max(0.0, wrinkle_s - 0.03))
        return fake_wrinkle_segment(image, prompt)

    c = make_client(segment_fn=slow_segment, wrinkle_segment_fn=slow_wrinkle)
    t0 = time.perf_counter()
    r = c.post("/analyze", files=_two_png_files("file"),
               data={"categories": "speckle,wrinkles", "format": "legacy"})
    elapsed = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    assert wrinkle_calls["n"] == 2
    # 完全串行下界：每图 wrinkle+SAM3，两图相加
    serial_lb = n * (wrinkle_s + sam3_s)
    # 仅单图内重叠、图与图串行的下界：每图至少 wrinkle_s
    per_image_serial_lb = n * wrinkle_s
    assert elapsed < serial_lb * 0.75
    assert elapsed < per_image_serial_lb * 0.85
    assert wrinkle_saw_other_sam3.is_set()


def test_analyze_too_many_files():
    c = make_client()
    files = [("file", (f"{i}.png", PNG_BYTES, "image/png")) for i in range(9)]
    r = c.post("/analyze", files=files, data={"categories": "speckle", "format": "legacy"})
    assert r.status_code == 400
    assert "max" in r.json()["detail"]


def test_analyze_missing_file():
    c = make_client()
    r = c.post("/analyze", data={"categories": "all"})
    assert r.status_code == 400
    assert r.json()["detail"] == "file is required"


def test_analyze_one_invalid_image_fails_whole_request():
    c = make_client()
    r = c.post(
        "/analyze",
        files=[
            ("file", ("a.png", PNG_BYTES, "image/png")),
            ("file", ("bad.png", b"not-an-image", "image/png")),
        ],
        data={"categories": "all"},
    )
    assert r.status_code == 400


def test_analyze_multi_image_uses_segment_batch_once_per_prompt():
    calls = {"batch": [], "single": 0}

    def track_single(image, prompt, conf):
        calls["single"] += 1
        return _fake_metric_segment(image, prompt, conf)

    def track_batch(images, prompt, conf):
        calls["batch"].append(prompt)
        return [_fake_metric_segment(img, prompt, conf) for img in images]

    c = make_client(segment_fn=track_single, segment_batch_fn=track_batch,
                    wrinkle_segment_fn=_fake_metric_wrinkle, landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files=_two_png_files("file"), data={"categories": "all"})
    assert r.status_code == 200, r.text
    assert calls["single"] == 0
    assert calls["batch"] == ["blackheads", "speckle", "dark_circles", "acne"]
    results = r.json()["results"]
    assert len(results) == 10
    assert [rec["photo_index"] for rec in results] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_analyze_one_image_no_face_does_not_fail_others():
    seen = {"n": 0}

    def seg_mixed(image, prompt, conf):
        if prompt == "dark_circles":
            seen["n"] += 1
            if seen["n"] == 1:
                return {"status": "no_face"}
        return _fake_metric_segment(image, prompt, conf)

    c = make_client(segment_fn=seg_mixed, wrinkle_segment_fn=_fake_metric_wrinkle,
                    landmark_fn=_fake_landmarks)
    r = c.post("/analyze", files=_two_png_files("file"), data={"categories": "all"})
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert len(results) == 10
    eye0 = results[4]
    eye1 = results[9]
    assert eye0["metric"] == "black_rim_of_eye" and eye0["photo_index"] == 0
    assert eye0["status"] == "failed"
    assert eye1["metric"] == "black_rim_of_eye" and eye1["photo_index"] == 1
    assert eye1["status"] in ("detected", "no_detection")
