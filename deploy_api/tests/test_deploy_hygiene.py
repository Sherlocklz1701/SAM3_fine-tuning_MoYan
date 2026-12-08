"""部署卫生测试：静态检查，不进 GPU / 不装 torch / sam3，CI 里跑。

覆盖 fake segmenter 注入测不到的三条真实路径：
1. 干净 sys.path（无 PYTHONPATH）下 import deploy_api.segmenter 能成功（验证 sam3-main 自定位）。
2. sam3 源码 + sam3_lora.py 在仓库里（segmenter 顶层 import 依赖）。
3. serve.py 的权重默认值走 _BUNDLE_DIR 拼接，不是硬编码绝对路径。
"""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_API = REPO_ROOT / "deploy_api"
SAM3_MAIN = REPO_ROOT / "sam3-main"


def _clean_env():
    """去掉 PYTHONPATH，模拟『直接 python -m deploy_api.serve』的干净环境。"""
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def test_import_segmenter_without_pythonpath():
    """不带 PYTHONPATH 也能 import deploy_api.segmenter（sys.path 自定位 sam3-main）。"""
    code = "import deploy_api.segmenter"
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(), cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 0, f"import deploy_api.segmenter 失败:\n{r.stderr}"


def test_sam3_main_files_present():
    """SAM3 源码 + LoRA 封装在仓库里（segmenter 顶层 import sam3_lora 依赖）。"""
    assert (SAM3_MAIN / "sam3_lora.py").exists(), "sam3-main/sam3_lora.py 缺失"
    assert (SAM3_MAIN / "sam3" / "__init__.py").exists(), "sam3-main/sam3/__init__.py 缺失"


def test_serve_defaults_use_bundle_dir():
    """serve.py 权重默认值用 _BUNDLE_DIR 拼接，无 /root/ /Users/ /home/ 硬编码。"""
    txt = (DEPLOY_API / "serve.py").read_text(encoding="utf-8")
    for name in (
        "sam3.pt",
        "lora_adapter_r6_ep14.pth",
        "lora_adapter_dark_circles.pth",
        "lora_adapter_speckle.pth",
        "face_landmarker.task",
        "selfie_multiclass_256x256.tflite",
        "bpe_simple_vocab_16e6.txt.gz",
    ):
        assert name in txt, f"serve.py 缺默认权重引用 {name}"
    for pat in ("/root/", "/Users/", "/home/"):
        assert pat not in txt, f"serve.py 出现硬编码路径 {pat}"
