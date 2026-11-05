"""audit_lib — E0 数据审查公共库（SKIN-E001，draft 0 脚手架）。

设计约束：
- 确定性：同一输入必然得到同一输出。所有目录遍历按排序后顺序，随机源固定种子，
  输出 JSON 使用规范化(sort_keys) 序列化，禁止在参与哈希的内容中写入绝对时间戳。
- 只读：所有 raw 数据只读访问，本套脚本绝不修改、删除或覆盖原始文件。
- 零重依赖：图像尺寸探测用 stdlib 解析常见头（PNG/JPEG/BMP/GIF/TIFF/WebP 尽力），
  不依赖 Pillow（远程 Docker 环境未必有）。分组中的感知哈希为可选增强。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

SCHEMA_VERSION = "1.0"
EXPERIMENT_ID = "SKIN-E001"
AUDIT_STAGE_DRAFT_0 = "draft_0"
AUDIT_STAGE_BOUND = "bound"

# ---------------------------------------------------------------------------
# 基础哈希与 JSON 工具
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json(obj: Any) -> str:
    """规范化 JSON：sort_keys + 紧凑分隔符 + 保留非 ASCII。用于确定性哈希。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def write_json(path: str, obj: Any) -> str:
    """写确定性 JSON 到 path，返回其内容的 sha256。"""
    text = canonical_json(obj) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return sha256_text(text)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def exn_str(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# 目录遍历（确定性顺序）
# ---------------------------------------------------------------------------


def walk_files_sorted(root: str) -> List[str]:
    """返回 root 下所有文件的相对路径（'/' 分隔），按字典序。根不存在时抛错。"""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"path is not a directory: {root}")
    out: List[str] = []
    for base, _dirs, files in os.walk(root):
        files_sorted = sorted(files)
        for name in files_sorted:
            rel = os.path.relpath(os.path.join(base, name), root)
            out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def list_subdirs(root: str) -> List[str]:
    if not os.path.isdir(root):
        return []
    return sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )


# ---------------------------------------------------------------------------
# 图像尺寸探测（stdlib-only）
# ---------------------------------------------------------------------------


def _png_size(data: bytes) -> Optional[Tuple[int, int]]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if len(data) < 24:
        return None
    w, h = struct.unpack(">II", data[16:24])
    return (w, h) if w and h else None


def _jpeg_size(data: bytes) -> Optional[Tuple[int, int]]:
    if data[:2] != b"\xff\xd8":
        return None
    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        if seg_len < 2:
            return None
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if pos + 9 > n:
                return None
            h, w = struct.unpack(">HH", data[pos + 5 : pos + 9])
            return (w, h) if w and h else None
        pos += 2 + seg_len
    return None


def _bmp_size(data: bytes) -> Optional[Tuple[int, int]]:
    if data[:2] != b"BM" or len(data) < 26:
        return None
    w = struct.unpack("<i", data[18:22])[0]
    h = struct.unpack("<i", data[22:26])[0]
    w, h = abs(w), abs(h)
    return (w, h) if w and h else None


def _gif_size(data: bytes) -> Optional[Tuple[int, int]]:
    if data[:6] not in (b"GIF87a", b"GIF89a") or len(data) < 10:
        return None
    w, h = struct.unpack("<HH", data[6:10])
    return (w, h) if w and h else None


def _webp_size(data: bytes) -> Optional[Tuple[int, int]]:
    # RIFF....WEBP; 各 chunk 头部 "XXXX" + 4字节小端长度。
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    pos = 12
    n = len(data)
    while pos + 8 <= n:
        tag = data[pos : pos + 4]
        size = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        payload = pos + 8
        if tag == b"VP8X":
            if payload + 10 > n:
                return None
            w = 1 + struct.unpack("<I", data[payload + 4 : payload + 8])[0] & 0xFFFFFF
            h = 1 + struct.unpack("<I", data[payload + 8 : payload + 12])[0] & 0xFFFFFF
            return (w, h)
        if tag == b"VP8 ":
            if payload + 10 > n:
                return None
            # 帧头: 3 + 3 + 1 字节；w/h 是 14bit 小端
            w = struct.unpack("<H", data[payload + 6 : payload + 8])[0] & 0x3FFF
            h = struct.unpack("<H", data[payload + 8 : payload + 10])[0] & 0x3FFF
            return (w, h) if w and h else None
        if tag == b"VP8L":
            if payload + 5 > n:
                return None
            b0, b1, b2, b3, b4 = data[payload : payload + 5]
            w = 1 + ((b1 & 0x3F) << 8 | b0)
            h = 1 + ((b4 & 0x0F) << 10 | b3 << 2 | (b2 & 0xC0) >> 6)
            return (w, h)
        if size == 0:
            break
        pos = payload + size + (size & 1)
    return None


def probe_image_size(path: str) -> Dict[str, Any]:
    """只读探测图片宽高。返回 {'width','height','status','reason'}。"""
    try:
        with open(path, "rb") as f:
            head = f.read(64 * 1024)
    except OSError as e:
        return {"width": None, "height": None, "status": "error", "reason": exn_str(e)}
    for fn in (_png_size, _jpeg_size, _bmp_size, _gif_size, _webp_size):
        try:
            dim = fn(head)
        except Exception as e:
            continue
        if dim:
            w, h = dim
            return {"width": w, "height": h, "status": "ok", "reason": None}
    return {
        "width": None,
        "height": None,
        "status": "unknown",
        "reason": "unrecognized/unsupported image header format",
    }


# ---------------------------------------------------------------------------
# 标注文件解析（YOLO detect txt：class_id cx cy w h，全部归一化）
# ---------------------------------------------------------------------------


@dataclass
class LabelRow:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    raw_line: str
    line_no: int


def parse_label_file(path: str) -> Tuple[List[LabelRow], List[Dict[str, Any]]]:
    """解析 YOLO txt。返回 (rows, issues)。每行五段浮点。None 不出现。"""
    rows: List[LabelRow] = []
    issues: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        return rows, [{"severity": "error", "line_no": None, "reason": exn_str(e)}]
    for i, line in enumerate(lines, start=1):
        if line.strip() == "":
            continue
        parts = line.split()
        if len(parts) != 5:
            issues.append(
                {
                    "severity": "error",
                    "line_no": i,
                    "reason": f"expected 5 fields, got {len(parts)}",
                    "line": line[:200],
                }
            )
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError as e:
            issues.append(
                {
                    "severity": "error",
                    "line_no": i,
                    "reason": f"non-numeric field: {exn_str(e)}",
                    "line": line[:200],
                }
            )
            continue
        cid, cx, cy, w, h = vals
        if any(not (x == x) for x in (cx, cy, w, h)):  # NaN
            issues.append({"severity": "error", "line_no": i, "reason": "NaN field", "line": line[:200]})
            continue
        if any(x in (float("inf"), float("-inf")) for x in (cx, cy, w, h)):
            issues.append({"severity": "error", "line_no": i, "reason": "inf field", "line": line[:200]})
            continue
        rows.append(LabelRow(class_id=int(cid), cx=cx, cy=cy, w=w, h=h, raw_line=line, line_no=i))
    return rows, issues


def label_row_geometry(row: LabelRow) -> Dict[str, Any]:
    """归一化坐标框的几何信息（x1,y1,x2,y2 为归一化值，clamp 仅用于展示，不修改数据）。"""
    x1 = row.cx - row.w / 2.0
    y1 = row.cy - row.h / 2.0
    x2 = row.cx + row.w / 2.0
    y2 = row.cy + row.h / 2.0
    return {
        "cx": row.cx,
        "cy": row.cy,
        "w": row.w,
        "h": row.h,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }


# ---------------------------------------------------------------------------
# 布局识别（Ultralytics 导出）
# ---------------------------------------------------------------------------


RE_PARTITION = re.compile(r"^(train|valid|val|test)$")


def detect_layout(root: str) -> Dict[str, Any]:
    """识别常见 Ultralytics/Roboflow 导出布局。

    返回：
      layout_type: 'split_dirs' | 'img_label_common' | 'flat' | 'unknown'
      partitions:  按分区名 -> {images: relDir, labels: relDir}
    """
    sub = list_subdirs(root)
    img_label_common = {"images", "labels"}  # 结构 A：images/train、labels/train ...
    partition_names = [s for s in sub if RE_PARTITION.match(s)]
    has_yaml = any(fname.lower() in ("data.yaml", "data.yml", "dataset.yaml") for fname in os.listdir(root)) if os.path.isdir(root) else False

    if partition_names:
        # 结构 B：train/images+labels、valid/images+labels、test/images+labels
        found = {}
        for p in sorted(partition_names):
            psub = {s for s in list_subdirs(os.path.join(root, p))}
            img_dir = "images" if "images" in psub else None
            lbl_dir = "labels" if "labels" in psub else None
            found[p] = {"images": img_dir, "labels": lbl_dir}
        if any(found[p]["images"] or found[p]["labels"] for p in found):
            return {
                "layout_type": "split_dirs",
                "partitions": found,
                "has_yaml": has_yaml,
                "raw_root": root,
            }

    if img_label_common <= set(sub):
        # 结构 A：images/{split}/ 与 labels/{split}/ 共存的布局
        img_root = os.path.join(root, "images")
        lbl_root = os.path.join(root, "labels")
        img_parts = {s for s in list_subdirs(img_root)}
        lbl_parts = {s for s in list_subdirs(lbl_root)}
        all_parts = sorted(img_parts | lbl_parts)
        found = {}
        for p in all_parts:
            found[p] = {
                "images": "images/" + p if p in img_parts else None,
                "labels": "labels/" + p if p in lbl_parts else None,
            }
        return {
            "layout_type": "img_label_common",
            "partitions": found,
            "has_yaml": has_yaml,
            "raw_root": root,
        }

    if "images" in sub or "labels" in sub:
        return {
            "layout_type": "flat_img_label",
            "partitions": {},
            "has_yaml": has_yaml,
            "raw_root": root,
        }

    return {
        "layout_type": "unknown",
        "partitions": {},
        "has_yaml": has_yaml,
        "raw_root": root,
    }


# ---------------------------------------------------------------------------
# YAML 最小解析（仅 Ultralytics data.yaml 常见字段）
# ---------------------------------------------------------------------------


def parse_data_yaml(root: str) -> Dict[str, Any]:
    for name in sorted(os.listdir(root)):
        if name.lower() in ("data.yaml", "data.yml", "dataset.yaml"):
            path = os.path.join(root, name)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError as e:
                return {"found": False, "file": None, "reason": exn_str(e)}
            return {
                "found": True,
                "file": name,
                "sha256": sha256_text(text),
                "names": _extract_names(text),
                "nc": _extract_nc(text),
                "paths": _extract_paths(text),
            }
    return {"found": False, "file": None, "reason": "no data.yaml found"}


def _extract_names(text: str) -> Optional[List[str]]:
    m = re.search(r"(?m)^names\s*:\s*(.*)$", text)
    if not m:
        return None
    rhs = m.group(1).strip()
    if rhs == "":
        return None
    if rhs.startswith("["):
        # [a, b, c]
        inner = rhs.strip("[]")
        items = [x.strip().strip("'\"") for x in inner.split(",") if x.strip()]
        return items
    if rhs.startswith("{"):
        return None
    # 可能跨多行列表形式：
    # names:
    #   0: blackheads
    #   1: pustules
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("names:"):
            start = i
            break
    if start is None:
        return None
    items = []
    for line in lines[start + 1 :]:
        s = line.strip()
        if s == "":
            continue
        mm = re.match(r"^(\d+)\s*:\s*(.+)$", s)
        if not mm or not re.match(r"^\s", line):
            break
        items.append((int(mm.group(1)), mm.group(2).strip().strip("'\" ")))
    if not items:
        return None
    # 可能有空位 → 位置填补
    max_i = max(i for i, _ in items)
    arr: List[Optional[str]] = [None] * (max_i + 1)
    for i, name in items:
        arr[i] = name
    if None in arr:
        return None
    return arr  # type: ignore


def _extract_nc(text: str) -> Optional[int]:
    m = re.search(r"(?m)^nc\s*:\s*(\d+)\s*$", text)
    return int(m.group(1)) if m else None


def _extract_paths(text: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for key in ("path", "train", "val", "test"):
        m = re.search(rf"(?m)^{re.escape(key)}\s*:\s*(.+)$", text)
        out[key] = m.group(1).strip() if m else None
    return out


# ---------------------------------------------------------------------------
# 确定性随机
# ---------------------------------------------------------------------------


def make_rng(seed: int) -> random.Random:
    return random.Random(seed)


# ---------------------------------------------------------------------------
# 输出报告辅助：固定文件名
# ---------------------------------------------------------------------------


@dataclass
class OutPaths:
    base: str

    def path(self, fname: str) -> str:
        assert not os.path.isabs(fname), fname
        p = os.path.join(self.base, fname)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p
