"""E0 独立核对 — 公共工具。

只使用 Python 标准库，保证可复现。状态词汇固定为
passed / failed / not_run / not_applicable（见 EVALUATION.md 第 7 节）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# 允许状态
PASSED = "passed"
FAILED = "failed"
NOT_RUN = "not_run"
NOT_APPLICABLE = "not_applicable"
STATUSES = {PASSED, FAILED, NOT_RUN, NOT_APPLICABLE}

# 期望类别映射（来自 EXPERIMENT-0.1.0.md 3.3 / class_map_expected）
EXPECTED_CLASS_MAP = {"0": "blackheads", "1": "pustules", "2": "whiteheads"}

HEX256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256，支持大文件。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_placeholder_artifact(data: Any) -> bool:
    """检测“脚手架占位”产物：空对象/空列表，或显式未执行标记。

    训练 Agent 在数据未就位时可能生成空清单占位；评估方不得把占位当成已审查结果。
    """
    if isinstance(data, dict):
        if data.get("status") in ("not_executed", "pending", "placeholder"):
            return True
        if data.get("placeholder") is True:
            return True
        # 只剩元数据而没有业务记录
        body_keys = {
            "images", "entries", "groups", "splits", "per_class", "per_split",
            "member_image_ids", "image_ids", "excluded_quarantined_ids",
        }
        if not body_keys.intersection(data.keys()):
            return True
    if isinstance(data, list) and len(data) == 0:
        return True
    if data is None:
        return True
    return False


class CheckResult:
    """一项检查的结果。evidence 为证据引用路径或说明。"""

    def __init__(self, check_id: str, description: str):
        self.check_id = check_id
        self.description = description
        self.status: str = NOT_RUN
        self.evidence: List[str] = []
        self.reason: Optional[str] = None
        self.detail: Dict[str, Any] = {}

    def set(self, status: str, reason: Optional[str] = None, evidence: Optional[List[str]] = None,
            detail: Optional[Dict[str, Any]] = None) -> "CheckResult":
        assert status in STATUSES, f"非法状态: {status}"
        self.status = status
        if reason is not None:
            self.reason = reason
        if evidence is not None:
            self.evidence = list(evidence)
        if detail is not None:
            self.detail = detail
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "status": self.status,
            "reason": self.reason,
            "evidence": self.evidence,
            "detail": self.detail,
        }
