"""λ 策略 / adapter 路由表（纯函数，无第三方依赖）。

spec v2 §四.4.1/4.2（方式 A + 5-Stage）：
- prompt ∈ {blackheads, pustules, whiteheads} → adapter=blackheads, λ=1.0
- prompt == "dark_circles" → adapter=dark_circles, λ=1.0（眼周 ROI + 眼球排除）
- prompt == "speckle" → adapter=speckle, λ=1.0（全脸 + SAM3 原生掩码 + CIELAB v2 泛红剔除）
- 皱纹（wrinkles/crow_feet/nasolabial/forehead/glabellar）→ 纯 CV 独立路径（非 SAM3 LoRA，λ 不适用）
- 其余（nostril / 通用痤疮 / SAM3 原生掩码 等）→ λ=0（纯底座）
"""
IN_DOMAIN = {"blackheads", "pustules", "whiteheads", "dark_circles", "speckle"}
ROUTE_BLACKHEADS = {"blackheads", "pustules", "whiteheads"}
LAM_IN_DOMAIN = 1.0
LAM_ELSE = 0.0  # 纯底座（spec §4.1：通用痤疮/鼻孔/SAM3 原生掩码 → λ=0）

# 置信度阈值分档（用户指定）：黑头 0.55、脓疱 0.65、白头 0.50；黑眼圈/色斑 0.50；其余 0.50
THR_BLACKHEADS = 0.55
THR_PUSTULES = 0.65
THR_WHITEHEADS = 0.50
THR_DC_SP = 0.50
THR_DEFAULT = 0.50

# 皱纹 prompt 集合（Stage 5，纯 CV 谷线管线，非 SAM3 LoRA）
WRINKLE_PROMPTS = {"wrinkles", "crow_feet", "nasolabial", "forehead", "glabellar"}


def _normalize(prompt: str) -> str:
    return (prompt or "").strip()


def route_for_prompt(prompt: str) -> str:
    """返回 SAM3 adapter 路由键：blackheads / dark_circles / speckle / base。

    皱纹 prompt 归到 "base"（λ=0，SAM3 不参与；皱纹走独立纯 CV 路径）。
    """
    p = _normalize(prompt)
    if p in ROUTE_BLACKHEADS:
        return "blackheads"
    if p == "dark_circles":
        return "dark_circles"
    if p == "speckle":
        return "speckle"
    return "base"


def lambda_for_prompt(prompt: str) -> float:
    """按文本提示返回 λ 混合强度（1.0 满 LoRA / 0.0 纯底座）。"""
    return LAM_IN_DOMAIN if _normalize(prompt) in IN_DOMAIN else LAM_ELSE


def threshold_for_prompt(prompt: str) -> float:
    """返回该 prompt 的默认置信度阈值（用户分档）。"""
    p = _normalize(prompt)
    if p == "blackheads":
        return THR_BLACKHEADS
    if p == "pustules":
        return THR_PUSTULES
    if p == "whiteheads":
        return THR_WHITEHEADS
    if p in ("dark_circles", "speckle"):
        return THR_DC_SP
    return THR_DEFAULT


def is_wrinkle(prompt: str) -> bool:
    """是否为皱纹类 prompt（Stage 5，纯 CV 路径）。"""
    return _normalize(prompt) in WRINKLE_PROMPTS


def wrinkle_roi_for_prompt(prompt: str):
    """返回皱纹 ROI 子类型：crow_feet/nasolabial/forehead/glabellar；None 表示非皱纹或
    泛化 "wrinkles"（需跑全部四类 ROI）。"""
    p = _normalize(prompt)
    if p in ("crow_feet", "nasolabial", "forehead", "glabellar"):
        return p
    return None


def lambda_reason(prompt: str) -> str:
    """返回 λ 判定原因（用于响应与审计）。"""
    r = route_for_prompt(prompt)
    if r == "blackheads":
        return "in-domain (blackheads/pustules/whiteheads) -> blackheads adapter full LoRA"
    if r == "dark_circles":
        return "in-domain (dark_circles) -> dark_circles adapter full LoRA (eye ROI + eyeball exclude, thr=0.50)"
    if r == "speckle":
        return "in-domain (speckle) -> speckle adapter full LoRA (full face, thr=0.50, CIELAB v2 redness removal downstream)"
    if is_wrinkle(prompt):
        return "wrinkle -> pure-CV Stage5 (Hessian + depth, not SAM3 LoRA, lambda N/A)"
    return "other class -> pure base (lambda=0)"
