# 编码标准（review 时读取）

评审任何代码改动时，对照 [sam3_skin_analysis_pipeline_spec.md](sam3_skin_analysis_pipeline_spec.md) 逐节核对。

## spec ↔ 代码可追溯

1. **每条 spec 要求都要能追溯到代码 + 一条测试**。spec 明确要求的处理步骤（如 §5.1.2 黑头「鼻孔掩码排除 + max_area/max_side 大框过滤」），代码必须有对应实现和测试；spec 说了、代码没做，记为缺陷。
2. **实现偏离 spec 设计时显式记录**「偏离 + 原因 + 影响」，不静默替换（例：§3.3 鼻孔掩码 spec 写 SAM3 `nostril` prompt，实际用了 MediaPipe 关键点）。
3. **spec 与实现冲突时**：记录冲突与修订，不覆盖 spec 原文。

机械类违规（硬编码绝对路径、import 形式、文件位置）由 CI 的 grep 检查 + 部署卫生测试拦截，不在本文件重复。
