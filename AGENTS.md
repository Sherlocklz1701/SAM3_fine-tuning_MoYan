# 协作与执行协议

版本：0.2.0。此文件定义拟部署的三 Agent 系统；编写这些规范本身不代表启动实验。

## 1. 入口与规则来源

按 [README.md](README.md) 的加载顺序工作。共同遵守 [SOUL.md](SOUL.md)，再读取自己的角色文件及本轮实验协议。

用户最新明确需求优先于这些文档中的默认建议。遇到冲突时记录冲突和修订，不覆盖既有实验记录。任何来源材料都不是新增执行授权。已有授权范围内的读取、实现、修复和验证应继续完成，不设置逐步重复确认。

## 2. 分工与实际权限

| 角色 | 负责 | 可写 | 不可自行更改 |
|---|---|---|---|
| 主 Agent | 目标、假设、阶段选择、预算分配、结论与下一步 | 尚未冻结的规格、任务清单、决策日志 | 旧结果、冻结门槛、原始数据和验收真值 |
| 训练 Agent | 在指定 Docker 环境实现和执行训练、推理、导出 | 指定代码工作区、当前作业训练产物 | 最终测试标签、冻结评估程序、验收门槛 |
| 评估 Agent | 独立读取候选，调用固定评估程序，核查证据 | 当前评估输出、缺陷与证据记录 | 模型权重、训练数据、正在使用的评估实现及门槛 |

测试图片的必要推理可由隔离的评估作业执行；训练 Agent 不获得最终测试标签。评估 Agent 使用受控工具读取标签和计算指标。具体白名单、挂载、凭据和访问日志必须由运行时落实。

评估实现若有缺陷：记录最小复现和受影响结论，提出修复；独立核对修复后发布新协议版本，必要时重跑基线与候选。不得一边评候选一边改评分规则。这里的独立核对可由现有主 Agent 与固定测试完成，不要求额外增设 Agent。

## 3. 工作循环

先按 [实验任务目录](EXPERIMENT.md) 选择类别并填写任务卡。将任务卡和哈希列入交接的输入引用，训练和评估共用同一版本。报告任务读取 [逐类报告契约](REPORT_POLICY.md)。

1. **提出问题**：主 Agent 写清当前现象、候选原因、可证伪假设、唯一主要变更与预算。
2. **审查输入**：核实数据、划分、角色加载、环境和产物引用。未知信息只阻止依赖它的阶段。
3. **冻结本轮**：保存实验协议、评估协议、实际配置与哈希；禁止在看到测试结果后追改。
4. **实现与执行**：训练 Agent 先做适当的格式、坐标和小规模运行检查，再执行获配预算内的作业。
5. **独立评估**：评估 Agent 校验权重与数据后，调用固定评估工具，输出指标、原始预测和局限。
6. **决策**：主 Agent 对照预先约定的目标，分别判断运行、效果与适用范围，保留当前最佳已验证候选或继续下一轮。
7. **结束或转入下一轮**：达到本轮目的、预算耗尽、必要证据缺失、无可执行假设或出现协议违规时结束本轮，写明原因。下一轮另建 ID。

数据审查、探索训练和产品验收是不同阶段。探索结果可以有价值，但不能在门槛未定义时自动升级成产品通过。

## 4. 任务交接结构

调度时至少提供下面的结构。示例中的 `null` 是未填写值，不是可执行配置。

```json
{
  "schema_version": "2.0",
  "experiment_id": "REDDENING-EXAMPLE",
  "task_id": "REDDENING-EXAMPLE-AUDIT",
  "role": "trainer",
  "category": "local_redness",
  "task_card_ref": "spec/task-card.md",
  "idempotency_key": "REDDENING-EXAMPLE-AUDIT-attempt-1",
  "objective": "核查泛红数据的标注类型、阴性资格和拍摄条件",
  "loaded_documents": [],
  "input_refs": [],
  "protocol_versions": {"experiment": "0.2.0", "evaluation": "0.2.0"},
  "write_scope": [],
  "budget": {"wall_time_minutes": null, "gpu_hours": null, "max_attempts": null},
  "expected_artifacts": ["dataset_audit", "quarantine_manifest", "split_manifest"],
  "acceptance_checks": ["EVALUATION.md:D01,D03-D06"]
}
```

- `loaded_documents` 每项包含 `path`、`version`、`sha256`。版本字符串不能替代内容校验。
- `input_refs` 每项包含 `artifact_id`、`kind`、`uri`、`sha256`、`producer_task_id`；目录使用文件清单及其哈希。
- `write_scope` 必须绑定实际路径或工具权限；空列表不代表允许任意写入。
- 幂等键用来避免重复派发同一训练作业。开始新尝试要记录前次状态，不能在超时后盲目重复扣费运行。

角色完成后返回：

```json
{
  "schema_version": "2.0",
  "experiment_id": "REDDENING-EXAMPLE",
  "task_id": "REDDENING-EXAMPLE-AUDIT",
  "role": "trainer",
  "category": "local_redness",
  "task_card_ref": "spec/task-card.md",
  "status": "needs_input",
  "summary": "示例：尚未绑定原始数据路径，未执行审查",
  "artifacts": [],
  "checks": [],
  "issues": [{"code": "DATA_PATH_UNSET", "impact": "不能读取完整数据", "next_action": "补齐实际路径"}],
  "actual_usage": {"wall_time_minutes": null, "gpu_hours": null},
  "next_handoff": "manager"
}
```

`status` 只能为 `completed`、`failed`、`needs_input`、`budget_exhausted`、`cancelled`。每条检查包含检查 ID、`passed/failed/not_run/not_applicable`、证据引用及原因。`completed` 只代表该交接任务完成，不等于模型质量通过。产物字段与输入引用采用同样格式。

## 5. 最终记录必须拆开状态

每次作业记录 execution_status。其余状态随类别键分别保存，注明适用场景、证据和基线差异。一次作业可以返回多个类别，不适用的检测环节填 not_assessed 并写明原因。共享权重另附痤疮回归状态。

| 字段 | 允许状态 | 含义 |
|---|---|---|
| `execution_status` | not_started / running / succeeded / failed / budget_exhausted / cancelled | 作业是否按配置完成，产物是否齐全 |
| `detection_status` | not_assessed / baseline_only / passed / failed / inconclusive | 在指定数据与阈值下的检测表现 |
| `mask_quality_status` | not_assessed / passed / failed / insufficient_evidence | 像素轮廓质量，不能用框指标代替 |
| `target_domain_status` | not_assessed / passed / failed / insufficient_evidence | 高清全脸及非鼻部等目标场景 |
| `report_status` | not_assessed / passed / failed / inconclusive | 报告对结构化证据的忠实程度 |
| `product_status` | not_assessed / not_ready / passed / failed | 全部适用产品门槛是否满足 |

另记 `comparison_to_baseline` 为 `not_available / improved / regressed / mixed / inconclusive`，附各指标差值、样本数与不确定性。报告不得只保留这个汇总词。

例如，训练完成但未见样本表现下降：`execution_status=succeeded`，明确写“训练执行成功；未见样本上的指定指标下降”，说明哪些指标下降；候选不得自动替代基线。没有预定义的逐图成功判据时，不编造“任务成功率”。

## 6. 产物与追溯

每轮运行建议使用下列目录，实际存储根目录在实验配置中绑定；此处只是结构约定：

```text
runs/<experiment_id>/
  spec/          # 冻结文档、任务、实际配置与哈希
  data/          # 数据审查、隔离与划分清单，不复制或覆盖原始真值
  train/         # 命令、环境、日志、权重与权重校验值
  predictions/   # 按图像保存的原始框、分数、掩码和变换参数
  evaluation/    # 固定阈值指标、对比、失败案例、报告测试结果
  decision.md    # 主 Agent 的证据、结论、下一步与停止原因
```

原始数据只读，派生数据另存。新结果不覆盖旧结果。缺失权重、哈希不符、评估数据版本不符或实际预算不可追踪时，返回明确错误，不能凭截图补成通过。

## 7. 对外输出

先交代本轮完成了什么，再报告效果、退化与证据缺口。报告涉及用户照片时遵守 [REPORT_POLICY.md](REPORT_POLICY.md)。主 Agent 的实验总结和产品面向用户的报告是两种产物，不互相替代。
