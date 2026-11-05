# 当前实验：黑头检测与预测框驱动分割基线

文档版本：0.1.0 · 实验 ID：`SKIN-E001` · 日期：2026-11-04。

状态：`draft`。本文件是待执行实验卡，不是运行记录；尚未绑定运行环境、审查完整数据或开始训练。

## 1. 目标与成功层次

最终目标：在用户上传的高清全脸照片上分割黑头、皱纹、色斑、黑眼圈、痤疮，再根据可信的结构化证据生成报告。

本轮目标：审查现有三类框标注数据，建立可复现的 YOLO 检测基线，验证 YOLO 预测框到 SAM3 掩码的流程，测量误报与漏检，记录分割和目标场景的证据缺口。

本轮完成不等于产品通过，不等于 SAM3 已微调，不等于文字提示 `blackhead` 已可单独完成分割。当前系统路线为 `detector_box_to_sam3`；后续如改为 `sam3_text_only_finetune`，必须建立新实验与相应验证。

## 2. 用户已确定的约束

| 要求 | 本轮落实方式 |
|---|---|
| 优先避免正常皮肤误标为黑头，可接受部分漏检 | 重点报告实际展示阈值下的误报与精确率，同时保留召回和覆盖情况 |
| 排除区域框 | 隔离含区域框的整张图片，不只删框，不修改原始文件 |
| 不做“人工正确框＋SAM3” | 本轮只运行预测框分割及自动接口检查，不恢复该对照 |
| 不愿投入大量人工逐颗描边 | 首轮不新增人工框或像素掩码；缺少真值则收窄质量结论 |
| 优先查 YOLO 预测 | 先检查框输出、阈值、预处理和目标尺度，再按证据定位其他环节 |
| 保留训练成功与任务退化两个事实 | 分开记录运行状态和各项质量，不用“训练成功”掩盖留出集退化 |
| 报告不得把漏检解释为轻度 | 检出数量不是总数，不支持整体严重程度判断 |

这些约束已获用户明确表达，不需要每轮重新询问。

## 3. 已有材料和未知项

### 3.1 三类检测数据

来源：[Mun trung ca I.v8i.yolov8](https://platform.ultralytics.com/kit-v/datasets/mun-trung-ca-iv8iyolov8)。2026-11-04 页面核查记录：891 张、7,319 个框，默认 train/val/test 为 694/98/99；预期类映射 `0:blackheads`、`1:pustules`、`2:whiteheads`。

这是清洗前页面统计。黑头标注涉及 154 张图片；总图片数不等于黑头图片数，更不等于独立人物数。图片为局部放大场景，已见逐颗框与区域框混合、疑似同源衍生版本。详见 [核查记录](数据集核查与首轮实验.md)。

尚未知：原始导出包一致性、标签完整性、独立人物/来源数、区域框隔离后的规模、各划分和部位覆盖。不得把页面统计直接写成清洗后训练规模。

### 3.2 原有约 50 张样本

用户描述为约 50 人的照片和人工区域掩码，主要标鼻部，部分鼻部样本确认没有黑头。本轮不用于逐颗目标的正例训练或像素级真值验收；确认阴性样本未来可作为单独的低清鼻部参考集，但须有样本级确认和独立性记录，不能替代高清全脸阴性数据。

### 3.3 类别边界

保留数据集三类作检测实验，黑头为主要目标，另两类用于独立统计和混淆检查。`pustules`、`whiteheads` 的定义沿用核实后的数据集标签，不能把它们直接当作整个“痤疮”任务的充分覆盖。皱纹、色斑、黑眼圈仍缺对应数据与验收依据。

## 4. 阶段与进入条件

### E0：数据审查和清洁清单

工作：读取完整导出包，核对格式、映射、尺寸、框合法性、标注粒度、重复关系和来源；隔离区域框/不确定粒度样本；按人物或来源组制定可追溯划分。

产物：`dataset_audit`、`quarantine_manifest`、`source_groups`、`split_manifest`、各类/尺度/部位的覆盖统计，以及尚未核实的标签完整性说明。

进入下一阶段：`EVALUATION.md` 中 D01–D06 已完成；已知格式和泄漏问题已修复或隔离。无法证明人物独立时保留限制，不谎称身份独立。清洗后样本不足则先报告规模，不能为凑数量恢复区域框。

### E1：YOLO 检测基线

使用已核实的三类数据微调选定 YOLO26 检测模型。准确模型变体、基础权重和依赖版本启动前锁定；此处不假定某个具体型号已安装或适合显存。

首轮目的为建立基线，不预先声称提升。已有通用权重若不包含相同类别，只能作为初始化来源，不能无条件当作同任务可比较基线。

先在开发数据检查推理链路和输入尺度，执行有限训练，再在验证集扫描阈值。黑头优先报告误报约束与召回的关系；产品门槛未确定时输出候选运行点，不自动选出“已达产品标准”的阈值。

产物：完整配置、环境、日志、权重哈希、原始分数、阈值曲线、固定运行点指标、失败案例和误差分类。

### E2：YOLO 预测框 → SAM3

使用 E1 候选预测，调用锁定版本 SAM3 的框提示接口，保存掩码及原图坐标。新增掩码默认未审核伪标签。

首先通过 T01–T06 的几何与接口检查，再展示流程产物。没有可靠像素真值时，输出 `mask_quality_status=insufficient_evidence`，不能因流程跑通而写分割达标。

不执行人工正确框对照，不新增人工描边。报告层可以独立使用合成结构化输入运行 R01–R10，不依赖新增照片标注。

### E3：高清全脸验证，后续证据待补

在独立的目标场景数据上比较整图缩放和重叠切片，检查鼻部、非鼻部、正常皮肤、有效目标尺度和拍摄条件。两条路线必须使用各自冻结的变换和去重策略。

当前缺少相应独立验证材料，不能执行可靠产品验收。不把补齐这些证据设为 E0–E2 探索工作的前置条件。

### E4：SAM3 微调，后续独立实验

先说明为何基线不足、需要改变哪些能力、输入是文字还是预测框、监督来自何处。复用现有标签或伪标签时标明局限，不能把检测框变成的矩形掩码当作真实轮廓。

可在明确预算内做伪标签训练探索，但最终掩码质量必须有独立证据。若验收目标是文字提示单独检出黑头，测试时不能偷偷提供 YOLO 框。若修改共享权重，还需检查原有痤疮能力是否退化；当前无相应保留集时标记未验证。

## 5. 下一轮可选假设卡

以下只定义候选问题，并不授权同时运行全部实验。主 Agent 根据 E1 的失败证据选择一个。

| 假设 | 单个主要改动 | 支持/反驳证据 |
|---|---|---|
| 整图缩放使黑头过小，导致漏检 | 固定模型权重，比较整图与预先定义的切片推理 | 小目标分层召回及误报是否变化；无改善则不能继续声称仅由尺寸造成 |
| 当前展示阈值不符合误报优先目标 | 固定模型/数据，在验证集扫描阈值 | 有无同时满足误报约束和最低检出要求的运行点 |
| 坐标转换造成掩码偏移 | 修复被确定性用例证明错误的单个变换 | 已知几何用例通过，真实预测偏移是否消失；不能据此证明轮廓语义正确 |

每轮锁定基线、改变项、固定项、评价数据及预算。切片路线切换阈值时需说明比较的是完整部署策略；若声称只比较切片本身，应保持其他条件一致。

## 6. 执行配置：尚待绑定

下面是配置草案，不是可直接提交的作业。空值不能偷偷替换为默认值。

```yaml
schema_version: '1.0'
experiment_id: SKIN-E001
document_version: '0.1.0'
status: draft
pipeline_mode: detector_box_to_sam3
focus_class: blackheads
class_map_expected:
  0: blackheads
  1: pustules
  2: whiteheads

runtime:
  docker_endpoint: null
  image_digest: null
  container_workdir: null
  readonly_data_mount: null
  writable_code_mount: null
  writable_run_mount: null
  gpu_device: null
  permission_policy_ref: null

inputs:
  raw_dataset_uri: null
  raw_manifest_sha256: null
  clean_manifest_ref: null
  split_manifest_ref: null
  dataset_definition_version: null
  label_completeness_ref: null
  final_test_access_policy_ref: null

models:
  yolo_architecture: null
  yolo_weight_ref: null
  ultralytics_version: null
  sam3_code_revision: null
  sam3_weight_ref: null

training:
  code_revision: null
  seed: null
  input_size: null
  preprocessing_ref: null
  augmentation_ref: null
  batch_size: null
  epochs: null
  optimizer_config_ref: null
  checkpoint_selection_rule: null

inference:
  preprocessing_ref: null
  tiling_config_ref: null
  nms_config_ref: null
  max_detections: null
  threshold_policy_ref: null
  score_semantics_ref: null
  report_policy_version: '0.1.0'

budget:
  total_gpu_hours: null
  wall_time_minutes_per_job: null
  max_training_trials: null
  max_attempts_per_task: null
  max_storage_gb: null

comparison:
  baseline_experiment_id: null
  baseline_weight_ref: null
  frozen_evaluation_ref: null
```

`weight_ref` 等引用采用 AGENTS.md 的产物结构。是否使用切片要显式选择；不用时填写配置中的 `enabled: false`，不能靠未知空值推断关闭。

Docker、数据位置、可用资源由实际环境决定；主 Agent 在已授权范围内调查并填写。模型、训练参数与有限预算由主 Agent提出具体配置；没有得到可用预算依据时不启动训练。这里不要求用户重新批准已经授权的常规实现步骤。

## 7. 冻结与结果

执行 E1 前冻结实际数据划分、预处理、训练配置、预算和开发评估规则。正式最终测试前还须冻结候选权重、阈值、产品范围和验收门槛。探索阶段不要求所有产品门槛预先齐全，但结果只能作探索解释。

本轮结果当前均为未执行，不能填写示例分数。最终使用 AGENTS.md 的分项状态记录，附原始产物和主 Agent 决策。数值门槛的唯一维护位置是 [EVALUATION.md](EVALUATION.md)，不在这里复制另一套。
