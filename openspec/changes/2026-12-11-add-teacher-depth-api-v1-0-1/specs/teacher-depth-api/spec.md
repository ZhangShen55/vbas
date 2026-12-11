# Teacher Depth API

## Purpose

让调用方可以在一次教师检测请求中取得与原图和已检测主体对齐的人体掩膜及米制光轴深度，并独立判断两个输出的状态。运行方可以通过同一个部署开关控制两种增强模型及其资源。

## ADDED Requirements

### Requirement: v1.0.1 按请求启用增强

VBAS SHALL 提供 `POST /ImageDetect/teacher/v1.0.1`，沿用 v1.0.0 的图片请求、检测结果及准入语义。仅 v1.0.1 SHALL 在 OpenAPI 声明可选严格布尔字段 `ReturnTeacherDepth`，默认 `false`，以及逐图可选的两个增强对象。

#### Scenario: 原接口或新版关闭增强

- **WHEN** 请求 v1.0.0，或请求 v1.0.1 并省略开关或传入 `false`
- **THEN** 响应 SHALL 沿用原 `StatusObject`、`DataList`、`ResultList`、五类检测项和省略空值的语义，增强对象均省略且无增强派发

#### Scenario: 严格开关和基础检测错误

- **WHEN** v1.0.1 开关为 `null`、字符串或数字，或出现检测准入拒绝、排空、整批解码或检测失败
- **THEN** API SHALL 分别沿用 HTTP `422`、`429/503` 和 `500`，保持原错误结构且无增强派发
- **WHEN** `ImageList` 为空
- **THEN** API SHALL 返回 HTTP `200`、原业务状态 `500` 和空 `DataList`

#### Scenario: 新版开启增强且基础检测成功

- **WHEN** `ReturnTeacherDepth=true` 且基础检测成功
- **THEN** API SHALL 保留基础检测字段及计时口径，并在每个逐图项追加两个增强对象
- **AND** 响应 SHALL 按输入顺序和批内位置关联结果，正确处理重复 `ImageId`，复用每张图一次解码和一次教师检测所得数据

### Requirement: 增强可用性仅写入逐图结果

在基础检测成功的请求中，VBAS SHALL 通过两个逐图增强对象的 `Status` 和 `Reason` 报告可用性和质量。增强超时、过载、资产错误或子进程故障 SHALL 保持原 HTTP `200` 与原业务状态。

#### Scenario: 部署关闭、配置无效或增强子进程未就绪

- **WHEN** 请求增强且检测成功，但增强部署关闭、配置或清单整体无效，或工作进程启动中、未就绪、退出或重启
- **THEN** 所有返回的逐图项 SHALL 在两个增强对象中分别报告 `unavailable` 和 `enhancement_disabled`、`enhancement_config_invalid` 或 `enhancement_worker_unavailable`，包括无教师框的逐图项
- **AND** 该请求 SHALL 无需等待增强启动

#### Scenario: 增强可用而检测框缺失或无效

- **WHEN** 增强可用但无 `ObjectType=100` 框，或该类框多于一个或裁剪后无效
- **THEN** 两个对象 SHALL 报告相应的 `no_box / no_object_type_100` 或 `needs_review / multiple_teacher_boxes`、`needs_review / invalid_teacher_box`，且无该帧模型派发

#### Scenario: 阶段失败、上限和部分成功

- **WHEN** 帧或响应达上限、队列或预算到期、协议错误，或其中一个阶段失败
- **THEN** API SHALL 用对应阶段或资源原因码填充无法完成的对象，并保留已收到的合法阶段结果
- **AND** 分割无法产生可靠内部掩膜时 SHALL 跳过深度，PNG 编码失败或超限时 SHALL 允许已生成有效内部掩膜的帧继续取样

### Requirement: 基础检测的有界排队

VBAS SHALL 对每个实例独立执行有界先到先服务排队。`[VBAS].MaxQueueSize` SHALL 默认允许 128 个等待批次，正在执行的批次由 `MaxConcurrentBatches` 单独限制。

#### Scenario: 实例满载

- **WHEN** 实例没有可用的检测名额
- **THEN** 上限为 `0` 时 SHALL 返回 HTTP `429`。正值且还有队列空间时 SHALL 等待基础准入，到达等待上限时 SHALL 返回 HTTP `503`

#### Scenario: 队列取消和排空

- **WHEN** 排队任务取消或实例进入排空
- **THEN** VBAS SHALL 回收取消任务的等待名额，并以 HTTP `503` 拒绝排空时仍在等待及新到的批次。已取得名额的批次 SHALL 可以完成

### Requirement: 教师人体掩膜和光轴深度

增强 SHALL 使用原图坐标系与唯一有效教师框，分割完整主人体区域，深度沿相机光轴输出米制 Z，使用同一区域内的上身像素。两个对象 SHALL 各自使用 `ok`、`no_box`、`needs_review` 或 `unavailable`，成功时 `Reason` 为 `null`，失败时给出稳定原因码和显式空的业务值。

#### Scenario: 输出掩膜

- **WHEN** 主体区域可靠且序列化成功
- **THEN** `TeacherSegmentationResult` SHALL 返回 `MaskBox` 的 `X/Y/Width/Height` 与同尺寸的 `MaskPngBase64`。掩膜 SHALL 是仅含 0 和 255 的单通道 PNG，前景表示框内完整可见主人体区域

#### Scenario: 输出深度

- **WHEN** 当前帧的解码尺寸、焦距、内部掩膜和光轴深度邻域通过校验
- **THEN** `TeacherDepthResult` SHALL 返回有限正数 `DepthZM`、原图整数 `SamplePoint`、有效 `SamplePixelCount`、`FocalSource` 和已校验的 `PipelineVersion`。首发优先使用可信 EXIF 的 `exif`，否则使用本地 FoV 的 `estimated`
- **AND** 深度值 SHALL 以米为单位，最多四位小数，取合格上身邻域的原始光轴 Z 中位数

#### Scenario: 深度不适用

- **WHEN** 分割成功，但解码尺寸为增强像素限额内的非 1920×1080，或缺少可信 EXIF 且 FoV 不可用，或合格采样不足
- **THEN** 分割 SHALL 保留自己的结果，深度 SHALL 报告 `unsupported_depth_resolution`、`focal_unavailable` 或对应的 `needs_review` 原因

### Requirement: 统一的增强部署和资产

VBAS SHALL 用 `[TeacherDepth].Enabled` 同时控制分割和深度。开关缺省或为 `false` 时 SHALL 跳过增强清单、IPC 和子进程。启用时每个 VBAS 实例 SHALL 管理一个本地模型子进程，提供就绪、回收和故障后恢复，并由 VBAS 的原 HTTP 端口提供接口。

#### Scenario: 启动和本地加载

- **WHEN** 增强开启并部署了可用资产
- **THEN** VBAS SHALL 在保持自身检测就绪语义的同时启动增强子进程，由子进程只读、离线校验和加载增强清单登记的两个 TensorRT engine 与 FoV 权重并预热，报告阶段就绪信息
- **AND** 检测引擎 SHALL 在父进程中由两版教师接口共享，增强工件 SHALL 在每个子进程生命周期常驻，普通请求 SHALL 无需加载模型或拉起进程

#### Scenario: 取消、超时和退出

- **WHEN** HTTP 请求取消、增强超过硬时限、子进程退出或 VBAS 正常停止
- **THEN** VBAS SHALL 停止已取消工作的后续派发，已开始的 GPU 工作持有槽位直到执行完成或进程退出。需要恢复时 SHALL 回收故障进程并等待新进程就绪，关闭时 SHALL 回收所属子进程及 IPC

### Requirement: 检测设备迁移与增强 GPU 继承

VBAS SHALL 在 CUDA 初始化前完成单卡映射。根级 `Device` 支持 `cuda:N` 与 GPU UUID，优先于 `GPU_ID`。仅配置 `GPU_ID` 时 SHALL 沿用原语义。可选的 `[TeacherDepth].Device` 缺省或为空时继承检测实际选卡，显式覆盖使用增强卡的 GPU UUID。

#### Scenario: 根级设备选择

- **WHEN** 启动时没有外部 CUDA 设备绑定
- **THEN** VBAS SHALL 按配置下发一个可见设备并使用逻辑 `cuda:0`
- **WHEN** 外部已绑定一个 GPU
- **THEN** 新配置的 `cuda:0` 或与绑定匹配的 UUID SHALL 使用该 GPU。非法值、其他逻辑序号、多卡或冲突绑定 SHALL 有明确启动错误，显式错误的新字段优先报错

#### Scenario: 独立增强 GPU

- **WHEN** `[TeacherDepth].Device` 指定有效的独立 GPU UUID
- **THEN** 增强子进程 SHALL 绑定该 GPU 并使用自身逻辑 `cuda:0`，基础检测 SHALL 继续使用其原 GPU
- **WHEN** 增强卡不可用或不支持当前增强资产
- **THEN** 基础检测 SHALL 保持可用，受影响的增强输出 SHALL 逐图报告原因
