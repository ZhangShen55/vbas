# Proposal

## Why

教师检测 v1.0.0 已返回教师框，课堂调用方还需要同一帧的教师人体掩膜和米制光轴深度。让现有 VBAS 请求按需执行这两步，可以复用检测结果，并让增强资源或推理故障局限在逐图增强响应中。

## What Changes

- 以 `perf@14c62c3` 的 `POST /ImageDetect/teacher/v1.0.0` 为兼容基线，新增 `POST /ImageDetect/teacher/v1.0.1`。严格布尔字段 `ReturnTeacherDepth` 默认关闭。开启后按图返回 `TeacherSegmentationResult` 与 `TeacherDepthResult`，保留原检测字段和状态。
- 基础检测每图执行一次。对含唯一有效 `ObjectType=100` 框的图，先用 PP-HumanSegV2-Mobile 得到主人体掩膜，再以 Depth Pro 2 S 的整帧结果在掩膜上身取样。增强结果按输入顺序合并，阶段故障保留已经完成的结果。
- 通过 `[TeacherDepth].Enabled` 同时启停分割与深度。VBAS 启用时在每个实例中监督一个本地模型子进程，默认关闭时跳过清单和子进程。增强使用独立的本地发布清单，登记两个 TensorRT engine 和 FoV 回退权重。
- 根级 `Device = "cuda:0"` 作为检测设备标准写法，旧 `GPU_ID` 配置继续可用。增强默认继承检测卡，支持用 `[TeacherDepth].Device` 的 GPU UUID 单独绑定。
- 在实际部署进程上验证接口、GPU 角色名和负载。以 `tests/teacher_test_img` 的真实图片覆盖 `INSTANCE_COUNT=1/2/4/8` 与总并发 `4/8/16/32/64` 的 20 个组合，提交结果和服务回收证据。

## Capabilities

### New Capabilities

- `teacher-depth-api` — 教师检测按需返回人体掩膜和测距，以及承载增强的本地模型与进程契约。
- `teacher-depth-gpu-validation` — 对教师增强接口的真实 HTTP、GPU 进程、多实例容量和运行资源回收提供可复现的验收。

### Modified Capabilities

## Impact

涉及教师路由和 Schema、基础检测复用和准入、TensorRT 启动配置、VBAS 子进程监管与 IPC、配置和 Docker 示例、模型发布以及压测脚本。部署继续使用 VBAS HTTP 入口。运行工件和实测图片由部署或验收环境提供。现场标注、指标与授权是后续发布放行的输入。
