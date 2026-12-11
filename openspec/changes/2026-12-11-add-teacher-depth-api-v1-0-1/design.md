# Design

## Context

`perf@14c62c3` 在 `core/settings.py` 选卡并预热 TensorRT 检测包。现有教师路由入队后同步解码、检测并合并结果。`main.py` 已持有服务启停和检测准入。增强工件已在项目 `model/`，联合离线冒烟已验证两个引擎和 FoV 能同进程加载。仍需实现和实测 VBAS 请求、子进程、IPC 及资源回收。原设计参考 `docs/teacher-depth-api-v1.0.1.md`，运行和验收契约见本变更的两份规范。

## Goals / Non-Goals

**Goals**

- 一个请求使用同一次图像解码和教师检测，同时返回可独立解读的增强结果。
- 基础检测与部署、子进程、显存和增强超时故障隔离，支持可核验的启停和恢复。
- 使用当前工作区工件与真机图片，给出可复现的进程和多实例容量报告。

**Non-Goals**

- 机位标定、RTSP 接入、讲台离开判定和行为统计。
- 直接从现有图片推导现场绝对深度误差、掩膜 IoU、教师身份准确率或上线 SLA。

## Decisions

### 1. 保留基础检测入口和结果

在现有教师路由旁增加 v1.0.1 Schema 和路由。两版共享基础处理器。保留检测准入和检测时间统计，通过有界线程运行阻塞解码与推理，使增强 IPC 和生命周期仍可调度。取消 HTTP 等待后，已执行的检测仍持有原准入槽，直到同步工作真正结束。

进入 v1.0.1 时记录增强预算起点。仅对请求开关开启、增强可用且取得独立配额的请求保留合格图像缓冲。基础检测完成并释放槽位后，复用同方向解码的连续 BGR8 和已回填的原图教师框。可信 EXIF 从同一份 JPEG 字节有界读取，无需再次解码。按批内索引而非 `ImageId` 关联。基础检测失败直接返回原错误。检测成功时先判定部署级增强可用性，再判定有无唯一有效框和资源上限。保留基础字段的省略空值行为，增强对象内部显式保留 `null`。

### 2. 配置与先行选卡

在现有示例的根表和已有子表之间写入根级 `Device`，并增加独立的 `[TeacherDepth]`。下例只展示变动字段，已有检测配置一并保留。

```toml
Device = "cuda:0"

[TeacherDepth]
Enabled = false
# Manifest = "model/teacher-depth.manifest.json"
# Device = "GPU-<增强卡 UUID>"
```

| 字段 | 默认与职责 |
| --- | --- |
| 根级 `Device` | 推荐示例为 `"cuda:0"`。显式填写时优先并严格校验。只填写旧 `GPU_ID` 的部署沿用原行为。 |
| `[TeacherDepth].Enabled` | 严格布尔，默认 `false`。只用此项启停两个模型。关闭时连清单、IPC 和子进程均无需初始化。 |
| `[TeacherDepth].Manifest` | 可选，默认 `model/teacher-depth.manifest.json`。绝对路径直接使用，相对路径以 VBAS 项目根为基准，不取当前工作目录。 |
| `[TeacherDepth].Device` | 可选，缺省或空字符串继承基础检测实际绑定的 GPU。独立选卡填写 GPU UUID，仅覆盖子进程环境。 |

基础检测由各实例以 FIFO 顺序交接准入名额。`[VBAS].MaxQueueSize` 默认 `128`，仅限制每实例等待的批次数。`0` 在没有名额时保留 HTTP `429`，正值队列达到上限时返回 HTTP `503`。增强 IPC 队列和请求配额沿用各自上限。

CUDA 可见性在导入和初始化 GPU 运行时之前生效。无外部映射时，`cuda:N` 解析为物理序号 `N`，UUID 直接用于单卡绑定。已有单卡映射时 `cuda:0` 使用该卡，UUID 按实际设备身份核对，拒绝其他逻辑序号及冲突或无效映射。选卡后父、子各只见目标 GPU，模型内部统一使用 `cuda:0`。显式无效的根级 `Device` 给出启动错误。增强 `Device` 或清单整体有误时记录增强配置失败，基础检测继续启动。配置迁移更新 Docker 和压测模板，按 TOML 表定位配置，避免改写另一层的 `Device`。

### 3. 模型发布与推理流水线

`EngineRoot` 与现有 `ModelProtection` 继续管理检测工件。增强由独立清单管理，工件相对清单目录解析并校验路径未逸出、字节数、SHA-256、角色、版本、许可记录和 I/O。顶层记录 `pipeline_version`、`protocol_version`、`runtime`、`artifacts` 和 `preprocess`，固定已验收的 GPU、驱动兼容范围、TensorRT、CUDA、Torch、预处理和采样版本。启动过程只读本地资产，支持空缓存和禁外网条件。默认清单由发布工具生成，登记当前路径如下。

| 角色 | 项目根下的路径 | 运行契约 |
| --- | --- | --- |
| 分割 | `model/teacher-depth/pilot-20261210-01/segmentation/pp-humansegv2-mobile-192.fp16.engine` | PP-HumanSegV2-Mobile FP16，FP32 `image` `[1,3,192,192]`，FP32 `probabilities` `[1,2,192,192]`，通道 1 为人体概率。 |
| 深度 | `model/teacher-depth/pilot-20261210-01/depth/depth-pro-s-1080p.fp16-first-bf16.engine` | Depth Pro 2 S FP16 混合，首层注意力保留 BF16。FP32 `image` `[1,3,1080,1920]`，FP32 `inverse_depth` `[1,1,1080,1920]`。 |
| 焦距 | `model/teacher-depth/pilot-20261210-01/focal/model.pt` | 使用本地 FoV 权重，在没有可信 EXIF 焦距的图上估计焦距。深度主网络的 `S/model.pt` 仅在离线构建或对照时使用。 |

框裁至原图并规范为左上含、右下不含。分割 ROI 宽高各向外扩约 10%，每边至少 8 像素且受图片边界限制。转 RGB 后按 `value / 127.5 - 1` 归一化，人体概率双线性映射回原图并截回教师框。按 0.50 阈值、形态学开运算和八连通区域筛选主体，第二候选支持度达到第一候选的 68% 时要求复核。导出框内完整区域，采样带只限制深度处理。

深度转 RGB 整帧并按 ImageNet 归一化。可信 35 mm EXIF 使用 `f_px = f_35mm × hypot(W,H) / hypot(36,24)`，否则用本地 FoV。对齐原图后使用 FP32 计算 `Z = fx / (1920 × inverse_depth)`。在上身有效内部像素中选锚点，邻域半径 3 至 12 像素，使用同一人体区域内概率至少 0.66 且有限正深度的像素。有效像素占比低于 62% 或 `P90 − P10 > max(0.38m, 0.11 × 中位数)` 时复核，其余返回中位数。实现沿用试验中主连通区域支持度、上身带及邻域规则，将值与规则绑定到 `PipelineVersion`。可信 EXIF 可用时跳过 FoV 计算。

### 4. 进程、协议与降级

VBAS lifespan 在 `Enabled=true` 时以单 Uvicorn worker 管理一个由 `Popen` 启动的子进程。继承 Unix socketpair 子端，传递 `CONFIG_PATH` 与选卡环境，子入口使用轻量配置读取并只加载增强资产。就绪握手携带协议版本、发布版本及分割、深度、FoV 各自就绪状态。单阶段资产失败保留其余可执行阶段，FoV 缺失时可信 EXIF 路径仍可用。基础检测按自身条件就绪，子进程可以随后完成启动。进程名称含角色及实例标识，并从 NVIDIA 计算进程列表验证最终机制。

IPC 用两个大端 32 位无符号长度、至多 4 KiB JSON 元数据和可选的有界负载。双端核对长度、坐标、版本、预算、事件顺序和关联标识。消息按 `ready`、`infer`、`accepted`、`segmentation`、`depth`、`rejected` 和取消事件往返。推理消息携带请求 ID、从零开始的批内位置、版本、尺寸、框、可选焦距、剩余时间与掩膜字节预算。单帧 BGR8 负载精确为 `width × height × 3`。分割阶段先回传状态，成功时附带 Base64 负载。深度随后回传结构化结果。有效的内部掩膜、概率图及 Z 图只在子进程保留。父进程立即保存每个合法阶段结果，未完成阶段由父进程补全原因。单帧每请求至多派发一次。

| 内部初值 | 默认 |
| --- | --- |
| 整批增强等待 | 从接口入口起 1500 ms，扣除检测时间和 100 ms 响应预留。 |
| 在途及输入 | 最多 2 个在途增强请求，每批最多 4 帧，每帧最多 2,073,600 像素，每批 Base64 掩膜累计最多 2 MiB。 |
| 子进程 GPU 队列 | 1 个执行槽，最多 1 帧排队，队列等待至多 100 ms。 |
| 单阶段 | 分割 250 ms，掩膜编码 80 ms，深度与焦距合计 600 ms，受整批剩余预算限制。 |
| 生命周期 | 启动就绪至多 15 s，自 `accepted` 起单帧硬上限 3 s。 |

双端均用单调时钟检查读写、排队、执行和总预算，GPU 开始前重查。父进程超时后及时返回已有结果，取消移除未执行任务。已经进入 CUDA 的任务继续占槽，完成或进程退出才释放。硬超时、故障或退出先回收所属旧进程，再重启并重新握手。使用有界重启间隔，给基础检测让出资源。服务关闭先停派发并排空，随后关闭 IPC 并回收子进程。监控阶段耗时、原因、请求及帧索引、队列水位、实际 GPU 槽、显存和重启，日志省略图片、掩膜和原始 EXIF。

| 判定点 | 逐图原因码 |
| --- | --- |
| 部署和启动 | `enhancement_disabled`、`enhancement_config_invalid`、`enhancement_worker_unavailable` |
| 检测框 | `no_object_type_100`、`multiple_teacher_boxes`、`invalid_teacher_box` |
| 人体区域或分割 | `competing_person_regions`、`insufficient_person_mask`、`segmentation_unavailable`、`segmentation_inference_failed`、`segmentation_timeout` |
| 深度取样 | `short_person_component`、`no_upper_body_band`、`no_confident_interior_body_pixel`、`insufficient_valid_interior_depth`、`interior_depth_discontinuity` |
| 深度后端或焦距 | `unsupported_depth_resolution`、`focal_unavailable`、`depth_backend_unavailable`、`depth_inference_failed`、`depth_timeout` |
| 掩膜编码 | `mask_encoding_failed`、`mask_encoding_timeout`、`mask_response_limit` |
| 输入、队列及协议 | `image_size_limit`、`frame_limit_exceeded`、`enhancement_busy`、`enhancement_queue_timeout`、`enhancement_timeout`、`enhancement_protocol_error` |

部署级原因优先于教师框判断。调度时先识别超限帧与配额耗尽，随后按实际截止时间和已完成阶段判定。收到子进程明确的阶段原因时保留该原因。收到分割后达到独立深度等待上限用 `depth_timeout`，总预算到期用 `enhancement_timeout`。原检测状态由原流程决定。

### 5. 真机验收与报告

- 复用现有脚本的配置生成、HTTP 负载和 GPU 采样能力。隔离跑批按私有 `INSTANCE_COUNT` 配置启动对应数量的真实 `main:app`，每实例用唯一实例 ID、端口和日志，禁用对外注册。标准启动入口与直接运行 Uvicorn 均走应用同一套父子生命周期。测试端按请求轮转所有就绪端口，绕开会写入系统 Nginx 配置的多实例脚本分支。所得容量对应 VBAS HTTP 后端，报告记录拓扑。
- 用兼容 RTX 4090 对同卡和独立增强卡各做启动冒烟。首轮矩阵把实例均衡分配到本机已验证可用的 RTX 4090，通过 UUID 固定父子选卡。每个实例有各自的检测与增强模型内存。测到的部署和每卡实例数写入报告，不能创建额定实例数时记录证据。
- 从 `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv` 验证如 `vbas-api-<instance>`、`vbas-teacher-depth-<instance>` 的可区分角色名，按 PID、进程启动时间和父子关系核对，不接受仅修改日志、报表或 `ps` 的显示。冷启动、预热、稳定运行、压力峰值和停服后记录 GPU 进程及显存。采样峰值注明采样频率。
- 在隔离实例先测 v1.0.0、新版关闭、新版开启、混合批次、边界和故障。目录现有 1,577 张 1080p JPEG，均无可信 EXIF 焦距标签。本地样本 `image1/00000001-ddna.jpg` 可用于两引擎与 FoV 的端到端成功冒烟。用派生图片验证可信 EXIF、旋转、720p 和超限输入。确定性失败用自动化故障注入。离线 `14.2025 m` 和历史状态数可用于诊断。
- 每个矩阵组合确认所有实例和子进程就绪，再对每个实例独立预热，热身记录不计入样本。测量窗口用固定排序的同一完整图片清单，每图一次，预编码成单图 JSON。同步放行指定数量的客户端，各最多一个在途请求，无自动重试，分配到各真实实例。固定准入队列、客户端超时和 GPU 分配策略并记录实际值。报告每组的设置并发、实际在途峰值、实例实收请求、总吞吐、基础检测成功吞吐、增强成功吞吐、P50/P95/P99、HTTP 状态、增强状态与原因、响应字节、显存及意外故障。另用 `INSTANCE_COUNT=1`、并发 4，同卡和同一图片清单采集旧版、新版关闭和混合流量的对照。
- 运行器保存本轮 PID、启动时间、GPU 和端口，只清理本轮资源，覆盖部分启动失败、中断和超时。先正常停服与回收，再核对本轮 GPU PID、监听端口和显存。报告列出已测和未达组合。可预期准入和增强降级按类型统计，意外阻断、OOM 或缺失有效测量的组合单列。真实图片容量结果无需预设生产 SLA。

## Risks / Trade-offs

- 检测和增强在同一张卡时，GPU 并行容量与显存竞争影响两版接口。用按进程采样及混合流量定位争用，保留独立 GPU 绑定。
- 增强包可能与 GPU 架构、TensorRT 或 Torch 运行时不兼容。用独立清单校验与冷启动约束范围，运行期只保留已通过的能力。现有增强工件在 RTX 4090 和 TensorRT 10.13.3.9 上核验。
- 现有图片没有独立光轴真值及掩膜或主体标注。接口、进程与容量验收使用本地样本和确定性夹具，现场精度由计划上线的样本另行测量。
- 模型发布需要覆盖实际用途的资产授权及来源记录。相同接口和验收适用于获准替代工件。

## Migration Plan

1. 部署新版本时保留现有检测包与旧 `GPU_ID` 配置，增强默认关闭。用根级 `Device` 迁移配置，验证实际选卡。示例采用新字段。
2. 在隔离环境准备清单和获准的增强工件，开启 `[TeacherDepth].Enabled` 并重启 VBAS。通过实际模型和容量验收后，调用方按需切换 v1.0.1 并传 `ReturnTeacherDepth=true`。
3. 客户端回退可关闭请求开关或调用 v1.0.0。服务端关闭增强或切换至上一个已验收清单后重启。现场放行前由上线方确认准确性、出值率、错人率和时延指标。
