# vbas

基于 **Ultralytics YOLO** 的课堂智能分析算法服务（SeaCraft / 教育 IAS 场景）。对外提供 **FastAPI** HTTP 接口，支持 **能力查询、人数统计、抬头（人脸）检测、学生行为、老师行为** 等多路推理。

---

## 功能概览

| 能力 | 说明 | 主要模型 / 逻辑 |
|------|------|------------------|
| **人数检测** | 在指定多边形 ROI 内检测头部相关目标并计数 | `person_count.engine`（类别：Head、Top_Head、Hat、Headphones、Shoulder） |
| **抬头 / 人脸** | ROI 内人脸框检测，用于抬头率等统计 | `face_count.engine` |
| **学生行为** | 玩手机、举手、睡觉、站立、阅读等 | `student.engine` + 与人脸/人数并行 |
| **老师行为** | 讲台区域人物、站/坐、板书、讲授（同主体多标签聚合） | `teacher_behavior.engine` |

- **IAS 同步任务**（`/AE/SyncTasks`）：按任务下发的多边形列表，对本地或挂载目录中的图片做人数 + 人脸，可选输出画框结果图。
- **学生 / 老师 REST 接口**（`/ImageDetect/...`）：支持 Base64、`data:` URL、HTTP(S) 图片 URL、或 `IMAGE_ROOT` 下的相对路径；可选多边形遮罩。

---

## 技术栈

- **Python 3** + **FastAPI** + **Uvicorn**（可选 **uvloop**）
- **Ultralytics YOLO**（`ultralytics`）
- **TensorRT FP16** 推理；**OpenCV**、**NumPy**、**PyTorch/torchvision** 供 Ultralytics 调用层使用
- 生产环境可通过 **Nginx** 对多 Uvicorn 实例做负载均衡（见 `start.sh`）

---

## 仓库结构

```
vbas/
├── README.md
├── main.py                 # FastAPI 启动入口：main:app
├── config.toml
├── config.toml.example
├── start.sh
├── requirements.txt
├── docker/                 # Dockerfile、compose 和部署配置
├── core/                   # 配置、设备和模型加载
├── api/                    # HTTP 路由
├── services/               # 推理、准入和注册心跳
├── schemas/                # 请求与响应模型
├── model/                  # 按显卡型号存放 TensorRT Engine 与私有清单
├── models/                 # 历史源权重，仅离线构建/对照及回退使用
├── scripts/                # 构建和模型保护工具
└── openspec/
```

> **说明**：Docker 构建需从仓库根目录执行，`docker/Dockerfile*` 会引用 `docker/nginx.conf` 和 `scripts/` 下的构建脚本。

---

## TensorRT 模型文件

每个显卡型号目录存放四个 TensorRT FP16 Engine（`person_count.engine`、`face_count.engine`、`student.engine`、`teacher_behavior.engine`）及其 `manifest.json`。当前资产位于 `model/3090/`。静态校验运行 `python scripts/verify_tensorrt_models.py --root model/3090`。真实 GPU 校验和启动命令见 RUNNING.md。

Engine及私有manifest不提交Git。源PT/ONNX留存私有构建和回退区。正式服务不使用PT模型，也不自动降级CPU；torch/torchvision仍为Ultralytics调用层依赖。固定输入为前三模型1088×1920、教师384×640，FP16 I/O、batch1；输入几何与业务兼容性以本轮实际验证记录为准，不宣称任意环境通用。

当前工作仅项目改造与服务器验证，不部署；旧Docker说明不代表当前Engine已通过容器验证。进度和完整出口见 docs/20261119-tensorrt-project-migration/。

---

## 配置说明

### `config.toml`（或 `CONFIG_PATH` 指向的文件）

应用通过环境变量 **`CONFIG_PATH`** 指定配置文件，默认在 `settings.py` 中解析为 `config.toml`；Docker 内 `start.sh` 默认读取 **`/workspace/vbas/config.toml`**。

服务包和部署命名统一使用 `vbas`。外部配置使用 `[VBAS]` 和 `VbasExposeLegacySyncTasks`，密钥引导环境变量使用 `VBAS_*`；启动入口为 `main:app`。注册、心跳和注销请求分别发送到编排服务的 `/api/instances/register`、`/api/instances/heartbeat`、`/api/instances/unregister`，编排服务需同步提供这些接口。

常用字段：

| 字段 | 含义 |
|------|------|
| `IMAGE_ROOT` | 同步任务或行为接口中**相对路径图片**的根目录 |
| `GPU_ID` | CUDA GPU编号或UUID；推荐UUID，CPU配置明确启动失败 |
| `EngineGPUModel` | `"3090"`、`"4070"` 或 `"4090"`，选择 `model/<型号>/`，并须匹配实例实际使用的 GPU |
| `EngineRoot` | 型号目录的父目录，留空使用项目 `model/`。旧配置省略 `EngineGPUModel` 时，显式设置的 `EngineRoot` 仍指向完整模型包目录，两项皆缺省时加载 `model/3090/` |
| `INSTANCE_COUNT` / `WORKERS_PER_INSTANCE` | 与 `start.sh` 配合：多实例时启动 Nginx + 多个 Uvicorn（后端端口从 8981 递增） |
| `Person_Thresd` | 人数模型各类别置信度阈值（Head、Top_Head、Hat 等） |
| `Face_Thresd` | 人脸检测阈值 |
| `Student_Thresd` | 学生行为各类别阈值（Using_phone、Hand_raising、Sleep 等） |
| `Teacher_Behavior_Thresd.MergeIoU` | 新老师行为模型同主体多类别框的高重叠合并阈值，默认 `0.8` |
| `Teacher_Behavior_Thresd.SubjectClusterIoU` | 主体聚类 IoU 阈值，用于把同一老师的姿态框和授课行为框合成一个主体，默认 `0.45` |
| `Teacher_Behavior_Thresd.ImageSize` | 本轮固定 `640`，其他值加载前明确报错；原图分辨率可变化 |
| `Teacher_Behavior_Thresd.sit` / `stand` / `bbwriting` / `teach` | 新老师行为模型各类别默认置信度阈值；`sit` / `stand` 默认 `0.4`，`bbwriting` / `teach` 默认 `0.25`，接口请求中同名字段可临时覆盖 |
| `Teacher_Behavior_Thresd.KeepOnlyMainSubject` | 是否只保留一个主老师主体，默认 `true` |
| `Teacher_Behavior_Thresd.MainSubjectStrategy` | 主主体选择策略，默认 `posture_confidence`：优先按 `sit` / `stand` 姿态置信度选择老师主体 |
| `Teacher_Behavior_Thresd.PostureConflictRatio` | `sit` / `stand` 同时过阈值时的置信度差值比例阈值，默认 `0.10` |
| `Teacher_Behavior_Thresd.PostureConflictDefault` | 姿态冲突不明显或缺失时的默认姿态，默认 `stand` |
| `Teacher_Behavior_Thresd.ForcePostureWhenMissing` | 主体存在但姿态都未过阈值时是否强制输出默认姿态，默认 `true` |

可选：`RESULT_IMAGE_ROOT`、`SAVE_RESULT_IMAGE`（在 `settings.py` 中定义，用于额外保存结果图）。

---

## HTTP API 摘要

除特别说明外，服务默认监听 **`8881`**。

### 运维相关（前缀 `/AE`）

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/AE/WorkerStatus` | VBAS 6.0 实例状态、并发、队列和耗时指标 |
| GET | `/AE/Health` | 轻量健康检查 |
| PUT | `/AE/Drain` | 实例进入排空状态，不再接收新批次 |
| POST | `/AE/SyncTasks` | 旧 IAS 同步任务，默认不暴露；`VbasExposeLegacySyncTasks=true` 时启用 |
| POST | `/AE/SyncTasks2` | 旧 IAS 同步任务 base64 变体，默认不暴露 |

6.0 默认移除 `/AE/Capacity`、`/AE/Capacity_v2`、`/AE/Version`、`/AE/LogLevel` 和 `/ImageDetect/student/v1.0.1`。

### 学生 / 老师行为

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/ImageDetect/student/v1.0.0` | 学生：人数(100)、人脸/抬头(101)、行为(201–205) |
| POST | `/ImageDetect/teacher/v1.0.0` | 老师：讲台人员(100)、坐(201)、站立(202)、板书(203)、讲授(204) |

**学生行为 `ObjectType` 编码**（`student_behavior_service.py`）：

- `100`：人数
- `101`：人脸（抬头）
- `201`：使用手机
- `202`：睡觉
- `203`：举手
- `204`：站立
- `205`：阅读

**老师行为 `ObjectType` 编码**（`teacher_behavior.engine` + 同主体 IoU 聚合）：

- `100`：讲台区域检测到老师主体
- `201`：坐着（`sit`）
- `202`：站立（`stand`）
- `203`：板书（`bbwriting`）
- `204`：讲授（`teach`）

老师接口仅提供主体、站立、坐着、板书和讲授检测。头部姿态检测已移除，响应不再包含 `HeadPoseResult`；旧请求中的 `ReturnHeadPose` 参数会被忽略。

老师接口会按 `SubjectClusterIoU` 把同一老师的姿态框和授课行为框聚合为一个主体。默认只保留一个主主体，选择规则为优先按 `sit` / `stand` 姿态置信度确认主体，再保留 `bbwriting` / `teach` 等授课行为。`sit` / `stand` 最终互斥；当两者置信度差值比例小于等于 `PostureConflictRatio` 时默认输出 `stand` 并标记 `SuspectedSitting=true`，主体存在但姿态都没过阈值时按 `PostureConflictDefault` 兜底输出并标记 `PostureFallback=true`。

老师接口请求体可选传 `Teacher_Behavior_Thresd` 覆盖单次请求阈值，例如只覆盖 `sit` 和 `teach`：

```json
{
  "ImageList": [],
  "Teacher_Behavior_Thresd": {
    "sit": 0.35,
    "teach": 0.4
  }
}
```

未传的类别继续使用 `config.toml` 中的默认阈值。

请求体见 `schemas/stu_tea_behavior.py`：`ImageList` 中每项含 `StoragePath`、`ImageId`、可选 `Points`（多边形）。

### OpenAPI

启动后访问：**`http://<host>:8881/docs`** 可查看交互式 Swagger 文档。

---

## 服务端直接运行

使用已验证的TensorRT/CUDA/torch/Ultralytics环境，配置 `InferenceBackend="tensorrt"`、`InferenceHalf=true`、GPU及项目model路径。模型全部加载warmup成功后才就绪。完整静态/GPU检查、独立端口启动和关闭外部注册的方法见RUNNING.md；Mac仅做CPU工具回归，不运行推理服务。

### 视觉任务编排服务

Kafka 消费、课程任务编排、VBAS 调度、指标聚合和结果入库由独立仓库 `jy-vision-orchestrator-server` 负责。本仓库不再包含编排服务源码、Kafka 生产脚本或课次任务夹具。

VBAS 只通过 `[VBAS].VisionOrchestratorBaseUrl` 向编排服务注册并上报心跳。编排服务的部署和测试方式请查看独立仓库的 `README.md` 和 `app/RUNNING.md`。

---

## Docker 部署

Docker 构建入口统一放在 `docker/`：

- **开发/普通部署**：`docker/Dockerfile`（PyTorch 2.6 / CUDA 11.8）。
- **生产 secure runtime**：`docker/Dockerfile.runtime`（最小运行镜像、Cython 编译产物、加密模型挂载）。

构建时需从仓库根目录执行，保证构建上下文包含 ``、`scripts/` 和 `docker/nginx.conf` 等文件。

容器内：

- 暴露端口 **8881**
- `start.sh` 根据 `INSTANCE_COUNT` 选择单 Uvicorn 或 Nginx + 多 Uvicorn

请将图片目录与模型通过卷挂载到容器内对应路径（如 `IMAGE_ROOT`、`/workspace/vbas/models`）。

---

## 版本与算法说明

应用版本、适配器版本与算法版本字符串定义在 **`core/settings.py`**（如 `APP_VER`、`ALG_VER`）。6.0 默认不再暴露 `/AE/Version`，版本和模型信息通过注册/心跳字段上报给 vision_orchestrator。

---

## 许可证与作者

Docker 镜像中 `LABEL authors="SeaCraft"`。具体开源协议以仓库内授权文件为准（若未提供，请联系项目维护方）。

---

如有接口字段或 IAS 协议变更，请以 `schemas/` 与 `services/` 中的实现为准。


`/AE/SyncTasks2`现已在同一ROI内通过线程并发提交人数、人脸模型，结果全部收齐后返回；多ROI仍按顺序处理，阈值/NMS/响应不变。[改造验证与适用限制](docs/20261123-sync-model-parallel/reports/20261123-parallel-validation/report.md)。此前串行版本的容量/路数报告保留为历史参考。

当前并行版`/AE/SyncTasks2`的完整worker/并发矩阵、持续压力、单张耗时、路数折算及历史测试适用性见[现行TRT全面复测](docs/20261123-synctasks2-trt-revalidation/README.md)。

单张3090、三个接口分别运行时的每路2帧/秒折算、worker/并发取舍及单张耗时，见[路数汇总报告](docs/20261123-RTX3090三接口每秒2帧路数评估报告.md)。
