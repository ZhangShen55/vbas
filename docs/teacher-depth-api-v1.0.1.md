# 教师检测接口 v1.0.1 测距与人体分割设计

**实施与部署说明 · 2026 年 12 月 11 日 · 兼容基线 `perf@14c62c3`**

`POST /ImageDetect/teacher/v1.0.1` 提供可选的逐图测距与人体分割输出。服务复用 `ObjectType=100` 教师框，提取框内的教师人体掩膜，再从同帧深度图取上身局部中位数。调用方显式开启时，每张图分别收到米制光轴深度 `Z` 和教师人体掩膜。原检测接口的字段、值和状态按现行契约输出。

`v1.0.1` 作为独立路由提供增强能力，请求和部署均默认关闭。现有检测以 `perf@14c62c3` 为基线，离线算法记录见第五节。Apple Depth Pro 2 S 的公开权重仅限非商业科研，并明确排除产品开发以及商业产品或服务用途。产品部署须取得覆盖用途的授权，或接入许可适用并通过同一套验收的深度模型。[Apple 模型权重许可](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)

# 一、能力边界

输入为现有检测接口接收的一张或一批教室图像。每张图找到唯一有效的 `ObjectType=100` 框后，增强对应检测器选中的主主体。`perf` 默认会从多个候选中保留一个主主体，仍可能选到其他人员，错人率纳入验收。掩膜表示框内可见的人体轮廓，测量点通常落在上身。`DepthZM` 是沿相机光轴的 Z，单位为米。斜距如有需求，可基于与该帧匹配的相机内参和采样坐标另行定义。

录制视频和 RTSP 相机流由调用方解码、选帧并调用同一接口。调用方沿用图像 ID 和已有帧时间字段回写结果。逐帧记录可供下游分析，讲台范围标定、下台行为判定、次数和时间段统计属于后续需求。

# 二、v1.0.1 接口契约

**新增路由**为 `POST /ImageDetect/teacher/v1.0.1`。兼容基线为本仓库 `perf@14c62c3` 的 `POST /ImageDetect/teacher/v1.0.0`。请求沿用 `TeacherBehaviorRequest`，其中 `ImageList` 必填，逐图 `ImageId` 和 `StoragePath` 必填。`Points`、帧信息、`Teacher_Behavior_Thresd`、`task_id`、`batch_id` 和 `stream_type` 延续现有定义。响应顶层为 `StatusObject`、`DataList`，旧逐图项为 `StatusObject`、`ResultList`。增强按批内索引关联图像和结果，响应沿输入顺序回显 `ImageId`，允许同一批出现重复 ID。教师框取自 `ObjectType=100` 的 `ObjectPostList`。[现有路由与 Schema](../api/stu_tea_behavior.py) · [请求及响应字段](../schemas/stu_tea_behavior.py)

`v1.0.1` 在请求顶层新增 `ReturnTeacherDepth`，默认 `false`，对本次 `ImageList` 生效。Swagger 单独声明此可选布尔字段，显式传入只接受 JSON `true` 或 `false`。`null`、数字和字符串返回 HTTP `422`。开启后同时请求光轴深度和人体掩膜，两项可独立成功。

| 请求值 | 服务端状态 | 推理与响应 |
| --- | --- | --- |
| 省略或 `false` | 任意 | 沿用原检测流程，两个新增结果字段均省略。 |
| `true` | `[TeacherDepth].Enabled=true` 且子进程已完成就绪握手 | 复用原检测框，按图执行分割和深度推理。在 `DataList[]` 逐图追加 `TeacherDepthResult` 和 `TeacherSegmentationResult`。 |
| `true` | 部署关闭、配置无效，或子进程未启动、未就绪、已退出 | 基础检测照常执行。检测成功时按原 `StatusObject`、`ResultList` 和 HTTP `200` 返回，逐图在受影响的增强对象中标明 `unavailable` 和 `Reason`。 |

两个新字段在 `v1.0.1` 的逐图响应 Schema 中均为可选。开关为 `true` 时，正常检测响应的每个逐图项都含两个对象。关闭时两个键均省略。旧字段按现有 `response_model_exclude_none=True` 的语义输出。两个新对象内部保留显式 `null`。例如零计数检测项省略 `ObjectPostList`，增强结果的 `Reason` 在成功时返回 `null`，失败时业务数据字段返回 `null`。

检测部分沿用本次检测生成的结果对象。`TimeStamp`、`UseTimeMs` 按原检测口径生成。增强阶段单独计时，HTTP 端到端耗时覆盖两段。Schema 校验通过后按原流程进入检测准入。非法开关仍返回 HTTP `422`，检测准入 `429/503`、解码或检测异常的整批 `500` 均沿用基线。空 `ImageList` 沿用 HTTP `200`、顶层 `StatusCode=500` 和 `DataList=[]`。所有增强可用性问题均通过逐图对象报告，基础检测决定 HTTP 和旧业务状态。

## 增强不可用时的逐图响应

当 `ReturnTeacherDepth=true` 时，VBAS 从当前进程状态取得增强可用性，基础检测照常执行。部署级增强不可用时，检测成功的批次仍返回 HTTP `200`，三个原因码只用于 `DataList[i]` 内的增强对象。该批次跳过增强调度和启动等待。

| 增强对象的 `Reason` | 触发条件 |
| --- | --- |
| `enhancement_disabled` | `[TeacherDepth].Enabled=false` 或缺省。VBAS 启动时已跳过增强子进程。 |
| `enhancement_config_invalid` | 开关已开启，增强配置或发布清单无法通过整体校验。 |
| `enhancement_worker_unavailable` | 子进程未启动、启动或预热中、未完成有效 `ready` 握手、已退出或正在重启。 |

例如，部署开关关闭、基础检测成功时，同一 `DataList[i]` 在原 `StatusObject` 和 `ResultList` 旁增加以下两个对象。

```json
{
  "TeacherDepthResult": {
    "Status": "unavailable",
    "Reason": "enhancement_disabled",
    "DepthZM": null,
    "SamplePoint": null,
    "SamplePixelCount": null,
    "FocalSource": null,
    "PipelineVersion": null
  },
  "TeacherSegmentationResult": {
    "Status": "unavailable",
    "Reason": "enhancement_disabled",
    "MaskBox": null,
    "MaskPngBase64": null
  }
}
```

调用方分别读取两个增强对象的 `Status` 和 `Reason`。子进程可用时，单阶段故障只影响无法继续执行的阶段。例如深度不可用时，分割仍可成功；分割推理失败时，依赖内部掩膜的深度也会降级。子进程在处理期间退出时保留已经收到的结果。OpenAPI 的基础检测准入错误沿用现有 `detail` 格式。

## v1.0.1 请求示例

```json
{
  "ImageList": [
    {
      "ImageId": "frame-69",
      "StoragePath": "<JPEG Base64>"
    }
  ],
  "ReturnTeacherDepth": true
}
```

联调时对 VBAS 的 HTTP 端口发送请求。以下用 `base64` 编码图片，`jq` 从标准输入构造请求 JSON。由旧接口迁移的调用方只需切换路径并按需加入开关。调用方应在 HTTP 成功后分别读取两个增强对象的 `Status`。

```bash
base64 -w0 ./frame.jpg |
  jq -Rs '{ImageList: [{ImageId: "frame-69", StoragePath: .}], ReturnTeacherDepth: true}' |
  curl -sS -i -H 'Content-Type: application/json' --data-binary @- \
    http://127.0.0.1:8981/ImageDetect/teacher/v1.0.1
```

## v1.0.1 开启后的成功响应示例

以下使用示意框和测距数值。两个新增字段与逐图的 `StatusObject`、`ResultList` 同级。坐标原点为解码后原图左上角，X 向右、Y 向下。`<PNG Base64>` 是返回内容的占位符。两个示例中的计时数值仅作示意。

```json
{
  "StatusObject": {
    "StatusCode": 0,
    "StatusString": "success",
    "ImageIdList": [
      "frame-69"
    ],
    "TimeStamp": 1796885700,
    "UseTimeMs": 29
  },
  "DataList": [
    {
      "StatusObject": {
        "ImageId": "frame-69",
        "StatusCode": 0,
        "StatusString": "success",
        "TimeStamp": 1796885700,
        "UseTimeMs": 28
      },
      "ResultList": [
        {
          "ObjectType": 100,
          "ObjectCount": 1,
          "ObjectPostList": [
            {
              "LeftTopX": 1620,
              "LeftTopY": 430,
              "RightBtmX": 1840,
              "RightBtmY": 890,
              "Confidence": 0.95
            }
          ]
        },
        {
          "ObjectType": 201,
          "ObjectCount": 0
        },
        {
          "ObjectType": 202,
          "ObjectCount": 1,
          "ObjectPostList": [
            {
              "LeftTopX": 1620,
              "LeftTopY": 430,
              "RightBtmX": 1840,
              "RightBtmY": 890,
              "Confidence": 0.95,
              "SuspectedSitting": false,
              "PostureFallback": false
            }
          ]
        },
        {
          "ObjectType": 203,
          "ObjectCount": 0
        },
        {
          "ObjectType": 204,
          "ObjectCount": 0
        }
      ],
      "TeacherDepthResult": {
        "Status": "ok",
        "Reason": null,
        "DepthZM": 12.3071,
        "SamplePoint": {
          "X": 1739,
          "Y": 576
        },
        "SamplePixelCount": 121,
        "FocalSource": "estimated",
        "PipelineVersion": "teacher-depth-pilot-20261210.1"
      },
      "TeacherSegmentationResult": {
        "Status": "ok",
        "Reason": null,
        "MaskBox": {
          "X": 1620,
          "Y": 430,
          "Width": 220,
          "Height": 460
        },
        "MaskPngBase64": "<PNG Base64>"
      }
    }
  ]
}
```

## v1.0.1 省略开关或显式关闭的响应示例

```json
{
  "StatusObject": {
    "StatusCode": 0,
    "StatusString": "success",
    "ImageIdList": [
      "frame-69"
    ],
    "TimeStamp": 1796885700,
    "UseTimeMs": 29
  },
  "DataList": [
    {
      "StatusObject": {
        "ImageId": "frame-69",
        "StatusCode": 0,
        "StatusString": "success",
        "TimeStamp": 1796885700,
        "UseTimeMs": 28
      },
      "ResultList": [
        {
          "ObjectType": 100,
          "ObjectCount": 1,
          "ObjectPostList": [
            {
              "LeftTopX": 1620,
              "LeftTopY": 430,
              "RightBtmX": 1840,
              "RightBtmY": 890,
              "Confidence": 0.95
            }
          ]
        },
        {
          "ObjectType": 201,
          "ObjectCount": 0
        },
        {
          "ObjectType": 202,
          "ObjectCount": 1,
          "ObjectPostList": [
            {
              "LeftTopX": 1620,
              "LeftTopY": 430,
              "RightBtmX": 1840,
              "RightBtmY": 890,
              "Confidence": 0.95,
              "SuspectedSitting": false,
              "PostureFallback": false
            }
          ]
        },
        {
          "ObjectType": 203,
          "ObjectCount": 0
        },
        {
          "ObjectType": 204,
          "ObjectCount": 0
        }
      ]
    }
  ]
}
```

## 深度结果 `TeacherDepthResult`

| 字段 | 类型与含义 |
| --- | --- |
| `Status` | 字符串。`ok`、`no_box`、`needs_review` 或 `unavailable`。 |
| `Reason` | 字符串或 `null`。非成功状态返回稳定的原因码。 |
| `DepthZM` | 有限正数或 `null`。合格上身邻域的原始光轴 Z 中位数，单位为米，序列化保留至多四位小数。 |
| `SamplePoint` | `{X, Y}` 或 `null`。邻域锚点，使用原图整数像素。 |
| `SamplePixelCount` | 整数或 `null`。参与中位数计算的有效像素数。 |
| `FocalSource` | 字符串或 `null`。首发产生 `exif` 或 `estimated`。`calibrated` 留待逐图机位标定接入，使用无需焦距的获准后端时为 `null`。 |
| `PipelineVersion` | 字符串或 `null`。取自已校验增强清单中的 `pipeline_version`，标识分割、深度、焦距模型与取样规则的组合。服务关闭或尚未取得已校验的版本时为 `null`。 |

## 人体分割结果 `TeacherSegmentationResult`

| 字段 | 类型与含义 |
| --- | --- |
| `Status` | 字符串。使用 `ok`、`no_box`、`needs_review` 或 `unavailable`，独立反映分割结果。 |
| `Reason` | 字符串或 `null`。非成功状态返回稳定的原因码。 |
| `MaskBox` | `{X, Y, Width, Height}` 或 `null`。二值 PNG 在原图中的左上位置和尺寸，单位为像素。 |
| `MaskPngBase64` | 标准 Base64 字符串或 `null`。8 位单通道 PNG，255 表示主主体的可见前景，0 表示其余区域。字符串无 data URI 前缀或换行。 |

掩膜使用教师框内被选中的完整人体连通区域，上身限制用于后续测距。`MaskBox` 取裁剪到解码原图边界的教师框，采用 `[X, X+Width) × [Y, Y+Height)`。PNG 宽高与 `MaskBox` 一致，像素 `(u, v)` 映射到原图 `(X+u, Y+v)`。完整掩膜导出与对齐单独验收。

## 空值和降级

| 情况 | `TeacherDepthResult` | `TeacherSegmentationResult` |
| --- | --- | --- |
| 教师框、人体掩膜和深度均有效 | `ok` | `ok` |
| 部署级增强不可用且原检测成功 | `unavailable`，原因见第二节 | 同深度 |
| 增强可用但原检测未找到教师框 | `no_box`，`no_object_type_100` | 同深度 |
| 检测框或人体掩膜无法可靠选定 | `needs_review`，按失败步骤使用 `multiple_teacher_boxes`、`invalid_teacher_box`、`competing_person_regions` 或 `insufficient_person_mask` | 同深度 |
| 人体掩膜有效，上身采样或深度质量不足 | `needs_review`，使用 `short_person_component`、`no_upper_body_band`、`no_confident_interior_body_pixel`、`insufficient_valid_interior_depth` 或 `interior_depth_discontinuity` | 按 PNG 结果确定 |
| 分割推理不可用、失败或超时 | `unavailable`，使用 `segmentation_unavailable`、`segmentation_inference_failed` 或 `segmentation_timeout` | 同深度 |
| 掩膜有效，深度尺寸不支持、焦距缺失、后端不可用、推理失败或超时 | `unavailable`，使用 `unsupported_depth_resolution`、`focal_unavailable`、`depth_backend_unavailable`、`depth_inference_failed` 或 `depth_timeout` | 按 PNG 结果确定 |
| 内部掩膜有效，PNG 编码失败、超时或本批返回预算用尽 | 按有效内部掩膜和测距结果确定 | `unavailable`，使用 `mask_encoding_failed`、`mask_encoding_timeout` 或 `mask_response_limit` |
| 已受理请求取得有效框，增强任务因限额、排队或进程故障未能完成 | 未取得结果的阶段返回 `unavailable`，原因见第四节 | 已取得的阶段结果保留 |

`ok` 时 `Reason` 为 `null`，其他状态带表中的稳定原因码，业务数据为 `null`。`PipelineVersion` 按字段定义独立赋值。先按原规则处理基础检测异常。检测成功且请求增强时，若部署级增强不可用，逐图记录对应原因；其余情况再判断无框、框不合法、多框，以及第四节的阶段状态。空批次沿用基础检测的空 `DataList`。下面示例为掩膜有效、深度邻域跳变过大。

```json
{
  "TeacherDepthResult": {
    "Status": "needs_review",
    "Reason": "interior_depth_discontinuity",
    "DepthZM": null,
    "SamplePoint": null,
    "SamplePixelCount": null,
    "FocalSource": null,
    "PipelineVersion": "teacher-depth-pilot-20261210.1"
  },
  "TeacherSegmentationResult": {
    "Status": "ok",
    "Reason": null,
    "MaskBox": {
      "X": 1620,
      "Y": 430,
      "Width": 220,
      "Height": 460
    },
    "MaskPngBase64": "<PNG Base64>"
  }
}
```

# 三、深度与分割如何结合

1. **解析并对齐教师框。** 按批内索引取得同一张解码原图和 `ObjectType=100` 的唯一框。沿用检测使用的解码方向与坐标，`Points` 仅影响旧检测，增强使用检测已回填到原图的框和完整原图。内部将框规范为左上含、右下不含的区间并裁到原图边界，公开的检测框保持原值。裁剪后宽高必须大于零。

2. **在框周围分割人体。** 宽、高两个方向分别扩约 10%，每边至少 8 像素，限制在图像内。将裁剪内容缩放到 `192×192`，转 RGB，按 `value / 127.5 − 1` 归一化。PP-HumanSegV2-Mobile 的 TensorRT FP16 engine 输出两通道 Softmax 概率，取索引 `1` 的人体前景通道，双线性映射回裁剪区域，再截回教师框。主体身份沿用原检测。引擎输入输出均为 FP32。[分割引擎 I/O](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/trt_pp_runtime.py:22)

3. **在整张图上预测深度。** 首发深度工件使用解码尺寸 `1920×1080` 的整帧 RGB，保留透视信息，生成与原图对齐的浮点 Z 图。启用 EXIF 时从同一份原始 JPEG 字节提取有界的 EXIF 段，焦距解析计入增强阶段。可信且正有限的 `FocalLengthIn35mmFilm` 按 `f_px = f_35mm × hypot(W,H) / hypot(36,24)` 换算到解码原图的像素单位。无法确认标签或图像几何时由本地 FoV 模型估计。首发沿用原请求结构，逐图机位标定另行接入，届时需匹配摄像头、变焦、方向和分辨率。课堂图片离线验证均采用模型估计。[Apple Depth Pro 2 推理说明](https://github.com/apple-aiml-research/ml-depth-pro-2#python)

4. **选定完整人体区域，再定位上身。** 用 0.50 的前景概率阈值生成掩膜，形态学开运算去掉细碎区域，用八连通区域在框的上部计算前景支持度。第二候选支持度达到第一候选的 68% 时进入复核。选中的完整连通区域可立即编码分割结果。深度阶段结合浮点 Z、前景概率和距离变换选上身锚点。上身不合格只影响深度，内部保留概率图和完整连通区域即可继续取样。

5. **检查邻域并输出。** 以该位置为锚点，取半径 3–12 像素的邻域。只使用同一人体连通区域内、概率至少 0.66、深度有限且大于零的像素。有效像素少于邻域的 62%，或深度的 P90−P10 超过 `max(0.38 米, 0.11 × 中位数)` 时进入复核。通过后返回中位数。彩色深度图用于人工预览，接口读的是原始浮点深度。上述阈值来自现有试验代码，须随 `PipelineVersion` 固定和追踪。

试验代码以框内 4%–55% 的纵向范围选主连通区域，再结合选中区域的上部范围决定取样带。局部邻域半径随锚点到人体轮廓的距离变化。建议记录候选支持度比、有效像素数和邻域深度离散度，便于定位复核原因。

这套取样方法跟着人体形状走，能减少框中心落在讲台、遮挡物或背景时的误采。两人轮廓粘连、教师框识别错误或上身严重遮挡时，分割仍可能给出看似连续的区域，须用专项样本测量错报率。

# 四、部署与并发策略

## 4.1 进程职责与 GPU 分配

分割和深度取样共用 `[TeacherDepth].Enabled`。为 `true` 时由 **VBAS 在项目启动时拉起一个增强模型子进程**，随 VBAS 退出和回收，异常时由 VBAS 重新拉起。为 `false` 或缺省时，跳过读取增强清单、创建 IPC 和启动子进程，基础检测照常启动。`ReturnTeacherDepth` 只控制单次请求是否要求增强，子进程生命周期由部署开关和 VBAS 监督逻辑管理。对外端口由 VBAS 提供，父子进程通过继承的 Unix `socketpair` 通信。`[TeacherDepth].Device` 省略或为空时，子进程复用根配置 `Device` 为基础检测实际选中的 GPU，继承已经生效的 `CUDA_VISIBLE_DEVICES` 映射。显式填写 GPU UUID 时，只在子进程初始化 CUDA 前覆盖它的可见设备。子进程持有一个 GPU 任务槽，分割和深度引擎各自常驻执行上下文。

| 进程 | 职责 | GPU 与访问范围 |
| --- | --- | --- |
| VBAS | 处理 `/ImageDetect/teacher/v1.0.0` 和 `/ImageDetect/teacher/v1.0.1`。沿用检测、图像解码和准入控制。持有同一批的结果，按批内索引调度增强、保存已取得的掩膜并合并响应。 | 检测卡，沿用 `perf` 已验收的 RTX 3090 或 RTX 4090 检测包。对调用方提供原 HTTP 端口。 |
| 增强模型子进程 | 校验并常驻加载分割、深度两个 TensorRT FP16 engine 及本地 FoV 权重。按单帧执行分割、编码、深度推理和取样，通过 IPC 回传阶段结果。 | 首发验证环境为 RTX 4090。与 VBAS 同机，由项目内部拉起和监督。 |

双卡部署优先将检测和增强分配到不同物理卡，例如同机检测使用 RTX 3090、增强使用 RTX 4090。单 RTX 4090 可以共卡验证，须用实际混合请求验收普通检测 P95、显存峰值及 OOM 恢复后再开放。同机只有 RTX 3090 时，使用已验收的检测包，增强保持关闭。单卡验证和双卡上线均记录实际驱动、GPU UUID、可用显存和运行时。检测包的 Ampere 兼容结论仅覆盖该包，增强工件有独立的支持矩阵。[检测运行文档](../RUNNING.md)

首发分割采用固定单张 `192×192` 的 PP-HumanSegV2-Mobile TensorRT FP16 engine，允许 TensorRT 在部分层使用 FP32。深度采用固定单张 `1920×1080` 的 Depth Pro 2 S TensorRT FP16 混合 engine，首层注意力保留 BF16。两个 engine 的 I/O 均为 FP32。FoV 在同一子进程中加载本地 PyTorch 权重。符合增强输入上限的其他原图尺寸仍可返回掩膜，深度返回 `unsupported_depth_resolution`。按目标运行环境验收 TensorRT、Torch 的同进程依赖和显存。Paddle 包用于导出溯源及精度对照。

VBAS 通过 `subprocess.Popen` 启动子进程并传入配置路径、子进程侧 socket 文件描述符及选卡环境。子进程使用轻量配置读取器，完成选卡、资产校验和各模型预热后回传 `ready`，包含 `protocol_version`、发布版本以及 `segmentation`、`depth`、`focal` 各自的状态和原因。子进程在单阶段资产缺失时仍可提供其余已就绪能力。例如 FoV 不可用但帧有有效 EXIF 焦距，深度仍可运行。VBAS 的基础检测就绪状态沿用检测模型。父进程独立监督子进程退出、启动时限和已接收任务的硬超时，重启后重新校验和预热。

## 4.2 模型目录与发布清单

检测与增强使用独立的发布清单。`EngineRoot` 继续选择检测发布包。增强默认读取项目根目录下的 `model/teacher-depth.manifest.json`，可通过 `[TeacherDepth].Manifest` 指定另一份清单。资产路径相对于所选清单的所在目录。当前工作区与独立部署包的例子如下，发布时依据同一散列分发工件。

| 工件 | 当前工作区位置 | 独立部署清单中的相对路径 |
| --- | --- | --- |
| PP-HumanSegV2-Mobile TensorRT FP16 | `/home/zhangs/workspace/vbas/model/teacher-depth/pilot-20261210-01/segmentation/pp-humansegv2-mobile-192.fp16.engine` | `segmentation/pp-humansegv2-mobile-192.fp16.engine` |
| Depth Pro 2 S TensorRT FP16 混合 | `/home/zhangs/workspace/vbas/model/teacher-depth/pilot-20261210-01/depth/depth-pro-s-1080p.fp16-first-bf16.engine` | `depth/depth-pro-s-1080p.fp16-first-bf16.engine` |
| FoV 权重 | `/home/zhangs/workspace/vbas/model/teacher-depth/pilot-20261210-01/focal/model.pt` | `focal/model.pt` |

```text
/srv/vbas/models/
├── detection/
│   └── ampere-plus-r1/                           # 示例版本目录
│       ├── manifest.json
│       ├── person_count.engine
│       ├── face_count.engine
│       ├── student.engine
│       └── teacher_behavior.engine
└── teacher-depth/
    └── pilot-20261210-01/
        ├── manifest.json
        ├── depth/
        │   └── depth-pro-s-1080p.fp16-first-bf16.engine
        ├── focal/
        │   └── model.pt
        └── segmentation/
            └── pp-humansegv2-mobile-192.fp16.engine
```

增强清单包含 `pipeline_version`、`protocol_version`、`runtime`、`artifacts` 和 `preprocess`。`runtime` 记录目标 GPU/计算能力、驱动兼容范围和锁定的 TensorRT、Torch、CUDA 版本。`artifacts` 按角色 `depth`、`focal`、`segmentation` 登记相对路径、字节数、SHA-256、上游版本、授权或许可记录以及各模型 I/O。默认工作区清单通过 `python -m scripts.teacher_depth_manifest` 生成，登记 `model/teacher-depth/pilot-20261210-01/` 下分组存放的三个工件。分割引擎校验 `image`、`probabilities`，深度引擎校验 `image`、`inverse_depth`，具体契约见第 4.5 节。`preprocess` 标识颜色转换、归一化、坐标和取样规则。父进程通过就绪消息取得已验证的发布版本。资产相对路径须留在清单目录内，资产校验失败时对应阶段为不可用。

发布流程预先构建并分发获准的两个 TensorRT engine。在线子进程从本地只读包加载两个 engine 及焦距回退用的 `focal/model.pt`，断网时也应完成启动。深度主网络已在 engine 中，原始 `S/model.pt` 与 Paddle 源包、ONNX、构建日志和对照引擎一起保留在构建或证据环境。可信焦距可用时跳过 FoV 计算。既无可信焦距、FoV 又不可用的帧按 `focal_unavailable` 降级并保留已完成的分割结果。检测包继续使用现有加载和 `ModelProtection` 规则。升级或回滚通过切换增强清单并重启 VBAS 完成。

## 4.3 完整 `config.toml` 示例

VBAS 和由它拉起的增强子进程读取同一份 `CONFIG_PATH`，示例部署位置为 `/etc/vbas/config.toml`。基础字段沿用 [现有示例](../config.toml.example)。`[TeacherDepth]` 只有一个启停字段，使用默认模型布局和单卡时只填写 `Enabled`。使用外置发布包或独立 GPU 时覆盖注释中的对应值。配置变更通过重启 VBAS 生效。

```toml
IMAGE_ROOT = "/mnt/ias-images"
RESULT_IMAGE_ROOT = "/data/result_images"
SAVE_RESULT_IMAGE = 0
INSTANCE_COUNT = 1
WORKERS_PER_INSTANCE = 1
Device = "cuda:0"
InferenceBackend = "tensorrt"
InferenceHalf = true
EngineRoot = "/srv/vbas/models/detection/ampere-plus-r1"

[VBAS]
InstanceId = "vbas-8981"
BaseUrl = "http://127.0.0.1:8981"
VisionOrchestratorBaseUrl = ""
VbasExposeLegacySyncTasks = false
MaxConcurrentBatches = 1
MaxQueueSize = 128
HeartbeatIntervalSeconds = 5
HeartbeatTimeoutSeconds = 15
RegisterRetryIntervalSeconds = 5
Host = "0.0.0.0"
Port = 8981

[Person_Thresd]
Head = 0.25
Top_Head = 0.1
Hat = 0.1
Headphones = 0.1
Shoulder = 0.1

[Face_Thresd]
face = 0.1

[Student_Thresd]
phone = 0.7
hand = 0.99
sleep = 0.5
stand = 0.99
read = 0.5

[Teacher_Behavior_Thresd]
MergeIoU = 0.8
SubjectClusterIoU = 0.45
ImageSize = 640
sit = 0.4
stand = 0.4
bbwriting = 0.25
teach = 0.25
KeepOnlyMainSubject = true
MainSubjectStrategy = "posture_confidence"
PostureConflictRatio = 0.10
PostureConflictDefault = "stand"
ForcePostureWhenMissing = true

[ModelProtection]
Enabled = false
EncryptedModelRoot = "/workspace/vbas/models-encrypted"
DecryptedTempRoot = "/dev/shm/vbas-models"
KeyFile = "/dev/shm/vbas_model_key"
CleanupAfterLoad = true

[TeacherDepth]
Enabled = false
# Manifest = "/srv/vbas/models/teacher-depth/pilot-20261210-01/manifest.json"
# Device = "GPU-<增强卡UUID>"
```

**基础检测配置字段。** 检测 GPU 的根级配置从 `GPU_ID` 迁移到 `Device`，其余字段按部署环境填写。直接运行 Uvicorn 时通过命令行传入监听地址、端口和 worker 数。[现有配置说明](../RUNNING.md#配置说明)

| 位置 | 字段与用途 |
| --- | --- |
| 根表 | `IMAGE_ROOT` 为相对图片路径的读取根目录。`RESULT_IMAGE_ROOT` 为结果图目录，`SAVE_RESULT_IMAGE` 控制是否保存结果图。`INSTANCE_COUNT`、`WORKERS_PER_INSTANCE` 分别控制现有脚本的实例数和每实例 Uvicorn worker 数。 |
| 根表 | `Device` 选择检测卡，写法为 `"cuda:0"` 这类设备名，也可通过 GPU UUID 绑定固定物理卡。`InferenceBackend` 固定 `tensorrt`，`InferenceHalf` 固定 `true`。`EngineRoot` 选择检测模型包，留空时加载仓库 `model/`。 |
| `[VBAS]` | `InstanceId` 为唯一实例标识，`BaseUrl` 为调度方可访问地址，`VisionOrchestratorBaseUrl` 为注册服务地址，留空时独立运行。`VbasExposeLegacySyncTasks` 控制旧同步路由。 |
| `[VBAS]` | `MaxConcurrentBatches` 控制每个实例运行中的基础检测批次数。`MaxQueueSize` 控制等待批次的上限，默认 `128`，`0` 表示满载时直接返回 HTTP `429`。`HeartbeatIntervalSeconds`、`HeartbeatTimeoutSeconds`、`RegisterRetryIntervalSeconds` 分别控制心跳间隔、租约时间和注册重试间隔。`Host`、`Port` 指定启动监听地址和端口。 |
| `[Person_Thresd]` / `[Face_Thresd]` / `[Student_Thresd]` | `Head`、`Top_Head`、`Hat`、`Headphones`、`Shoulder` 是人数模型各标签阈值。`face` 是人脸阈值。`phone`、`hand`、`sleep`、`stand`、`read` 是学生行为各标签阈值。 |
| `[Teacher_Behavior_Thresd]` | `MergeIoU` 为原行为框合并阈值，`SubjectClusterIoU` 为主体分组 IoU 阈值，`ImageSize` 固定 `640`。`sit`、`stand`、`bbwriting`、`teach` 是教师行为置信度阈值。`KeepOnlyMainSubject` 与 `MainSubjectStrategy` 决定主主体保留策略。`PostureConflictRatio`、`PostureConflictDefault` 决定坐站冲突处理，`ForcePostureWhenMissing` 控制姿态兜底。 |
| `[ModelProtection]` | `Enabled` 控制检测包加密加载，`EncryptedModelRoot` 为密文目录，`DecryptedTempRoot` 为明文临时目录，`KeyFile` 为密钥文件，`CleanupAfterLoad` 控制加载后的清理。 |

选卡在导入 CUDA 运行时前完成。外部未设置 `CUDA_VISIBLE_DEVICES` 时，根级 `Device="cuda:N"` 取序号 `N` 设置单卡映射，GPU UUID 可直接用于映射。外部已绑定单卡时，`Device="cuda:0"` 使用这张卡，其他逻辑序号及与绑定不符的 UUID 返回明确的配置错误。完成单卡映射后，模型内部使用 `cuda:0`。迁移期仅填写旧 `GPU_ID` 时沿用既有选卡行为，同时出现两个字段时以根级 `Device` 为准。

**新增 `[TeacherDepth]` 字段。**

| 字段 | 类型与默认值 | 约束与用途 |
| --- | --- | --- |
| `Enabled` | 布尔，`false` | 分割和深度的唯一部署开关。为 `true` 时启动一个模型子进程。为 `false` 或缺省时，基础检测可以在没有增强工件的环境启动。 |
| `Manifest` | 可选字符串，`model/teacher-depth.manifest.json` | 增强发布清单的路径，支持绝对路径，或相对 VBAS 项目根目录的路径。清单统一登记分割、深度和 FoV 资产及版本。 |
| `Device` | 可选字符串，空 | 省略或为空时复用根级 `Device` 实际绑定的 GPU，沿用父进程已生效的 CUDA 可见设备映射。配置独立增强卡时填 `GPU-…` UUID。子进程使用映射后的 `cuda:0`。 |

**内部默认值。** 以下属于增强链路的时限和资源保护，由 VBAS 与子进程共用的实现定义。首发单帧执行、TensorRT 后端和 EXIF → FoV 策略也由实现固定。

| 范围 | 默认值与作用 |
| --- | --- |
| 整批等待 | `1500 ms` 从进入接口计时，扣除已用检测时间和 `100 ms` 响应合并预留。基础检测照常完成。 |
| 在途数据 | 最多 `2` 个在途增强请求，单批最多 `4` 张增强帧，单帧最多 `2,073,600` 像素，掩膜 Base64 累计最多 `2 MiB`。 |
| 子进程执行 | `1` 个 GPU 执行槽，最多 `1` 张等待帧，排队最多 `100 ms` 且受整批剩余预算约束。 |
| 阶段等待 | 分割 `250 ms`、掩膜编码 `80 ms`、深度及焦距估计 `600 ms`，各阶段受剩余预算约束。 |
| 进程回收 | `15 s` 启动就绪上限，`3 s` 单帧执行槽硬上限，超限由 VBAS 回收并重启子进程。 |

上述内部值用于首版联调。启用时严格校验字段与清单，增强配置异常时标记增强不可用并记录具体错误，基础检测照常启动。项目停止或回滚时，VBAS 先停止派发增强，再等待已接收任务结束或到期，关闭 IPC 并回收子进程。

部署只启动 VBAS。启用增强时保持单 Uvicorn worker，由 VBAS 的启动钩子在同一 Python 环境中拉起 `services.teacher_depth_worker`，并接收就绪消息。基础检测先按自身就绪状态提供服务，增强资产就绪后再发送第二节的开启示例。可在 `nvidia-smi` 的计算进程列表中核对 `vbas-api-<实例ID>` 与 `vbas-teacher-depth-<实例ID>`。

```bash
CONFIG_PATH=/etc/vbas/config.toml CUDA_VISIBLE_DEVICES="$VBAS_DETECTOR_GPU_UUID" \
  /opt/vbas/bin/python -m uvicorn main:app --host 0.0.0.0 --port 8981 --workers 1
```

## 4.4 内部调用、超时和降级

现有教师检测有同步解码和推理循环。实施时把两版共享的阻塞检测逻辑放在原检测准入约束下的有界执行线程中，保持首发单批检测配额和检测结果语义。VBAS 异步读取 IPC 事件，子进程将 IPC 收发与串行模型执行分离，保证排队取消、超时和退出监控独立于 GPU 运算。

1. VBAS 进入 `v1.0.1` 时记录增强的单调时钟起点。请求字段为 `true` 时读取当前增强可用状态。可用时尝试取得独立的在途配额。不可用时记录原因，基础检测结束后填入逐图增强对象。原检测按现有控制器运行。只有取得配额的请求才保留合格帧的解码缓冲区，单批按内部上限保留 `4` 张，单 VBAS 进程保留的这类原图最多约 47.5 MiB。原检测整批结束并释放检测槽后，再按输入顺序逐张调用就绪子进程。实现时补齐取消清理。已开始的同步检测在退出后释放原检测槽，已派发的增强任务按 GPU 完成规则释放执行槽。
2. IPC 每条消息由两个大端无符号 32 位长度、对应长度的 JSON 元数据和可选二进制负载组成。`infer` 消息的元数据包含 `request_id`、从零开始的 `frame_index`、`pipeline_version`、`width`、`height`、原图 `box`（`X/Y/Width/Height`）、`focal_px`（正有限数或 `null`）、`budget_ms` 和剩余 `mask_base64_budget_bytes`。二进制负载为同一方向解码的连续 BGR8，长度精确为 `width×height×3`，上限为单帧像素上限的三倍。元数据上限为 4 KiB。子进程验证长度、坐标、版本与预算后再接收任务。固定 1080p 的原图负载为 6,220,800 字节，单帧只传一次。
3. 取得执行槽后，子进程发送 `accepted`，再依次发送 `segmentation` 和 `depth`。阶段消息均带 `request_id`、`frame_index` 和 `pipeline_version`，结构化 `result` 沿用第二节字段。分割成功时将 Base64 字节作为负载，VBAS 拼入 `MaskPngBase64`。深度阶段直接返回结构化结果，前景概率、内部掩膜及整张 Z 图留在子进程中。VBAS 收到分割事件即保存结果。PNG 编码失败仍可尝试深度，内部掩膜不合格则跳过深度推理并回传对应状态。
4. 整批剩余预算为 `整批预算 - 已用时间 - 响应预留`。子进程从开始读取消息时计时，扣除读取、解析、排队和执行耗时，每阶段使用自身上限与剩余预算的较小值，派发 GPU 前再次检查。VBAS 使用本地绝对截止时间限制整批等待。调用方取消时 VBAS 通知子进程移除尚在排队的任务，已派发 GPU 的执行槽须等该任务完成或子进程退出再释放。父进程从 `accepted` 开始监督硬上限，超过时终止、回收并重启子进程。同次请求只派发一次。
5. VBAS 校验事件顺序、请求 ID、批内索引、发布版本和负载长度。超时、协议错误或子进程断开时保留已收到的合法阶段结果，对未取得的阶段合成 `unavailable`。如果外部请求走 `vision_orchestrator` 或代理，部署时验证新版路由和字段透传，客户端超时按实测检测耗时、增强预算和响应余量设定。

子进程以 `rejected` 消息拒绝未接受的帧任务。格式错误、长度超限或版本不符归为 `enhancement_protocol_error`，队列满或排队到期返回相应排队原因，子进程退出或排空归为 `enhancement_worker_unavailable`。下表适用于开始时增强可用且有唯一有效教师框的帧。先判定输入上限和在途配额，再按实际截止时间和阶段结果判定。

| 场景 | `Reason` | 外部表现 |
| --- | --- | --- |
| 解码像素数超限，或单批增强帧上限已用尽 | `image_size_limit` 或 `frame_limit_exceeded` | 仅超限帧两阶段为 `unavailable`。 |
| VBAS 在途配额或 worker 队列满，或 worker 等待超过队列上限 | `enhancement_busy` 或 `enhancement_queue_timeout` | 未派发阶段为 `unavailable`，已完成结果保留。 |
| 总预算或分割与编码的合计等待预算耗尽 | `enhancement_timeout` | 未收到结果的阶段为 `unavailable`。worker 已明确报告的阶段超时保留其原因。收到分割事件后若先达到独立深度等待上限，深度原因是 `depth_timeout`。 |
| 基础检测或增强推理期间子进程退出、正在重启、IPC 断开，或帧事件协议与发布版本不符 | `enhancement_worker_unavailable` 或 `enhancement_protocol_error` | 保留原检测和已收到的增强结果，缺失的阶段为 `unavailable`。 |
| 编码运行超过时限，或剩余掩膜 Base64 字节不足 | `mask_encoding_timeout` 或 `mask_response_limit` | 仅分割响应为 `unavailable`，有内部有效掩膜时继续深度。 |

按阶段监控解码、检测、进程间传输、排队、分割、编码、深度和取样耗时。计数增强旁路、各状态及原因、在途帧、GPU 槽实际占用、OOM、worker 重启、响应字节和 HTTP P95。日志用请求 ID、批内索引、图像 ID、发布版本和 GPU 关联结果，避免记录图片、掩膜内容及原始 EXIF。

## 4.5 离线模型资产证据

试验机 `zhangs12-192.168.29.12` 已核对下列原始权重和部署包。PP-HumanSegV2-Mobile 的 192×192 Softmax Paddle 包用于导出引擎和离线对照，线上分割使用第四节所列的 TensorRT 工件。

```text
/home/zhangs/workspace/tmp-depth-estimation/checkpoints/
├── S/model.pt                 # Depth Pro 2 S 主权重，97,312,859 字节
├── focal/model.pt             # Apple FoV 权重，93,884,773 字节
└── PP-HumanSegV2-Mobile/
    └── human_pp_humansegv2_mobile_192x192_inference_model_with_softmax/
        ├── deploy.yaml        # 输入变换、模型图及参数文件名
        ├── model.pdmodel      # Paddle 模型图，1,630,783 字节
        └── model.pdiparams    # Paddle 参数，30,116,709 字节
```

Apple 的默认预设使用 URL，在线 FoV 加载器须显式指定清单登记的本地权重。FoV 工件缺失时有可信 EXIF 的帧仍能进行深度推理，其余帧返回 `focal_unavailable`。[Apple 加载器源码](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/src/depth_pro_2/model.py)

**当前试验资产的 SHA-256**。路径相对上面的 `checkpoints` 目录。

```text
23ce46c7b39678e2e9d6983fbcfa2366e0f691ffedc300f6cb3efa082f2fc590  S/model.pt
37fd480f30883879bfed412716fc26e6f5fdd1dbc22fe7a3e37fa659a0a817c4  focal/model.pt
0b34f7701f3ea9c737a264e6b30c1cde3b2117953a15be1daceb4f6d1c51f2b3  PP-HumanSegV2-Mobile/human_pp_humansegv2_mobile_192x192_inference_model_with_softmax/deploy.yaml
881f837d9a3d7b56d64d76690c46ff2a43ddcfd60cd3232d39786f51a25c56ec  PP-HumanSegV2-Mobile/human_pp_humansegv2_mobile_192x192_inference_model_with_softmax/model.pdmodel
8cb0a1b4dc74d1b9f17dc8a418c471ffb75a0101445284477c68f15338621016  PP-HumanSegV2-Mobile/human_pp_humansegv2_mobile_192x192_inference_model_with_softmax/model.pdiparams
```

### TensorRT 引擎验证记录

**PP-HumanSegV2-Mobile。** 现有 Softmax 包经 Paddle2ONNX 1.2.11 导出，修正固定输入下两处自适应平均池化参数后构建为独立 TensorRT engine。FP16 构建允许部分层使用 FP32，关闭 TF32。项目中的 engine 为 17,586,988 字节，已核对与试验工件的 SHA-256 一致。[分割构建记录](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/pp-humansegv2-mobile-192.fp16.build.json) · [对照报告](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/REPORT.md)

**Depth Pro 2 S。** 首发选用已验证的 FP16 混合版，首层注意力保留 BF16。自动 FP16 构建曾出现非有限深度，诊断发现首层缩放后的注意力分数超过 FP16 表示范围。BF16 混合和严格 FP32 保留为离线精度与性能对照。转换产物沿用 Apple 权重许可。[Apple 权重许可](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)

### 已验证的 engine 位置

首发工件的工作区位置在第 4.2 节。以下记录两个首发工件的散列，以及深度对照工件在验证服务器 `zhangs12-192.168.29.12` 上的路径。

- **PP-HumanSegV2-Mobile FP16** `/home/zhangs/workspace/vbas/model/teacher-depth/pilot-20261210-01/segmentation/pp-humansegv2-mobile-192.fp16.engine`

  SHA-256 `05aa392804c938d1631b017c44b9ea357ea9bc3eac29a8141fc0bea8db96eca9`

- **Depth Pro 2 S FP16 混合，首层注意力用 BF16** `/home/zhangs/workspace/vbas/model/teacher-depth/pilot-20261210-01/depth/depth-pro-s-1080p.fp16-first-bf16.engine`

  SHA-256 `1d188763fde8a854fc6f213239f90dd71d3da98c2b2a96e9677af02cedf99a39`

- **BF16 混合** `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-depth-pro-s/depth-pro-s-1080p.bf16-fused.engine`

  SHA-256 `594e94a067fd7f20985b54ec15cfb3adffa7f200e414949ec0f257eb980c2c30`

- **严格 FP32** `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-depth-pro-s/depth-pro-s-1080p.fp32.engine`

  SHA-256 `a9ccf49d14e54c19a6d46a829d33a9eb53f51ed97705435dcadcd83d9738de72`

### TensorRT I/O 与光轴换算

两个首发 engine 均在 RTX 4090 上核验，GPU 计算能力 8.9，TensorRT 10.13.3.9。

| 模型 | 输入 | 输出 |
| --- | --- | --- |
| PP-HumanSegV2-Mobile | `image` FP32 `[1,3,192,192]`，RGB `value / 127.5 − 1` | `probabilities` FP32 `[1,2,192,192]`，索引 `1` 已是人体前景概率 |
| Depth Pro 2 S | `image` FP32 `[1,3,1080,1920]`，RGB ImageNet 归一化 | `inverse_depth` FP32 `[1,1,1080,1920]`，与原图对齐 |

子进程用 FP32 计算 `Z = fx / (1920 × d)`，其中 `d` 为归一化逆深度，`fx` 为第三节定义的焦距。两个 engine 分别持有执行上下文，按单帧串行执行。分割适配器复用输出缓冲区，下一次推理前须消费当前概率图。变更 GPU、运行时或固定输入规格后重新验收。[分割适配器](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/trt_pp_runtime.py) · [深度适配器](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-depth-pro-s/trt_depth_runtime.py)

本机联合冒烟在同一验证进程内加载上述两个工作区 engine 和 FoV 权重，对 `image1/00000001-ddna.jpg` 顺序完成分割、深度与取样，输出有效 `DepthZM=14.2025`。这项验证覆盖模型同进程加载和单帧计算，VBAS 子进程的 IPC、连续运行和接口端到端延迟按第六节验收。

# 五、现有验证与性能

| 验证集 | 处理量 | `ok` | `no_box` | `needs_review` |
| --- | ---: | ---: | ---: | ---: |
| `teacher_test_img` 课堂图片 | 1,577 | 1,568 | 2 | 7 |
| 3 段课堂视频，按 1 帧/秒抽帧 | 8,946 | 8,188 | 681 | 77 |

图片集的 7 张待复核包括 5 张上身掩膜不足，1 张有竞争人体区域，1 张局部深度不连续。视频的待复核包含 63 帧人工标记的教师身份不确定样本。两组数字分别描述原流程的出值情况，米制误差和自动复核能力需用独立验收样本评估。

| 项目 | RTX 4090 实测口径 |
| --- | --- |
| PP-HumanSegV2-Mobile 单图 | TensorRT FP16 前向 P50/P95 为 `0.808/0.856 ms`。同口径的原生 Paddle FP32 为 `6.025/6.559 ms`。另一次 Paddle 离线验证的 JPEG 至映射掩膜为 P50 `16.55 ms`、P95 `18.16 ms`。 |
| Depth Pro 2 S | 1920×1080、BF16 autocast、FP32 深度头，batch 4 的预热后中位每图摊销约 33.92 ms。 |
| 加入现有检测接口后的延迟 | 立项压测时分别测量关闭与开启的端到端 P50/P95，以及并发下的吞吐、超时比例和峰值显存。 |

分割 TensorRT 使用已在 GPU 的 12 张真实 ROI，预热 20 次后对 96 次前向同步计时。32 张真实教室图中有 30 张具备教师框，分割 engine 的框内阈值掩膜相对 Paddle FP32 的 IoU 为 `99.96323%`。固定深度图和焦距后，23 个有效样本中有 22 个采样点一致。这些数值衡量模型转换与单阶段性能。接口压测还需计入检测、传输、排队及资源争用。[分割对照报告](/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/REPORT.md:7)

## TensorRT 实测结果

| 后端 | P50 | P95 | 整图 Z 相对误差 P95 | 教师 Z 绝对误差 P95 | 引擎执行上下文显存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch BF16 autocast | 24.06 ms | 24.20 ms | 仅计时 | 仅计时 | — |
| PyTorch 严格 FP32 | 83.43 ms | 83.63 ms | 精度参考 | 精度参考 | — |
| TensorRT FP16 混合，首层注意力用 BF16 | 14.60 ms | 14.65 ms | 0.694% | 3.53 cm | 606 MiB |
| TensorRT BF16 混合 | 17.27 ms | 17.53 ms | 2.038% | 18.06 cm | 566 MiB |
| TensorRT 严格 FP32 | 102.56 ms | 102.64 ms | 0.014% | 0.10 cm | 3,471 MiB |

精度评估使用 32 张真实 1920×1080 教室图。沿用每张图的焦距、教师框和人体掩膜，三份引擎均保留了 PyTorch FP32 参考的 23 张有效深度、2 张无框和 7 张待复核。教师深度误差统计使用其中 23 张有效图，反映引擎相对参考模型的转换误差。绝对测距精度仍以现场参考深度验收。

延迟在同一张 RTX 4090 上实测。12 张真实输入提前放入 GPU，预热 10 次并记录 48 次单张 CUDA 事件耗时。计时覆盖深度主网络。图像解码、FoV 推理、人体分割、数据传输和 HTTP 响应的开销由接口压测另行统计。首层注意力受保护的 FP16 混合版较现有 PyTorch BF16 主网络约快 1.65 倍。

# 六、验收与评审决策

真机验收用 `tests/teacher_test_img` 的真实图片请求 VBAS。启用增强后，按 `INSTANCE_COUNT=1/2/4/8` 与客户端并发 `4/8/16/32/64` 运行 20 个组合。每组记录基础准入状态、两个增强状态、HTTP 延迟与 GPU 进程，在停服后复核 PID、端口和显存。[真机验收报告](../openspec/changes/2026-12-11-add-teacher-depth-api-v1-0-1/validation/report.md) · [GPU1 队列容量复测](../openspec/changes/2026-12-11-add-teacher-depth-api-v1-0-1/validation/gpu1-queue-sweep.md)

## 契约与故障注入

先用固定检测结果和可注入故障的增强 worker 验证 HTTP 与 OpenAPI。再用真实模型在候选部署环境执行相同的关键用例。比较同一批基础检测字段时使用固定时钟或单独比较动态计时字段的类型和统计口径。

| 场景 | 验收结果 |
| --- | --- |
| 基线 `v1.0.0`，新版省略开关或传 `false` | 旧字段、五类检测项及省略语义与基线一致，增强调用计数为零。OpenAPI 只在新版声明新增字段。 |
| 部署开关关闭或缺省，且增强清单与模型文件不存在 | 基础检测可启动，子进程、IPC 和增强模型加载计数均为零。`ReturnTeacherDepth=true` 且基础检测成功时返回 HTTP `200`、原检测结果和逐图的 `unavailable / enhancement_disabled`。覆盖有框和无框图像，增强调度数为零。 |
| 部署已开启，增强配置或清单无效；子进程尚未就绪、已退出或正在重启 | `ReturnTeacherDepth=true` 仍运行基础检测。检测成功时 HTTP `200`，两个增强对象分别标明 `unavailable`，依据实际情况给出 `enhancement_config_invalid` 或 `enhancement_worker_unavailable`。省略或传 `false` 继续省略增强对象。子进程重新握手后，新请求恢复增强。 |
| `true`，单帧、混合批及重复 `ImageId` | 结果按输入顺序，同一个 ID 的两张图仍用各自的框和掩膜。两个增强对象同时出现。其中无框与歧义帧按第二节返回，原 `ResultList` 保持一致。 |
| 非法开关、检测满载或排空、批内有坏图、空批 | 依次验证 `422`、基线 `429/503`、整批 `500`、HTTP `200` 配业务 `500` 与空 `DataList`。整批解码或检测异常时增强派发数为零。 |
| 分割缺件、失败或超时 | 两阶段按原因降级，深度调度数为零。有效掩膜但上身质量不足只降级深度。 |
| 720p 输入、深度资产校验失败、无有效焦距或深度超时 | 只降级深度，有效掩膜保留。分别用可信 EXIF、缺失 EXIF 和 FoV 工件缺失验证 `FocalSource` 与对应原因。 |
| PNG 编码失败或超时、掩膜字节超限 | 仅分割响应降级。有效内部掩膜仍用于深度，序列化后的掩膜 Base64 总量不超过配置上限。 |
| 配额耗尽、队列满、总预算到期、内部版本不符 | 原检测结果保留，逐图原因符合第四节。 |
| 调用方在检测、worker 排队或深度计算期间取消请求 | 检测和增强配额可回收，已取消的排队任务被移除，已派发 GPU 的执行槽持续占用到任务完成或进程退出，后续普通检测及增强请求能恢复。 |
| 子进程在分割事件前后分别退出、深度任务卡死 | 前者两阶段降级，后者保留已收到的掩膜。卡死后 VBAS 在硬上限触发回收及重启，重新预热后可再次受理增强。旧接口持续按检测自身状态服务。 |

## 设备迁移与模型复用

先用不加载 CUDA 的测试验证配置解析和环境变量，再用目标机器或容器做选卡与模型复用冒烟。启动时在导入 CUDA 前完成设备选择，联调时记录父子进程各自的实际 GPU UUID 和模型加载次数。

| 测试项 | 验收结果 |
| --- | --- |
| 根级 `Device="cuda:0"` 或 `"cuda:1"`，外部未预绑定 | 分别解析为 `CUDA_VISIBLE_DEVICES="0"` 或 `"1"`。进程内只见一张卡，运行时设备均为 `cuda:0`。GPU UUID 选卡也保持可用。 |
| 外部已绑定单张非零号 GPU，根级 `Device="cuda:0"` | 分别通过外部序号和 UUID 绑定，以实际 GPU UUID 验证选卡。单卡映射下的 `cuda:1`、冲突 UUID、空或多卡可见映射、将 `cuda:0` 直接作为可见设备列表，以及 `Device="cpu"` 等非法输入给出明确启动错误。 |
| 旧 `GPU_ID` 配置及新旧字段并存 | 分别验证旧序号和旧 UUID。新旧字段并存时，根级 `Device` 生效。显式的根级 `Device` 校验失败时返回配置错误，避免配置错误被旧字段掩盖。 |
| Docker 双实例和压测配置生成 | 验证基础检测实例分别绑定预期的物理 GPU，即使两个进程内部都使用 `cuda:0`。压测配置同时存在根级 `Device` 和 `[TeacherDepth].Device` 时，选卡改写只作用于指定配置段。 |
| 增强 `Device` 省略、留空和显式覆盖 | 省略或留空时父子进程实际 GPU UUID 相同。指定独立增强卡时，父子进程仍各自使用逻辑 `cuda:0`，实际 UUID 各自符合预期，子进程重启后基础检测仍使用原卡。增强卡不受支持或容器未开放该卡时，基础检测照常运行，增强字段逐图说明不可用。 |
| 关闭增强，以及两版接口混合连续调用 | 关闭时子进程和增强模型加载计数为零。开启后父进程只加载一次基础检测引擎，`v1.0.0` 与 `v1.0.1` 共享常驻检测实例，`v1.0.1` 每张图只检测一次。子进程只加载自身的增强资产，每个进程生命周期加载一次，连续请求不触发重新加载。 |

## 现场精度与容量

- **掩膜和取样。** 解码 PNG，验证像素仅含 `0/255`、尺寸与 `MaskBox` 一致，并在原图按坐标叠加。覆盖 EXIF 旋转、`Points`、边界裁剪、讲台遮挡、正侧身、多人重叠和教师离画。人工标注主主体身份及框内可见人体轮廓，分别报告掩膜可用率、有效样本的掩膜 IoU 和错人 `ok` 比例。
- **现场参考深度。** 在目标机位采集近、中、远距离及画面中央、边缘的参考样本，记录镜头、分辨率、变焦、焦距来源和遮挡。参考值使用独立测得的相机坐标系光轴 Z，人体样本对应返回锚点附近的上身表面。对正确选中主体的有效样本统计 `abs(DepthZM - 参考 Z)` 的 P50/P95。有效出值率的分母包含全部教师确实在场的试验帧，无框、拒绝和不可用均计入。另统计教师缺席及多人场景的错误 `ok`。
- **端到端容量。** 用同一批图片和负载先压测 `v1.0.0`，再测新版关闭、开启和混合流量。覆盖单图、4 帧批次和超限批，分别在计划上线的双卡或共卡配置记录 P50/P95、吞吐、逐图超时及降级率、GPU 峰值显存、队列水位和响应字节。按目标机位数及抽帧频率持续运行并注入 worker 重启和过载，验证检测准入与 GPU 槽能恢复。联调起点可用目标负载持续 30 分钟，混合流量下普通检测 P95 增幅不超过基线的 10%。实际放行指标由上线方根据容量评估确认。
- **发布包。** 在空下载缓存、禁止外网、只读挂载和目标运行时上冷启动，验证两个 FP16 engine 和 FoV 权重可由同一个 VBAS 子进程加载、预热及连续执行。核对清单散列、输入输出名称、形状和 FP32 类型。记录软件版本、GPU UUID 和显存，复测形状、散列、GPU 或 TensorRT 不匹配时的阶段就绪与降级。

## 放行与回滚

实施方提交契约回归、故障注入、离线冷启动及容量结果。使用方在试点前确认现场 P50/P95 深度误差上限、有效出值率下限、错人率上限及增强请求 P95 预算，按机位和焦距来源复核。现有离线数字用于对照引擎转换和阶段耗时。发布时同时检查权重和运行时授权、资产清单、目标环境和调用方路径。先在隔离实例开放，再按调用方灰度。

出现演进问题时，调用方可以直接使用 `v1.0.0` 或关闭请求开关。运维关闭 `[TeacherDepth].Enabled` 并重启 VBAS 后，基础检测继续服务。仍显式要求增强的请求在检测成功时逐图返回 `enhancement_disabled`。需要回滚模型时切回上一个验收通过的增强清单并重启 VBAS，子进程就绪后恢复增强。

PaddleSeg 源码采用 Apache 2.0。公开模型表提供了本次使用的 Softmax 推理包，商业部署前需明确该权重的适用授权范围。 [PaddleSeg 源码许可](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.10/LICENSE) · [官方模型表](https://github.com/PaddlePaddle/PaddleSeg/blob/release/2.10/contrib/PP-HumanSeg/README_cn.md#42-通用人像分割模型)

# 七、现有实现与证据

下列脚本和验证产物位于 `zhangs12-192.168.29.12`，用于核对当前实现。

- `/home/zhangs/workspace/tmp-depth-estimation/scripts/run_video_teacher_masks.py` 和 `/home/zhangs/workspace/tmp-depth-estimation/scripts/benchmark_pp_humansegv2_mobile.py` 分别包含 ROI 的分割和原生 CUDA 测速流程。

- `/home/zhangs/workspace/tmp-depth-estimation/scripts/run_depth.py` 和 `/home/zhangs/workspace/tmp-depth-estimation/scripts/run_video_teacher_depth.py` 包含独立图像批处理、深度推理和逐帧结果输出。

- `/home/zhangs/workspace/tmp-depth-estimation/scripts/pp_teacher_depth_outputs.py` 包含选取人体连通区域、邻域中位数及拒绝规则。

- `/home/zhangs/workspace/tmp-depth-estimation/results/S-teacher-box-pp-humanseg/summary.json` 与 `/home/zhangs/workspace/tmp-depth-estimation/results/video-teacher/validation.json` 记录样本状态计数。

- `/home/zhangs/workspace/tmp-depth-estimation/results/PP-HumanSegV2-Mobile/paddle-3.3/benchmark.json` 与 `/home/zhangs/workspace/tmp-depth-estimation/logs/summary-S.json` 记录两种推理的性能口径。

- `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-depth-pro-s/REPORT.md` 和 `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-depth-pro-s/validation/summary.json` 保存 TensorRT 执行配置、逐图对照汇总和推荐 engine 工件。

- `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/REPORT.md` 和 `/home/zhangs/workspace/tmp-depth-estimation/tensorrt-pp-humanseg/validation/summary.json` 保存分割 TensorRT 工件的构建、逐图精度对照和性能记录。
