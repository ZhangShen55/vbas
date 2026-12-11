# TensorRT 模型目录

`model/` 根目录存放同一发布包里的 `person_count.engine`、`face_count.engine`、`student.engine`、`teacher_behavior.engine` 和 `manifest.json`。RTX 3090 和 RTX 4090 共用这套 `AMPERE_PLUS` Engine。模型文件通过私有发布包分发，启动时直接加载已有文件。需要使用指定模型包时，将 `EngineRoot` 设置为它的目录。

manifest schema_version=1，release_id标识整套资产，environment记录构建环境，models按四模型名称包含file、engine_sha256、source_sha256、onnx_sha256、shape、names、precision、tf32_enabled和io_tensors。具体校验见core/engine_artifacts.py。静态校验只证明结构/完整性，真实TensorRT、FP16与环境兼容需指定GPU加载验证。

本轮只进行项目迁移及服务器验证，不涉及Docker或线上部署。源PT权重、历史Engine和回退环境保留在私有构建/备份区。

## 教师检测 v1.0.1 增强包

默认从 `model/teacher-depth.manifest.json` 加载，独立校验下列工件。

| 角色 | 相对 `model/` 的路径 |
| --- | --- |
| 人体分割 | `teacher-depth/pilot-20261210-01/segmentation/pp-humansegv2-mobile-192.fp16.engine` |
| 深度 | `teacher-depth/pilot-20261210-01/depth/depth-pro-s-1080p.fp16-first-bf16.engine` |
| FoV 焦距回退 | `teacher-depth/pilot-20261210-01/focal/model.pt` |

在项目根目录执行 `python -m scripts.teacher_depth_manifest` 核对试点工件散列并生成清单。新包可以通过 `[TeacherDepth].Manifest` 独立配置。
