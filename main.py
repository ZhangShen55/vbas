from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from api.stu_tea_behavior import build_behavior_router
from api.worker_ops import build_worker_ops_router
from core.settings import CONFIG_PATH, DEFAULT_MAX_QUEUE_SIZE, settings
from core.teacher_depth_config import load_teacher_depth_config
from services.registration import VbasRegistrationClient
from services.teacher_depth_supervisor import TeacherDepthSupervisor
from services.worker_state import BatchAdmissionController
import logging
import asyncio
import uvloop

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

worker_controller = BatchAdmissionController(
    instance_id=str(getattr(settings, "InstanceId", "vbas-8981")),
    base_url=str(getattr(settings, "BaseUrl", "http://127.0.0.1:8981")),
    max_concurrent_batches=int(getattr(settings, "MaxConcurrentBatches", 1)),
    max_queue_size=int(getattr(settings, "MaxQueueSize", DEFAULT_MAX_QUEUE_SIZE)),
)
registration_client = VbasRegistrationClient(worker_controller)

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


@asynccontextmanager
async def lifespan(app):
    # HTTP 服务管理增强子进程，基础检测可先于增强就绪。
    status = worker_controller.snapshot()
    logger.info(
        "VBAS 启动 instance_id=%s base_url=%s max_concurrent_batches=%s max_queue_size=%s",
        status["instance_id"],
        status["base_url"],
        status["max_concurrent_batches"],
        status["max_queue_size"],
    )
    supervisor = TeacherDepthSupervisor(
        load_teacher_depth_config(CONFIG_PATH), CONFIG_PATH,
        worker_count=int(getattr(settings, "WORKERS_PER_INSTANCE", 1)),
    )
    app.state.teacher_depth = supervisor
    registration_client.start_background()
    supervisor.start()
    try:
        yield
    finally:
        worker_controller.set_draining()
        await asyncio.gather(supervisor.stop(), registration_client.stop_background())


app = FastAPI(title="VBAS视觉推理服务", version="6.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    # 记录验证错误的详细信息
    logger.error("请求参数校验失败 path=%s errors=%s", request.url.path, exc.errors())
    # 返回标准的 422 错误响应
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()}
    )

app.include_router(build_behavior_router(worker_controller))
app.include_router(build_worker_ops_router(worker_controller))

if bool(getattr(settings, "VbasExposeLegacySyncTasks", False)):
    from api.tasks import router as tasks_router

    app.include_router(tasks_router)

