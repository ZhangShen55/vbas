import asyncio
import time
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from schemas.stu_tea_behavior import (
    StudentBehaviorRequest,
    Stu_Tea_BehaviorResponse,
    TeacherBehaviorRequest,
    TeacherBehaviorResponse,
    TeacherBehaviorEnhancedImageResult,
    TeacherBehaviorEnhancedRequest,
    TeacherBehaviorEnhancedResponse,
    TeacherDepthPayload,
    TeacherSegmentationPayload,
)
from services.student_behavior_service import analyze_student_behavior_parallel
from services.teacher_behavior_service import analyze_teacher_behavior_by_model
from services.teacher_depth_capture import SkippedTeacherFrame, TeacherFrameCapture
from services.teacher_depth_ipc import (
    MASK_LIMIT, REQUEST_LIMIT, REQUEST_TIMEOUT, RESPONSE_RESERVE, unavailable_results,
)
from services.worker_state import BatchAdmissionController, BatchRejectedError
import logging

logger = logging.getLogger(__name__)


async def _wait_for_disconnect(request: Request) -> None:
    # 请求体验证完成后，只等待客户端断开事件。
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _finish_enhancement(base, capture, supervisor, initial_reason):
    # 按基础响应的图像顺序补充增强结果，保留原检测字段和状态。
    reason = initial_reason or supervisor.reason
    pipeline_version = getattr(supervisor, "pipeline_version", None)
    mask_budget = MASK_LIMIT
    request_id = uuid4().hex
    rows = []
    for frame_index, row in enumerate(base.DataList):
        if reason:
            segmentation, depth = unavailable_results(reason, pipeline_version)
        else:
            frame = capture.frames.pop(frame_index)
            if isinstance(frame, SkippedTeacherFrame):
                segmentation, depth = unavailable_results(frame.reason, pipeline_version)
                segmentation["Status"] = depth["Status"] = frame.status
            elif supervisor.reason:
                segmentation, depth = unavailable_results(supervisor.reason, pipeline_version)
            elif time.monotonic() >= capture.deadline:
                segmentation, depth = unavailable_results("enhancement_timeout", pipeline_version)
            else:
                try:
                    segmentation, depth = await supervisor.infer(
                        request_id=request_id,
                        frame_index=frame_index,
                        image=frame.image,
                        box=frame.box,
                        focal_px=frame.focal_px,
                        deadline=capture.deadline,
                        mask_base64_budget_bytes=mask_budget,
                    )
                except Exception:
                    logger.exception("教师增强阶段失败 request_id=%s frame_index=%s", request_id, frame_index)
                    segmentation, depth = unavailable_results("enhancement_worker_unavailable", pipeline_version)

        try:
            segmentation_result = TeacherSegmentationPayload.model_validate(segmentation)
        except ValidationError:
            failed, _ = unavailable_results("enhancement_protocol_error", pipeline_version)
            segmentation_result = TeacherSegmentationPayload.model_validate(failed)
        mask_bytes = len(segmentation_result.MaskPngBase64 or "")
        if mask_bytes > mask_budget:
            failed, _ = unavailable_results("mask_response_limit", pipeline_version)
            segmentation_result = TeacherSegmentationPayload.model_validate(failed)
        else:
            mask_budget -= mask_bytes
        try:
            depth_result = TeacherDepthPayload.model_validate(depth)
        except ValidationError:
            _, failed = unavailable_results("enhancement_protocol_error", pipeline_version)
            depth_result = TeacherDepthPayload.model_validate(failed)

        rows.append(TeacherBehaviorEnhancedImageResult(
            StatusObject=row.StatusObject,
            ResultList=row.ResultList,
            TeacherSegmentationResult=segmentation_result,
            TeacherDepthResult=depth_result,
        ))
    return TeacherBehaviorEnhancedResponse(StatusObject=base.StatusObject, DataList=rows)


def build_behavior_router(controller: Optional[BatchAdmissionController] = None) -> APIRouter:
    router = APIRouter()
    active_enhancements = 0

    @router.post("/ImageDetect/student/v1.0.0", response_model=Stu_Tea_BehaviorResponse)
    async def student_behavior_analysis(request: StudentBehaviorRequest):
        task_id = getattr(request, "task_id", None) or getattr(request, "TaskId", None) or "-"
        batch_id = getattr(request, "batch_id", None) or getattr(request, "BatchId", None) or "-"
        try:
            if controller is None:
                logger.info("收到学生推理批次 task_id=%s batch_id=%s frames=%s", task_id, batch_id, len(request.ImageList))
                return await analyze_student_behavior_parallel(request)
            async with controller.admit(str(task_id), str(batch_id), "student", len(request.ImageList)):
                status = controller.snapshot()
                logger.info(
                    "收到学生推理批次 task_id=%s batch_id=%s frames=%s running_batches=%s queued_batches=%s",
                    task_id,
                    batch_id,
                    len(request.ImageList),
                    status["running_batches"],
                    status["queued_batches"],
                )
                return await analyze_student_behavior_parallel(request)
        except BatchRejectedError as exc:
            status = controller.snapshot() if controller is not None else {}
            logger.warning(
                "拒绝学生推理批次 task_id=%s batch_id=%s running_batches=%s max_concurrent_batches=%s reason=%s",
                task_id,
                batch_id,
                status.get("running_batches"),
                status.get("max_concurrent_batches"),
                exc.message,
            )
            raise HTTPException(status_code=exc.status_code, detail=exc.message)
        except HTTPException:
            raise
        except Exception as e:
            logger.error("学生推理批次失败 task_id=%s batch_id=%s reason=%s", task_id, batch_id, str(e))
            raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")

    async def detect_teacher(request: TeacherBehaviorRequest, capture: TeacherFrameCapture | None = None):
        task_id = getattr(request, "task_id", None) or getattr(request, "TaskId", None) or "-"
        batch_id = getattr(request, "batch_id", None) or getattr(request, "BatchId", None) or "-"
        try:
            if controller is None:
                logger.info("收到教师推理批次 task_id=%s batch_id=%s frames=%s", task_id, batch_id, len(request.ImageList))
                return await analyze_teacher_behavior_by_model(request, capture)
            async with controller.admit(str(task_id), str(batch_id), "teacher", len(request.ImageList)):
                status = controller.snapshot()
                logger.info(
                    "收到教师推理批次 task_id=%s batch_id=%s frames=%s running_batches=%s queued_batches=%s",
                    task_id,
                    batch_id,
                    len(request.ImageList),
                    status["running_batches"],
                    status["queued_batches"],
                )
                return await analyze_teacher_behavior_by_model(request, capture)
        except BatchRejectedError as exc:
            status = controller.snapshot() if controller is not None else {}
            logger.warning(
                "拒绝教师推理批次 task_id=%s batch_id=%s running_batches=%s max_concurrent_batches=%s reason=%s",
                task_id,
                batch_id,
                status.get("running_batches"),
                status.get("max_concurrent_batches"),
                exc.message,
            )
            raise HTTPException(status_code=exc.status_code, detail=exc.message)
        except HTTPException:
            raise
        except Exception as e:
            logger.error("教师推理批次失败 task_id=%s batch_id=%s reason=%s", task_id, batch_id, str(e))
            raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")

    @router.post(
        "/ImageDetect/teacher/v1.0.0",
        response_model=TeacherBehaviorResponse,
        response_model_exclude_none=True,
    )
    async def teacher_behavior_analysis(request: TeacherBehaviorRequest):
        return await detect_teacher(request)

    @router.post(
        "/ImageDetect/teacher/v1.0.1",
        response_model=TeacherBehaviorEnhancedResponse,
        response_model_exclude_none=True,
    )
    async def teacher_behavior_enhancement(request: TeacherBehaviorEnhancedRequest, http_request: Request):
        if not request.ReturnTeacherDepth:
            return await detect_teacher(request)

        deadline = time.monotonic() + REQUEST_TIMEOUT - RESPONSE_RESERVE
        supervisor = getattr(http_request.app.state, "teacher_depth", None)
        reason = supervisor.reason if supervisor is not None else "enhancement_disabled"

        async def run_enhanced():
            nonlocal active_enhancements
            # 增强配额独立于基础排队，只为取得配额的请求保留解码像素。
            reserved = reason is None and active_enhancements < REQUEST_LIMIT
            if reserved:
                active_enhancements += 1
            capture = TeacherFrameCapture(reserved, deadline) if reason is None else None
            try:
                base = await detect_teacher(request, capture)
                return await _finish_enhancement(base, capture, supervisor, reason)
            finally:
                if reserved:
                    active_enhancements -= 1

        work = asyncio.create_task(run_enhanced())
        disconnected = asyncio.create_task(_wait_for_disconnect(http_request))
        try:
            done, _ = await asyncio.wait((work, disconnected), return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return work.result()
            raise HTTPException(status_code=499, detail="客户端已断开")
        finally:
            for task in (work, disconnected):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, disconnected, return_exceptions=True)

    return router


router = build_behavior_router()
student_behavior_analysis = next(
    route.endpoint
    for route in router.routes
    if getattr(route, "path", None) == "/ImageDetect/student/v1.0.0"
)
teacher_behavior_analysis = next(
    route.endpoint
    for route in router.routes
    if getattr(route, "path", None) == "/ImageDetect/teacher/v1.0.0"
)
