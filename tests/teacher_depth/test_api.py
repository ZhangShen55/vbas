import asyncio
import base64
from io import BytesIO
from math import hypot
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
import numpy as np
from PIL import Image

from core.teacher_depth_assets import focal_from_jpeg
from schemas.stu_tea_behavior import ObjectPosition
from services.teacher_depth_ipc import MASK_LIMIT, unavailable_results
from services.worker_state import BatchAdmissionController


V100 = "/ImageDetect/teacher/v1.0.0"
V101 = "/ImageDetect/teacher/v1.0.1"


def jpeg(red=60, *, width=40, height=30, exif=None):
    output = BytesIO()
    Image.new("RGB", (width, height), (red, 0, 0)).save(output, "JPEG", exif=exif or b"")
    return output.getvalue()


def image_item(raw, image_id="image"):
    return {
        "ImageId": image_id,
        "StoragePath": "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii"),
    }


def old_fields(response):
    for status in [response["StatusObject"], *(row["StatusObject"] for row in response["DataList"])]:
        status.pop("UseTimeMs")
        status.pop("TimeStamp")
    for row in response["DataList"]:
        row.pop("TeacherSegmentationResult", None)
        row.pop("TeacherDepthResult", None)
    return response


class Supervisor:
    reason = None
    pipeline_version = "test-version"

    def __init__(self):
        self.calls = []

    async def infer(self, **kwargs):
        self.calls.append(kwargs)
        segmentation, depth = unavailable_results("depth_timeout", self.pipeline_version)
        segmentation.update(Status="ok", Reason=None, MaskBox=kwargs["box"], MaskPngBase64="AAAA")
        return segmentation, depth


class TeacherDepthAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 用测试配置和模型替身覆盖接口逻辑，避免在测试阶段加载真实模型。
        fake = ModuleType("core.settings")
        fake.settings = SimpleNamespace(Teacher_Behavior_Thresd={}, IMAGE_ROOT="/tmp")
        fake.use_half = True
        fake.yolo_teacher_behavior_model = None
        fake.yolo_person_model = None
        fake.yolo_face_model = None
        fake.yolo_student_model = None
        with patch.dict(sys.modules, {"core.settings": fake}):
            from api import stu_tea_behavior
            from services import teacher_behavior_service
        cls.api = stu_tea_behavior
        cls.service = teacher_behavior_service

    def setUp(self):
        self.controller = BatchAdmissionController("test", "http://localhost", 1, 0)
        app = FastAPI()
        app.include_router(self.api.build_behavior_router(self.controller))
        self.supervisor = Supervisor()
        app.state.teacher_depth = self.supervisor
        self.app = app
        self.client = TestClient(app)
        self.raw = jpeg()
        self.item = image_item(self.raw)
        detector = patch.object(
            self.service, "process_teacher_behavior_model_detection_with_details", side_effect=self.detect,
        )
        self.detector = detector.start()
        self.addCleanup(detector.stop)

    def detect(self, image, offset, _size, _thresholds):
        red = int(image[0, 0, 2])
        positions = self.service.empty_teacher_behavior_results()
        if red > 10:
            x, y = offset
            positions["platform_person"] = [ObjectPosition(
                LeftTopX=x + 2, LeftTopY=y + 3, RightBtmX=x + 20, RightBtmY=y + 20, Confidence=0.9,
            )]
            if red > 200:
                positions["platform_person"] *= 2
        return positions, []

    def post(self, endpoint=V101, items=None, **options):
        data = {"ImageList": [self.item] if items is None else items, **options}
        return self.client.post(endpoint, json=data)

    def test_new_off_and_legacy_match_with_separate_openapi_schema(self):
        baseline = old_fields(self.post(V100).json())
        for options in ({}, {"ReturnTeacherDepth": False}):
            response = self.post(**options)
            self.assertEqual(response.status_code, 200, response.text)
            row = response.json()["DataList"][0]
            self.assertNotIn("TeacherDepthResult", row)
            self.assertNotIn("TeacherSegmentationResult", row)
            self.assertNotIn("ObjectPostList", row["ResultList"][1])
            self.assertEqual(len(row["ResultList"]), 5)
            self.assertEqual(old_fields(response.json()), baseline)
        self.assertEqual(self.detector.call_count, 3)
        self.assertFalse(self.supervisor.calls)
        components = self.app.openapi()["components"]["schemas"]
        self.assertNotIn("ReturnTeacherDepth", components["TeacherBehaviorRequest"]["properties"])
        self.assertEqual(components["TeacherBehaviorEnhancedRequest"]["properties"]["ReturnTeacherDepth"]["default"], False)
        self.assertIn("TeacherDepthResult", components["TeacherBehaviorEnhancedImageResult"]["properties"])

    def test_invalid_flag_detection_errors_and_empty_batch(self):
        for value in (None, 1, 0, "true", "false", []):
            response = self.post(ReturnTeacherDepth=value)
            self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.detector.called)
        self.controller.running_batches = 1
        self.assertEqual(self.post(ReturnTeacherDepth=True).status_code, 429)
        self.controller.running_batches = 0
        self.controller.set_draining()
        self.assertEqual(self.post(ReturnTeacherDepth=True).status_code, 503)
        self.controller.set_up()
        self.assertEqual(self.post(items=[self.item, image_item(b"invalid JPEG")], ReturnTeacherDepth=True).status_code, 500)
        response = self.post(items=[], ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["StatusObject"]["StatusCode"], 500)
        self.assertEqual(response.json()["DataList"], [])
        self.assertFalse(self.supervisor.calls)
        self.assertEqual(self.controller.running_batches, 0)

    def test_deployment_reason_overrides_no_box(self):
        items = [self.item, image_item(jpeg(0), "no-box")]
        for reason in ("enhancement_disabled", "enhancement_config_invalid", "enhancement_worker_unavailable"):
            self.supervisor.reason = reason
            response = self.post(items=items, ReturnTeacherDepth=True)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["StatusObject"]["StatusCode"], 0)
            for row in response.json()["DataList"]:
                segmentation = row["TeacherSegmentationResult"]
                depth = row["TeacherDepthResult"]
                self.assertEqual(segmentation["Status"], "unavailable")
                self.assertEqual(segmentation["Reason"], reason)
                self.assertIsNone(segmentation["MaskBox"])
                self.assertEqual(depth["Reason"], reason)
                self.assertIsNone(depth["DepthZM"])
        self.assertFalse(self.supervisor.calls)

    def test_frames_reuse_decode_and_preserve_duplicate_ids_and_partial_results(self):
        exif = Image.Exif()
        exif[41989] = 35
        items = [self.item, image_item(jpeg(70, exif=exif)), image_item(jpeg(0)), image_item(jpeg(240))]
        items[1]["Points"] = [{"X": 5, "Y": 6}, {"X": 39, "Y": 6}, {"X": 39, "Y": 29}, {"X": 5, "Y": 29}]
        with patch.object(cv2, "imdecode", wraps=cv2.imdecode) as decode:
            response = self.post(items=items, ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(decode.call_count, 4)
        self.assertEqual(self.detector.call_count, 4)
        self.assertEqual([call["frame_index"] for call in self.supervisor.calls], [0, 1])
        first, second = self.supervisor.calls
        self.assertEqual(first["request_id"], second["request_id"])
        self.assertIsNone(first["focal_px"])
        self.assertAlmostEqual(second["focal_px"], 35 * hypot(40, 30) / hypot(36, 24))
        self.assertEqual(second["image"].shape, (30, 40, 3))
        self.assertEqual(second["box"], {"X": 7, "Y": 9, "Width": 18, "Height": 17})
        self.assertEqual(first["mask_base64_budget_bytes"], MASK_LIMIT)
        self.assertEqual(second["mask_base64_budget_bytes"], MASK_LIMIT - 4)
        rows = response.json()["DataList"]
        self.assertEqual([row["StatusObject"]["ImageId"] for row in rows], ["image"] * 4)
        self.assertEqual(rows[1]["TeacherSegmentationResult"]["Status"], "ok")
        self.assertIsNone(rows[1]["TeacherSegmentationResult"]["Reason"])
        self.assertEqual(rows[1]["TeacherDepthResult"]["Reason"], "depth_timeout")
        self.assertEqual(rows[2]["TeacherDepthResult"]["Status"], "no_box")
        self.assertEqual(rows[3]["TeacherDepthResult"]["Reason"], "multiple_teacher_boxes")

    def test_frame_count_limit_and_unusable_worker_response(self):
        response = self.post(items=[self.item] * 5, ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["DataList"][-1]["TeacherDepthResult"]["Reason"], "frame_limit_exceeded")
        with patch.object(self.supervisor, "infer", side_effect=ConnectionError("test failure")):
            response = self.post(ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["DataList"][0]["TeacherDepthResult"]["Reason"], "enhancement_worker_unavailable")

    def test_pixel_limit_and_request_deadline_degrade_only_enhancement(self):
        oversized = image_item(jpeg(width=1921, height=1080))
        response = self.post(items=[oversized], ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["DataList"][0]["TeacherDepthResult"]["Reason"], "image_size_limit")
        with patch.object(self.api, "REQUEST_TIMEOUT", 0):
            response = self.post(ReturnTeacherDepth=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["DataList"][0]["TeacherDepthResult"]["Reason"], "enhancement_timeout")
        self.assertFalse(self.supervisor.calls)

    def test_pending_enhancement_requests_leave_detection_admission_available(self):
        async def exercise():
            entered = asyncio.Queue()
            release = asyncio.Event()
            infer = self.supervisor.infer

            async def pending(**kwargs):
                entered.put_nowait(None)
                await release.wait()
                return await infer(**kwargs)

            self.supervisor.infer = pending
            async with AsyncClient(transport=ASGITransport(app=self.app), base_url="http://localhost") as client:
                body = {"ImageList": [self.item], "ReturnTeacherDepth": True}
                tasks = []
                try:
                    for _ in range(2):
                        tasks.append(asyncio.create_task(client.post(V101, json=body)))
                        await asyncio.wait_for(entered.get(), 2)
                    self.assertEqual(self.controller.running_batches, 0)
                    busy = await client.post(V101, json={
                        **body,
                        "ImageList": [
                            self.item, image_item(jpeg(0)), image_item(jpeg(width=1921, height=1080)),
                            image_item(jpeg(width=2, height=2)),
                        ],
                    })
                    self.assertEqual(busy.status_code, 200)
                    reasons = [row["TeacherDepthResult"]["Reason"] for row in busy.json()["DataList"]]
                    self.assertEqual(reasons, [
                        "enhancement_busy", "no_object_type_100", "image_size_limit", "invalid_teacher_box",
                    ])
                    original = await client.post(V100, json={"ImageList": [self.item]})
                    self.assertEqual(original.status_code, 200)
                finally:
                    release.set()
                    await asyncio.gather(*tasks)
            self.assertEqual(len(self.supervisor.calls), 2)

        asyncio.run(exercise())

    def test_exif_rotation_matches_decode_orientation(self):
        exif = Image.Exif()
        exif[274], exif[41989] = 6, 35
        raw = jpeg(exif=exif)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        self.assertEqual((width, height), (30, 40))
        self.assertAlmostEqual(focal_from_jpeg(raw, width, height), 35 * hypot(40, 30) / hypot(36, 24))
        self.assertIsNone(focal_from_jpeg(raw, height, width))

    def test_disconnect_during_detection_holds_admission(self):
        entered, release = threading.Event(), threading.Event()
        detect = self.detector.side_effect

        def block_detection(*args):
            entered.set()
            release.wait(3)
            return detect(*args)

        self.detector.side_effect = block_detection

        async def exercise():
            import json
            body = json.dumps({"ImageList": [self.item], "ReturnTeacherDepth": True}).encode()
            incoming = asyncio.Queue()
            incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
            outgoing = []

            async def send(message):
                outgoing.append(message)

            work = asyncio.create_task(self.app({
                "type": "http", "method": "POST", "path": V101, "root_path": "", "query_string": b"",
                "headers": [(b"content-type", b"application/json")], "scheme": "http",
            }, incoming.get, send))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                await incoming.put({"type": "http.disconnect"})
                await asyncio.sleep(0.02)
                self.assertFalse(work.done())
                self.assertEqual(self.controller.running_batches, 1)
            finally:
                release.set()
                await asyncio.wait_for(work, 3)
            self.assertEqual(self.controller.running_batches, 0)
            self.assertFalse(self.supervisor.calls)

        asyncio.run(exercise())
