import asyncio
import unittest

from services.worker_state import BatchAdmissionController, BatchRejectedError


class WorkerQueueTests(unittest.IsolatedAsyncioTestCase):
    def controller(self, size, concurrency=1):
        return BatchAdmissionController("queue-test", "http://localhost", concurrency, size)

    @staticmethod
    def admit(controller, task_id):
        return controller.admit(task_id, "batch", "teacher", 1)

    async def reject(self, controller, expected_status, expected_message):
        with self.assertRaises(BatchRejectedError) as caught:
            async with self.admit(controller, "rejected"):
                self.fail("请求应在准入阶段被拒绝")
        self.assertEqual(caught.exception.status_code, expected_status)
        self.assertIn(expected_message, str(caught.exception))

    async def launch(self, controller, task_id, started, gate=None):
        async def run():
            async with self.admit(controller, task_id):
                started.append(task_id)
                if gate is not None:
                    await gate.wait()

        task = asyncio.create_task(run())
        self.addAsyncCleanup(self.cancel_task, task)
        await asyncio.sleep(0)
        return task

    @staticmethod
    async def cancel_task(task):
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def test_zero_size_preserves_429_when_busy(self):
        controller = self.controller(0)

        async with self.admit(controller, "running"):
            await self.reject(controller, 429, "当前满载")
            self.assertEqual(controller.snapshot()["queued_batches"], 0)

        self.assertEqual(controller.snapshot()["available_slots"], 1)

    async def test_bounded_fifo_transfers_slot_before_accepting_new_work(self):
        controller = self.controller(2)
        started = []
        head_gate = asyncio.Event()

        async with self.admit(controller, "running"):
            head = await self.launch(controller, "head", started, head_gate)
            tail = await self.launch(controller, "tail", started)
            self.assertEqual(controller.snapshot()["queued_batches"], 2)
            await self.reject(controller, 503, "本地队列已满")

        # 交接发生在队首协程恢复前，后来者仍需进入队尾。
        self.assertEqual(controller.snapshot()["available_slots"], 0)
        newer = await self.launch(controller, "newer", started)
        self.assertEqual(started, ["head"])
        self.assertEqual(controller.snapshot()["queued_batches"], 2)
        head_gate.set()
        await asyncio.wait_for(asyncio.gather(head, tail, newer), timeout=2)
        self.assertEqual(started, ["head", "tail", "newer"])
        self.assertEqual(controller.snapshot()["success_count"], 4)
        self.assertEqual(controller.snapshot()["available_slots"], 1)

    async def test_cancellation_while_waiting_reclaims_queue_capacity(self):
        controller = self.controller(1)
        started = []

        async with self.admit(controller, "running"):
            abandoned = await self.launch(controller, "abandoned", started)
            abandoned.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await abandoned
            self.assertEqual(controller.snapshot()["queued_batches"], 0)
            replacement = await self.launch(controller, "replacement", started)
            self.assertEqual(controller.snapshot()["queued_batches"], 1)

        await asyncio.wait_for(replacement, timeout=2)
        self.assertEqual(started, ["replacement"])
        self.assertEqual(controller.snapshot()["available_slots"], 1)

    async def test_cancel_after_slot_transfer_passes_it_to_next_waiter(self):
        controller = self.controller(2)
        started = []

        async with self.admit(controller, "running"):
            head = await self.launch(controller, "head", started)
            tail = await self.launch(controller, "tail", started)

        # 在交接名额之后、队首协程恢复之前取消，验证名额会继续传递。
        head.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await head
        await asyncio.wait_for(tail, timeout=2)
        self.assertEqual(started, ["tail"])
        self.assertEqual(controller.snapshot()["running_batches"], 0)
        self.assertEqual(controller.snapshot()["queued_batches"], 0)

    async def test_draining_rejects_pending_and_new_work_until_reopened(self):
        controller = self.controller(2)
        started = []

        async with self.admit(controller, "running"):
            queued = await self.launch(controller, "queued", started)
            controller.set_draining()
            self.assertEqual(controller.snapshot()["status"], "DRAINING")
            self.assertEqual(controller.snapshot()["queued_batches"], 0)
            with self.assertRaises(BatchRejectedError) as caught:
                await asyncio.wait_for(queued, timeout=2)
            self.assertEqual(caught.exception.status_code, 503)
            self.assertIn("正在排空", str(caught.exception))
            await self.reject(controller, 503, "正在排空")
            self.assertEqual(controller.snapshot()["running_batches"], 1)

        controller.set_up()
        async with self.admit(controller, "reopened"):
            self.assertEqual(controller.snapshot()["running_batches"], 1)
        self.assertEqual(controller.snapshot()["status"], "UP")
        self.assertEqual(started, [])
