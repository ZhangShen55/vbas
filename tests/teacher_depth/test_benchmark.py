import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from scripts.benchmark import teacher_depth as benchmark


def empty_gpus():
    return {"devices": [], "processes": []}


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    @patch.object(benchmark, "gpu_snapshot", empty_gpus)
    async def test_four_clients_rotate_through_eight_instances_without_retry(self):
        servers = [SimpleNamespace(url=f"http://localhost:{18000 + i}", instance=str(i)) for i in range(8)]
        calls = []

        async def respond(request):
            calls.append((request.url.port, request.content))
            await asyncio.sleep(.002)
            return httpx.Response(429, json={"detail": "busy"})

        payloads = [(str(i), str(i).encode(), b"") for i in range(16)]
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with tempfile.TemporaryDirectory() as directory:
                summary = await benchmark.measure(client, Path(directory) / "i8c4", servers, payloads, 4)
        self.assertEqual(summary["status"], "measured")
        self.assertEqual(summary["inflight_peak"], 4)
        self.assertEqual(dict(summary["http"]), {"429": 16})
        self.assertEqual(set(summary["instances"].values()), {2})
        self.assertEqual(sorted(calls), sorted((18000 + i % 8, str(i).encode()) for i in range(16)))

    @patch.object(benchmark, "gpu_snapshot", empty_gpus)
    async def test_partial_startup_cleans_only_owned_process(self):
        command = [sys.executable, "-c", "import time; time.sleep(20)"]
        # 第二个实例启动失败时，只应回收处于本轮独立进程组的实例。
        with subprocess.Popen(command, start_new_session=True) as owned, subprocess.Popen(command) as unrelated:
            server = benchmark.Server("owned", benchmark.free_port(), None, None, owned,
                                      benchmark.process_identity(owned.pid))
            try:
                with tempfile.TemporaryDirectory() as temp:
                    directory = Path(temp) / "partial"
                    with (
                        patch.object(benchmark, "launch_server", side_effect=[server, RuntimeError("bad config")]),
                        patch.object(benchmark, "await_server", new_callable=AsyncMock),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "bad config"):
                            async with benchmark.deployment(None, None, directory, 2, b""):
                                self.fail("partial deployment must fail")
                    self.assertIn('"pass": true', (directory / "cleanup.json").read_text())
                self.assertIsNotNone(owned.poll())
                self.assertIsNone(unrelated.poll())
            finally:
                unrelated.terminate()
