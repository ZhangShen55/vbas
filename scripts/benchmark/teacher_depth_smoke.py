"""通过真实 HTTP 校验新版接口兼容性、掩膜与深度结果以及子进程恢复。"""
import asyncio
import base64
from io import BytesIO
import math
import os
import signal
import time

from PIL import Image

from .teacher_depth import (
    DEPTH, HEADERS, OLD_ROUTE, ROUTE, SEGMENTATION, SMOKE_IMAGE, deployment, dump,
    find_gpu_roles, gpu_snapshot, process_identity, request_body, warmup,
)


async def post(client, server, route, payload, status=200):
    reply = await client.post(server.url + route, content=payload, headers=HEADERS)
    assert reply.status_code == status, (reply.status_code, reply.text[:300])
    return reply.json()


def static_results(value):
    if isinstance(value, dict):
        return {key: static_results(item) for key, item in value.items()
                if key not in {DEPTH, SEGMENTATION, "UseTimeMs", "TimeStamp"}}
    if isinstance(value, list):
        return list(map(static_results, value))
    return value


def check_mask(row, focal_source):
    mask, depth = row[SEGMENTATION], row[DEPTH]
    assert mask["Status"] == depth["Status"] == "ok", (mask["Reason"], depth["Reason"])
    assert mask["Reason"] is None and depth["Reason"] is None
    assert math.isfinite(depth["DepthZM"]) and depth["DepthZM"] > 0
    assert depth["SamplePixelCount"] > 0 and depth["FocalSource"] == focal_source and depth["PipelineVersion"]
    box = mask["MaskBox"]
    point = depth["SamplePoint"]
    png = base64.b64decode(mask["MaskPngBase64"], validate=True)
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "L" and image.size == (box["Width"], box["Height"])
        assert set(image.getdata()).issubset({0, 255})
        # 将原图采样坐标转换到裁剪后的掩膜坐标系。
        assert image.getpixel((point["X"] - box["X"], point["Y"] - box["Y"])) == 255
    delta = dict(depth)
    delta["mask_box"] = box
    delta["mask_bytes"] = len(png)
    return delta


def images_for_edges(raw):
    with Image.open(BytesIO(raw)) as image:
        rotated = image.transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[274], exif[41989] = 6, 40
        oriented = BytesIO()
        rotated.save(oriented, "JPEG", exif=exif, quality=95)
        resized = BytesIO()
        image.resize((1280, 720)).save(resized, "JPEG", quality=95)
        oversized = BytesIO()
        image.resize((2048, 1152)).save(oversized, "JPEG", quality=92)
    return oriented.getvalue(), resized.getvalue(), oversized.getvalue()


async def check_http(args, client, output, sample):
    raw = (args.images / SMOKE_IMAGE).read_bytes()
    plain = request_body([(SMOKE_IMAGE, raw)])
    explicit_false = request_body([(SMOKE_IMAGE, raw)], False)
    checks = {}
    async with deployment(args, client, output / "disabled", 1, plain, enabled=False) as (server,):
        old = await post(client, server, OLD_ROUTE, plain)
        for request in (plain, explicit_false):
            new = await post(client, server, ROUTE, request)
            assert static_results(new) == static_results(old)
            assert all(DEPTH not in row and SEGMENTATION not in row for row in new["DataList"])
        disabled = await post(client, server, ROUTE, sample)
        assert static_results(disabled) == static_results(old)
        assert all(disabled["DataList"][0][key]["Reason"] == "enhancement_disabled" for key in (DEPTH, SEGMENTATION))
        for invalid in (b"null", b"1", b'"true"'):
            await post(client, server, ROUTE, plain[:-1] + b',"ReturnTeacherDepth":' + invalid + b"}", 422)
        empty = await post(client, server, ROUTE, b'{"ImageList":[],"ReturnTeacherDepth":true}')
        assert empty["StatusObject"]["StatusCode"] == 500 and not empty["DataList"]
        await post(client, server, ROUTE, request_body([("broken", b"bad data")], True), 500)
        checks["disabled"] = {key: disabled["DataList"][0][key] for key in (DEPTH, SEGMENTATION)}
        checks["old_new_equivalence"] = True
        checks["strict_booleans_empty_and_bad_image"] = True
    async with deployment(args, client, output / "enabled", 1, sample) as (server,):
        enhanced = await post(client, server, ROUTE, sample)
        old = await post(client, server, OLD_ROUTE, plain)
        assert static_results(enhanced) == static_results(old)
        checks["same_card"] = check_mask(enhanced["DataList"][0], "estimated")
        oriented, resized, oversized = images_for_edges(raw)
        batch = request_body([("same", oriented), ("same", resized), ("over", oversized)], True)
        base = await post(client, server, OLD_ROUTE, request_body([("same", oriented), ("same", resized), ("over", oversized)]))
        result = await post(client, server, ROUTE, batch)
        assert static_results(result) == static_results(base)
        assert [row["StatusObject"]["ImageId"] for row in result["DataList"]] == ["same", "same", "over"]
        oriented_row, small, large = result["DataList"]
        checks["exif_orientation_and_duplicate"] = check_mask(oriented_row, "exif")
        assert small[SEGMENTATION]["Status"] == "ok", small[SEGMENTATION]["Reason"]
        assert small[DEPTH]["Reason"] == "unsupported_depth_resolution", small[DEPTH]
        assert all(large[key]["Reason"] == "image_size_limit" for key in (DEPTH, SEGMENTATION)), large[DEPTH]
        checks["non_1080p_and_oversized"] = [small[DEPTH]["Reason"], large[DEPTH]["Reason"]]

        running = await asyncio.to_thread(gpu_snapshot)
        child = next(row for row in find_gpu_roles(server, running) if row.get("ppid") == server.process.pid)
        # 核对进程启动时间，避免 PID 被复用时终止其他进程。
        assert process_identity(child["pid"])["start_ticks"] == child["start_ticks"]
        os.kill(child["pid"], signal.SIGKILL)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            degraded = await post(client, server, ROUTE, sample)
            row = degraded["DataList"][0]
            if row[DEPTH]["Reason"] == "enhancement_worker_unavailable":
                assert static_results(degraded) == static_results(old)
                assert row[SEGMENTATION]["Reason"] == "enhancement_worker_unavailable"
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("No worker-unavailable response observed after child failure")
        await warmup(client, server, sample, seconds=30)
        recovered = await asyncio.to_thread(gpu_snapshot)
        child_after = next(row for row in find_gpu_roles(server, recovered) if row.get("ppid") == server.process.pid)
        assert child_after["pid"] != child["pid"]
        checks["restart"] = {"terminated": child, "recovered": child_after, "base_continued": True}

    if len(args.gpus) > 1:
        async with deployment(args, client, output / "separate", 1, sample, child_override=args.gpus[1]) as (server,):
            checks["separate_cards"] = check_mask((await post(client, server, ROUTE, sample))["DataList"][0], "estimated")
    else:
        checks["separate_cards"] = {"blocked": "At least two eligible cards are required"}
        raise RuntimeError(checks["separate_cards"]["blocked"])
    dump(output / "smoke.json", checks)
    return checks
