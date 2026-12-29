"""Health probe or complete in-container test, using only the built-in local route."""

import argparse
import json
import time
from io import BytesIO
from zipfile import ZipFile

import httpx


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def health(client):
    queue = client.get("/api/queue").raise_for_status().json()
    require(queue.get("backend") == "redis" and queue.get("connected"), "Redis unavailable")
    require(queue["workers"] >= queue["configured_workers"] > 0, "Waiting for Workers")
    return queue


def bundle(data):
    from PIL import Image

    with ZipFile(BytesIO(data)) as archive:
        require(archive.testzip() is None, "Invalid download")
        plan = json.loads(archive.read("设计方案.json"))
        jpgs = [name for name in archive.namelist() if name.endswith(".jpg")]
        require(len(set(jpgs)) == 4 and len(plan["shots"]) == 4, "Expected 4 shots")
        for name in jpgs:
            with Image.open(BytesIO(archive.read(name))) as image:
                require(image.format == "JPEG" and image.size == (1600, 1600), f"Invalid {name}")
                image.load()
    return jpgs


def exercise(client, kind):
    from scripts.demo_catalog import KINDS, N, encoded, fixture

    for attempt in range(91):
        try:
            status = health(client)
            break
        except (httpx.HTTPError, RuntimeError):
            if attempt == 90:
                raise
            time.sleep(2)
    start = time.monotonic()
    page = client.get("/").raise_for_status()
    require('id="root"' in page.text, "Frontend build missing")
    response = client.post(
        "/api/runs",
        data={
            "message": f"给这款{KINDS[kind]}做一套商品图",
            "chat_model_id": "local",
            "image_model_id": "local",
            "search_mode": "local",
        },
        files={"image": ("probe.png", encoded(fixture(kind, N)), "image/png")},
    ).raise_for_status()
    require(response.status_code == 202, "Expected queued run")
    record = response.json()
    key = record["turns"][0]["run"]["id"]
    turn = record["turns"][0]
    while time.monotonic() - start < 360:
        turn = client.get("/api/threads/" + record["id"]).raise_for_status().json()["turns"][0]
        if turn["run"]["state"] != "running":
            break
        time.sleep(1)
    require(
        turn["run"]["state"] == "done" and turn["job"] and turn["job"]["state"] == "done",
        f"Failed or timed out: {key}",
    )
    require(turn["job"]["id"] == key, "Wrong job")
    events = client.get(f"/api/runs/{key}/events").raise_for_status().text
    require("RUN_FINISHED" in events and "TOOL_CALL_RESULT" in events, "Incomplete SSE history")
    client.get(turn["preview_url"]).raise_for_status()
    files = bundle(client.get(f"/api/jobs/{key}/download").raise_for_status().content)
    samples = (turn["job"]["plan"].get("references") or {}).get("samples", [])
    require(any("演示款" in r["title"] for r in samples), "Sample catalog missing from run")
    libraries = sorted({r["library"] for r in samples if r.get("library")})
    result = {
        "workers": status["workers"],
        "fixture": kind,
        "libraries": libraries,
        "references": len(samples),
        "files": files,
        "seconds": round(time.monotonic() - start, 2),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    require(libraries == ["design", "subject"], "Expected references from both libraries")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--health", action="store_true", help="Only check Redis and Worker heartbeats"
    )
    parser.add_argument("--port", type=int, default=8126)
    parser.add_argument("--kind", choices=("bottle", "speaker", "tote"), default="bottle")
    args = parser.parse_args()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=5 if args.health else 60
    ) as client:
        if args.health:
            health(client)
        else:
            exercise(client, args.kind)
