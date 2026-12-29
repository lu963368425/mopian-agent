from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from app.composition import Studio
from app.domain.session.chat import Direction


def conversation(studio: Studio, thread: str):
    rows = studio.chat.log.read(thread)
    if not rows:
        raise HTTPException(404, "没有找到对话。")
    latest = None
    for turn in rows:
        direction = Direction.model_validate_json(turn.pop("direction"))
        if turn.pop("has_preview", False):
            turn["preview_url"] = f"/api/threads/{thread}/turns/{turn['seq']}/preview"
        if turn["job"] and turn["job"]["state"] == "done":
            latest = turn["job"]["id"]
        if direction.action == "show" and latest:
            turn["reference"] = {"id": latest, "kind": direction.target}
    return {"id": thread, "turns": rows}


def asset(studio: Studio, scope, key, name):
    item = studio.store.asset(scope, key, name)
    if item is None:
        raise HTTPException(404, "图片已丢失，请重新生成。")
    if isinstance(item, bytes):
        return Response(
            item,
            media_type="image/png" if name.endswith(".png") else "image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )
    return FileResponse(item)
