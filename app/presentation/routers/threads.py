from typing import Annotated

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import Response

from app.domain.session.chat import ThreadBusy

from ..dependencies import StudioDep
from ..resources import conversation

router = APIRouter()


@router.get("/api/threads")
def threads(studio: StudioDep):
    return studio.chat.log.recent()


@router.get("/api/threads/{thread}")
def thread_detail(studio: StudioDep, thread: str):
    return conversation(studio, thread)


@router.get("/api/threads/{thread}/turns/{seq}/preview")
def attachment(
    studio: StudioDep,
    thread: str,
    seq: Annotated[int, Path(gt=0, le=2**63 - 1)],
    small: bool = False,
):
    data = studio.chat.log.preview(thread, seq, small)
    if data is None:
        raise HTTPException(404, "找不到这条消息的底图预览。")
    return Response(
        data, media_type="image/webp", headers={"Cross-Origin-Resource-Policy": "same-origin"}
    )


@router.delete("/api/threads/{thread}")
def delete_thread(studio: StudioDep, thread: str):
    try:
        removed = studio.chat.delete(thread)
    except ThreadBusy as exc:
        raise HTTPException(409, str(exc)) from None
    if not removed:
        raise HTTPException(404, "没有找到对话。")
    return {"deleted": thread}
