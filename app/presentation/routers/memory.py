from fastapi import APIRouter, HTTPException, Request

from app.domain.session.memory import Conflict, ProfileSettings, Vote

from ..dependencies import StudioDep

router = APIRouter()


def memory_action(memory, fn, *args):
    try:
        return fn(*args).model_dump(
            exclude={"feedback": {"__all__": {"subject_key", "quality", "ratio"}}}
        )
    except Conflict as exc:
        raise HTTPException(409, str(exc)) from None
    except memory.unavailable_errors:
        raise HTTPException(503, "暂时无法读写设计记忆，请稍后重试。") from None


@router.get("/api/memory")
def read_memory(studio: StudioDep, request: Request):
    return memory_action(studio.memory, studio.memory.read, request.state.memory_owner)


@router.put("/api/memory")
def save_memory(studio: StudioDep, request: Request, settings: ProfileSettings):
    return memory_action(studio.memory, studio.memory.save, request.state.memory_owner, settings)


@router.post("/api/memory/feedback")
def feedback(studio: StudioDep, request: Request, vote: Vote):
    return memory_action(studio.memory, studio.memory.vote, request.state.memory_owner, vote)


@router.delete("/api/memory")
def forget(studio: StudioDep, request: Request, revision: int):
    return memory_action(studio.memory, studio.memory.forget, request.state.memory_owner, revision)
