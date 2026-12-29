from typing import Annotated

from fastapi import Depends, Form, Request

from app.composition import Studio
from app.domain.design.models import StudioError

from .schemas import Selection


async def get_studio(request: Request) -> Studio:
    return request.app.state.studio


StudioDep = Annotated[Studio, Depends(get_studio)]


def route_for(*allowed):
    fields = set(Selection.model_fields)
    legacy = {"model_id", "search"}
    accepted = fields | legacy | set(allowed)

    async def resolve(
        request: Request,
        studio: StudioDep,
        chat_model_id: Annotated[str, Form(max_length=48)] = "",
        image_model_id: Annotated[str, Form(max_length=48)] = "",
        search_mode: Annotated[str, Form(max_length=48)] = "",
        model_id: Annotated[str, Form(max_length=48, deprecated=True)] = "",
        search: Annotated[bool, Form(deprecated=True)] = True,
    ):
        form = await request.form()
        if set(form) - accepted or any(len(form.getlist(k)) != 1 for k in form):
            raise StudioError("请求包含不支持或重复的字段，请刷新页面后重试。")
        if not fields.intersection(form):
            return studio.registry.resolve(model_id), search
        if not fields.issubset(form) or legacy.intersection(form):
            raise StudioError("请同时选择对话模型、生图模型和检索模式，不能混用旧版参数。")
        return studio.registry.combine(
            chat_model_id, image_model_id, search_mode
        ), search_mode != "off"

    return resolve
