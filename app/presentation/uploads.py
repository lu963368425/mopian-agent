from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from app.application.product.original import verify_master
from app.composition import Studio
from app.domain.design.models import MAX_BYTES, StudioError


async def read_photos(
    studio, image, loose, detail, side=None, back=None, *, archived=False, master=None
):
    """每张最多 16 MiB，所有素材合计最多 32 MiB。附图解码后立即限制长边。"""
    if not image and not archived:
        if loose or detail or side or back or master:
            raise StudioError("请先上传商品主图，再添加同款实拍。")
        return None, {}

    def load(data, primary):
        photo = studio.decode_upload(data)
        if not primary:
            photo.thumbnail((1800, 1800))
        return photo

    images = {}
    total = 0
    try:
        for role, file in (
            ("image", image),
            ("master", master),
            ("loose", loose),
            ("detail", detail),
            ("side", side),
            ("back", back),
        ):
            if not file:
                continue
            data = await file.read(MAX_BYTES + 1)
            total += len(data)
            if len(data) > MAX_BYTES or total > 2 * MAX_BYTES:
                raise HTTPException(413, "单张图片最多 16 MB，合计最多 32 MB。")
            images[role] = await run_in_threadpool(load, data, role in ("image", "master"))
            if role == "master":
                await run_in_threadpool(verify_master, images["image"], images["master"])
                images["image"].close()
                images["image"] = images.pop("master")
        return images.pop("image", None), images
    except BaseException:
        for photo in images.values():
            photo.close()
        raise


async def photos(studio: Studio, image, loose, detail, side, back, view_job, *, master=None):
    if (image or master) and view_job:
        raise StudioError("复用视角时只能使用原作品主体。")
    img, extras = await read_photos(
        studio, image, loose, detail, side, back, archived=bool(view_job), master=master
    )
    if view_job:
        try:
            img = await run_in_threadpool(studio.works.restore, view_job, extras)
        except BaseException:
            for photo in (img, *extras.values()):
                if photo:
                    photo.close()
            raise
    return img, extras
