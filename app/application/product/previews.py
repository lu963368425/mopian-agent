import io

from PIL import Image


def make_previews(image):
    """从已解码、校正方向的底图生成预览，不保留原文件或拍摄元数据。"""

    def encode(size):
        photo.thumbnail((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        photo.save(buf, "WEBP", quality=88)
        return buf.getvalue()

    with image.copy() as photo:
        photo.info.clear()
        return encode(1280), encode(240)
