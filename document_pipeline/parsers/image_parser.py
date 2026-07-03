"""
图片解析器：JPG / PNG / GIF → OCR 文字

对图片做 OCR 识别，提取文字内容存入向量库。
支持 easyocr 和 paddleocr 两种引擎。
"""

import os
import hashlib
from ..base import BaseParser, ParsedContent
from ..extractors import ocr_image


class ImageParser(BaseParser):
    """图片文件解析器（OCR）"""

    @property
    def supported_formats(self) -> list[str]:
        return ["jpg", "jpeg", "png", "gif", "bmp", "webp", "tiff"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        file_name = os.path.basename(file_path)

        # 对图片做 OCR
        text = ocr_image(file_path)

        # 如果 OCR 失败（没有引擎），则标记为纯图片
        if text.startswith("[图片:"):
            text = f"[图片: {file_path}]\n（未安装 OCR 引擎，仅作为图片参考）"

        # 生成唯一的图片引用路径
        img_hash = hashlib.md5(file_path.encode()).hexdigest()[:12]
        relative_path = f"data/images/{img_hash}_{file_name}"

        # 复制图片到 images 目录（如果不在该目录）
        import shutil
        from ..extractors import _ensure_images_dir, IMAGES_DIR
        _ensure_images_dir()
        dest = IMAGES_DIR / f"{img_hash}_{file_name}"
        if not dest.exists():
            shutil.copy2(file_path, dest)

        return [ParsedContent(
            text=text,
            metadata={
                "source": file_name,
                "type": "image",
                "image_path": f"data/images/{img_hash}_{file_name}",
                "char_count": len(text),
                "ocr_used": not text.startswith("[图片:"),
            },
            images=[{"relative_path": f"data/images/{img_hash}_{file_name}"}],
            raw_type="image",
        )]
