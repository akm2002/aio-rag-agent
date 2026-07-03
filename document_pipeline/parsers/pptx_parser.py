"""
PPTX 演示文稿解析器：每页一个 chunk

支持 .pptx 和 .pdf 格式的幻灯片。
提取每页文本 + 图片说明，保留页码信息。
"""

import os
from pathlib import Path
from ..base import BaseParser, ParsedContent


class PPTXParser(BaseParser):
    """PowerPoint 演示文稿解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["pptx", "ppt"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        from pptx import Presentation

        file_name = os.path.basename(file_path)
        prs = Presentation(file_path)
        contents = []

        for slide_num, slide in enumerate(prs.slides, start=1):
            texts = []

            # 提取所有文本框
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t:
                            texts.append(t)

            # 尝试提取图片占位说明
            img_count = sum(1 for s in slide.shapes if s.shape_type == 13)  # Picture type

            if not texts:
                continue

            page_text = "\n".join(texts)
            extra = f"\n（含 {img_count} 张图片）" if img_count else ""

            contents.append(ParsedContent(
                text=f"[幻灯片 {slide_num}]\n{page_text}{extra}",
                metadata={
                    "source": file_name,
                    "slide": slide_num,
                    "type": "pptx",
                    "char_count": len(page_text),
                    "has_images": img_count > 0,
                },
                raw_type="pptx",
            ))

        print(f"[PPTXParser] {file_name} → {len(contents)} 页")
        return contents
