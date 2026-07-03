"""
PDF 解析器：文本 + 表格 + 图片 + 跨页合并
"""

import os
import re
from pathlib import Path

from ..base import BaseParser, ParsedContent
from ..preprocessors import clean_text, merge_cross_page
from ..extractors import extract_pdf_tables, extract_pdf_images, get_image_context


class PDFParser(BaseParser):
    """PDF 文档解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["pdf"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        import fitz

        file_name = os.path.basename(file_path)
        tables_by_page = extract_pdf_tables(file_path)
        doc = fitz.open(file_path)
        images_by_page = extract_pdf_images(doc, file_name)

        contents: list[ParsedContent] = []
        pages_text: dict[int, str] = {}

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_number = page_num + 1
            text = page.get_text()

            # 拼接本页表格
            page_tables = tables_by_page.get(page_number, [])
            if page_tables:
                table_block = "\n\n".join(page_tables)
                text = (text.strip() + f"\n\n{table_block}") if text.strip() else table_block

            text = clean_text(text)
            pages_text[page_number] = text
            if not text.strip():
                continue

            contents.append(ParsedContent(
                text=text,
                metadata={
                    "source": file_name, "page": page_number,
                    "type": "pdf", "char_count": len(text),
                    "has_table": len(page_tables) > 0,
                },
                tables=page_tables,
                raw_type="pdf",
            ))

        doc.close()

        # 图片内容块
        for page_number, images in images_by_page.items():
            ctx = get_image_context(pages_text.get(page_number, ""))
            for img in images:
                content_text = f"[图片: {img['relative_path']}]\n[图片上下文] {ctx}"
                contents.append(ParsedContent(
                    text=content_text,
                    metadata={
                        "source": file_name, "page": page_number,
                        "type": "pdf_image", "image_path": img["relative_path"],
                        "char_count": len(content_text),
                    },
                    images=[img],
                    raw_type="pdf",
                ))

        # 跨页合并
        contents = merge_cross_page(contents)

        total_img = sum(len(v) for v in images_by_page.values())
        total_tbl = sum(len(v) for v in tables_by_page.values())
        print(f"[PDFParser] {file_name} → {len(contents)} 块 ({total_img} 图, {total_tbl} 表)")
        return contents
