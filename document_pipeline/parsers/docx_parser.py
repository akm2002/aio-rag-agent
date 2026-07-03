"""
DOCX 解析器：段落 + 表格 + 图片
"""

import os
import re
from pathlib import Path
from typing import Optional

from ..base import BaseParser, ParsedContent
from ..preprocessors import clean_text
from ..extractors import extract_docx_images, table_to_markdown


class DOCXParser(BaseParser):
    """Word 文档解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["docx", "doc"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn

        file_name = os.path.basename(file_path)
        doc = DocxDocument(file_path)

        parts: list[str] = []
        all_tables: list[str] = []
        table_count = 0
        body = doc.element.body

        # 按 XML 顺序遍历段落和表格
        for child in body:
            if child.tag == qn("w:p"):
                para = self._parse_para(child)
                if para:
                    parts.append(para)
            elif child.tag == qn("w:tbl"):
                table_count += 1
                md = self._parse_table(child, table_count)
                if md:
                    parts.append(md)
                    all_tables.append(md)

        # 图片
        img_paths = extract_docx_images(doc, file_name)
        for idx, p in enumerate(img_paths):
            parts.append(f"[图片 {idx + 1}: {p}]")

        full_text = "\n\n".join(parts)
        full_text = clean_text(full_text)

        # 分割：长文档按标题切分，短文档直接返回
        contents = self._split_content(full_text, file_name, doc)

        # 附加表格和图片元数据到第一块
        if contents:
            contents[0].tables = all_tables
            contents[0].images = [{"relative_path": p} for p in img_paths]

        print(f"[DOCXParser] {file_name} → {len(contents)} 块 ({len(img_paths)} 图, {table_count} 表)")
        return contents

    def _parse_para(self, el) -> Optional[str]:
        texts = []
        for elem in el.iter():
            if elem.tag.endswith("}t") and elem.text:
                texts.append(elem.text)
            if elem.tag.endswith("}tab"):
                texts.append("\t")
        t = "".join(texts).strip()
        return t if t else None

    def _parse_table(self, el, num: int) -> Optional[str]:
        rows = []
        ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        for row_el in el.findall(f".//{{{ns}}}tr"):
            cells = []
            for cell_el in row_el.findall(f".//{{{ns}}}tc"):
                cell_texts = []
                for p in cell_el.findall(f".//{{{ns}}}p"):
                    line_texts = []
                    for t in p.iter():
                        if t.tag.endswith("}t") and t.text:
                            line_texts.append(t.text)
                    cell_texts.append("".join(line_texts))
                cells.append(" ".join(cell_texts).replace("\n", " ").strip())
            rows.append(cells)

        rows = [r for r in rows if any(c for c in r)]
        if not rows:
            return None

        lines = [f"【表格 {num}】", ""]
        h = rows[0]
        lines.append("| " + " | ".join(h) + " |")
        lines.append("|" + "|".join(["---"] * len(h)) + "|")
        for row in rows[1:]:
            padded = row + [""] * (len(h) - len(row))
            lines.append("| " + " | ".join(padded[:len(h)]) + " |")
        return "\n".join(lines)

    def _split_content(self, text: str, file_name: str, doc) -> list[ParsedContent]:
        if len(text) < 3000:
            return [ParsedContent(
                text=text,
                metadata={"source": file_name, "type": "docx", "char_count": len(text)},
                raw_type="docx",
            )]

        sections = re.split(r"\n(?=###? )", text)
        contents = []
        for i, s in enumerate(sections):
            s = s.strip()
            if not s:
                continue
            contents.append(ParsedContent(
                text=s,
                metadata={"source": file_name, "section": i + 1, "type": "docx", "char_count": len(s)},
                raw_type="docx",
            ))
        return contents or [ParsedContent(
            text=text,
            metadata={"source": file_name, "type": "docx", "char_count": len(text)},
            raw_type="docx",
        )]
