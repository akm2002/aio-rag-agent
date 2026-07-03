"""
Markdown 解析器：保留标题层次结构
"""

import os
import re
from ..base import BaseParser, ParsedContent
from ..preprocessors import safe_read, clean_text


class MarkdownParser(BaseParser):
    """Markdown 文档解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["md", "markdown"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        file_name = os.path.basename(file_path)
        content = safe_read(file_path)
        content = clean_text(content)

        # 按 ## 二级标题切分（保留标题文字）
        sections = re.split(r"\n(?=## )", content)
        contents = []
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue
            # 提取标题作为元数据
            title_match = re.match(r"^##\s+(.+)", section)
            section_title = title_match.group(1) if title_match else ""

            contents.append(ParsedContent(
                text=section,
                metadata={
                    "source": file_name, "section": i + 1,
                    "type": "markdown", "char_count": len(section),
                    "title": section_title,
                },
                raw_type="markdown",
            ))
        print(f"[MarkdownParser] {file_name} → {len(contents)} 章节")
        return contents
