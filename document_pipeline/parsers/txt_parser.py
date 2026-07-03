"""
纯文本解析器：TXT / LOG / CSV
"""

import os
from ..base import BaseParser, ParsedContent
from ..preprocessors import safe_read, clean_text


class TXTParser(BaseParser):
    """纯文本文件解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["txt", "log", "csv"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        file_name = os.path.basename(file_path)
        content = safe_read(file_path)
        content = clean_text(content)

        # 按空行分割段落
        paragraphs = content.split("\n\n")
        contents = []
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
            contents.append(ParsedContent(
                text=para,
                metadata={
                    "source": file_name, "paragraph": i + 1,
                    "type": "txt", "char_count": len(para),
                },
                raw_type="txt",
            ))
        print(f"[TXTParser] {file_name} → {len(contents)} 段")
        return contents
