"""
问答对解析器：FAQ 文档 → Q&A chunks

支持格式：
  - Excel/CSV: A列=问题, B列=答案
  - Markdown: ## Q: XXX / A: XXX 模式
  - TXT: Q: / A: 前缀模式
"""

import os
import re
from ..base import BaseParser, ParsedContent


class QAParser(BaseParser):
    """FAQ 问答对提取器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["faq", "qna"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".xlsx", ".xls", ".csv"):
            return self._parse_excel(file_path)
        return self._parse_text(file_path)

    def _parse_excel(self, file_path: str) -> list[ParsedContent]:
        """Excel: 第一列问题, 第二列答案"""
        import openpyxl
        from ..preprocessors import safe_read
        import csv

        file_name = os.path.basename(file_path)
        contents = []

        if file_path.endswith('.csv'):
            text = safe_read(file_path)
            reader = csv.reader(text.splitlines())
            rows = list(reader)
        else:
            wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
            ws = wb.active
            rows = [[str(c).strip() if c else "" for c in row] for row in ws.iter_rows(values_only=True)]
            wb.close()

        for i, row in enumerate(rows[1:], start=2):  # skip header
            if len(row) >= 2 and row[0] and row[1]:
                q, a = row[0], row[1]
                contents.append(ParsedContent(
                    text=f"Q: {q}\nA: {a}",
                    metadata={
                        "source": file_name, "row": i,
                        "type": "qa_pair", "question": q,
                    },
                    raw_type="qa",
                ))

        print(f"[QAParser] {file_name} → {len(contents)} 对 Q&A")
        return contents

    def _parse_text(self, file_path: str) -> list[ParsedContent]:
        """文本文档: Q: / A: 模式"""
        from ..preprocessors import safe_read

        file_name = os.path.basename(file_path)
        content = safe_read(file_path)

        # 匹配 Q: ... A: ... 模式
        pairs = re.findall(
            r'(?:Q|问|问题)\s*[：:]\s*(.+?)\s*\n\s*(?:A|答|答案)\s*[：:]\s*(.+?)(?=\n\s*(?:Q|问|问题)\s*[：:]|\Z)',
            content, re.DOTALL | re.IGNORECASE,
        )

        contents = []
        for i, (q, a) in enumerate(pairs):
            q, a = q.strip(), a.strip()
            if q and a:
                contents.append(ParsedContent(
                    text=f"Q: {q}\nA: {a}",
                    metadata={
                        "source": file_name, "pair": i + 1,
                        "type": "qa_pair", "question": q,
                    },
                    raw_type="qa",
                ))

        # Back: ## 标题 → 问题，内容 → 答案
        if not contents:
            sections = re.split(r'\n(?=## )', content)
            for i, sec in enumerate(sections):
                sec = sec.strip()
                if not sec or len(sec) < 20:
                    continue
                m = re.match(r'^##\s+(.+)', sec)
                title = m.group(1).strip() if m else f"Q{i + 1}"
                body = sec[sec.index('\n'):].strip() if '\n' in sec else sec
                if len(body) > 10:
                    contents.append(ParsedContent(
                        text=f"Q: {title}\nA: {body}",
                        metadata={
                            "source": file_name, "pair": i + 1,
                            "type": "qa_pair", "question": title,
                        },
                        raw_type="qa",
                    ))

        print(f"[QAParser] {file_name} → {len(contents)} 对 Q&A")
        return contents
