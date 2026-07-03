"""
Excel 解析器 v2：结构化字段级分块

将每行数据转换为「字段名[TYPE]: 值」格式的 chunk，
支持精准检索。例如搜索「价格 大于 5000」能直接命中。
"""

import os
import re
from datetime import datetime
from ..base import BaseParser, ParsedContent


class ExcelParser(BaseParser):
    """Excel 电子表格解析器（结构化字段级）"""

    @property
    def supported_formats(self) -> list[str]:
        return ["xlsx", "xls", "xlsm"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        try:
            import openpyxl
        except ImportError:
            return self._parse_csv_fallback(file_path)

        file_name = os.path.basename(file_path)
        contents = []

        try:
            wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                rows = self._read_rows(ws)
                if len(rows) < 2:
                    continue

                # 表头 + 类型推断
                headers = rows[0]
                types = self._infer_column_types(rows[1:])

                # 每行一个 chunk
                for row_idx, row in enumerate(rows[1:], start=2):
                    text = self._row_to_text(headers, row, types, sheet_name)
                    if not text.strip():
                        continue
                    contents.append(ParsedContent(
                        text=text,
                        metadata={
                            "source": file_name,
                            "sheet": sheet_name,
                            "row": row_idx,
                            "type": "excel_structured",
                            "headers": headers,
                            "col_types": types,
                            "char_count": len(text),
                        },
                        raw_type="excel",
                    ))
            wb.close()
        except Exception:
            return self._parse_csv_fallback(file_path)

        print(f"[ExcelParser] {file_name} → {len(contents)} 行 ({len(wb.sheetnames)} 工作表)")
        return contents

    def _read_rows(self, ws) -> list[list]:
        """读取工作表数据行（最多 500 行）"""
        rows = []
        for row in ws.iter_rows(max_row=500, values_only=True):
            cells = [str(c).strip() if c is not None else "" for c in row]
            if any(c for c in cells):
                rows.append(cells)
        return rows

    def _infer_column_types(self, data_rows: list[list]) -> list[str]:
        """推断每列的数据类型"""
        if not data_rows:
            return []
        col_count = max(len(r) for r in data_rows)
        types = []
        for col in range(col_count):
            samples = [r[col] if col < len(r) else "" for r in data_rows[:20]]
            typ = self._detect_type(samples)
            types.append(typ)
        return types

    def _detect_type(self, values: list[str]) -> str:
        """检测一列的数据类型"""
        non_empty = [v for v in values if v]
        if not non_empty:
            return "text"

        # 日期
        date_count = sum(1 for v in non_empty if re.match(r'^\d{2,4}[-/]\d{1,2}[-/]\d{1,2}$', v))
        if date_count > len(non_empty) * 0.5:
            return "date"

        # 整数
        int_count = sum(1 for v in non_empty if re.match(r'^-?\d+$', v.replace(',', '')))
        if int_count > len(non_empty) * 0.6:
            return "int"

        # 浮点数
        float_count = sum(1 for v in non_empty if re.match(r'^-?\d+\.?\d*$', v.replace(',', '')))
        if float_count > len(non_empty) * 0.6:
            return "float"

        return "text"

    def _row_to_text(
        self, headers: list[str], row: list[str],
        types: list[str], sheet: str,
    ) -> str:
        """将一行数据转为「字段名[TYPE]: 值」格式"""
        parts = []
        for i, header in enumerate(headers):
            value = row[i] if i < len(row) else ""
            if not value and not header:
                continue
            typ = types[i] if i < len(types) else "text"

            # 格式化：数字保持原样，文本可能截断
            if typ in ("int", "float"):
                display = value.replace(",", "")
            elif typ == "date":
                display = value
            else:
                display = value[:100]  # 文本截断防止过长

            parts.append(f"{header}[{typ.upper()}]: {display}")

        # 加表名前缀
        prefix = f"[{sheet}] " if sheet else ""
        return prefix + "；".join(parts)

    def _parse_csv_fallback(self, file_path: str) -> list[ParsedContent]:
        """CSV 回退"""
        import csv
        from ..preprocessors import safe_read

        file_name = os.path.basename(file_path)
        content = safe_read(file_path)
        reader = csv.reader(content.splitlines())
        rows = [[c.strip() for c in r] for r in reader]
        rows = [r for r in rows if any(c for c in r)][:500]

        if len(rows) < 2:
            return []

        headers = rows[0]
        types = self._infer_column_types(rows[1:])
        contents = []
        for row_idx, row in enumerate(rows[1:], start=2):
            text = self._row_to_text(headers, row, types, "Sheet1")
            if not text.strip():
                continue
            contents.append(ParsedContent(
                text=text,
                metadata={
                    "source": file_name, "sheet": "Sheet1",
                    "row": row_idx, "type": "excel_structured",
                },
                raw_type="excel",
            ))
        return contents
