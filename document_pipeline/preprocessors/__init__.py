"""
==============================================================================
preprocessors — 解析前的通用预处理
==============================================================================

编码检测 + 文本清洗 + 跨页合并。
这些是格式无关的纯文本操作，所有解析器共用。
"""

import re
import os
from pathlib import Path
from typing import Optional


# ==========================================================================
# 编码检测
# ==========================================================================

def detect_encoding(file_path: str, confidence_threshold: float = 0.5) -> str:
    """
    使用 chardet 自动检测文件编码

    Returns
    -------
    str : 检测到的编码名称（如 'gbk', 'utf-8'）
    """
    try:
        import chardet
        with open(file_path, "rb") as f:
            raw = f.read(65536)
        result = chardet.detect(raw)
        encoding = result.get("encoding", "utf-8")
        confidence = result.get("confidence", 0)

        if encoding is None:
            return "utf-8"

        encoding = encoding.lower()
        cjk = {"gb2312", "gb18030", "gbk", "big5", "euc-kr", "euc-jp", "shift_jis"}
        if encoding in cjk and confidence >= 0.3:
            return "gbk" if encoding in ("gb2312", "gb18030") else encoding
        if confidence < confidence_threshold:
            return "utf-8"
        return {"gb2312": "gbk", "gb18030": "gbk", "ascii": "utf-8"}.get(encoding, encoding)
    except ImportError:
        return "utf-8"
    except Exception:
        return "utf-8"


def safe_read(file_path: str, fallback_encodings: Optional[list[str]] = None) -> str:
    """
    安全读取文本文件，多重编码回退

    回退顺序: chardet 检测 → UTF-8 → GBK → GB2312 → GB18030 → latin-1
    """
    if fallback_encodings is None:
        fallback_encodings = ["gbk", "gb2312", "gb18030"]

    candidates = [detect_encoding(file_path), "utf-8"]
    candidates.extend(fallback_encodings)
    candidates.append("latin-1")

    seen = set()
    for enc in candidates:
        if enc in seen:
            continue
        seen.add(enc)
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue

    with open(file_path, "r", encoding="latin-1") as f:
        return f.read()


# ==========================================================================
# 文本清洗
# ==========================================================================

def clean_text(
    text: str,
    strip_headers: bool = True,
    strip_page_numbers: bool = True,
    normalize_whitespace: bool = True,
    min_line_length: int = 3,
) -> str:
    """
    文档文本清洗 — 去页眉页脚、页码、乱码

    Returns
    -------
    str : 清洗后的文本
    """
    if not text or not text.strip():
        return ""

    # 去控制字符
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    # 统一换行
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = text.split("\n")
    cleaned = []
    line_counts: dict[str, int] = {}
    total_lines = 0

    if strip_headers:
        for line in lines:
            s = line.strip()
            if s:
                line_counts[s] = line_counts.get(s, 0) + 1
                total_lines += 1

    for line in lines:
        s = line.strip()
        if not s:
            cleaned.append("")
            continue
        if strip_page_numbers and re.match(r"^\d{1,4}$", s):
            continue
        if strip_headers and total_lines > 0:
            ratio = line_counts.get(s, 0) / total_lines
            if ratio > 0.5 and len(s) < 60:
                continue
        if len(s) < min_line_length and any(c in s for c in "-—=_·●◆▪"):
            continue
        if re.match(r"^[\s\W_]+$", s) and len(s) < 10:
            continue
        cleaned.append(line)

    result = "\n".join(cleaned)
    if normalize_whitespace:
        result = re.sub(r"\n{3,}", "\n\n", result).strip()
        result = re.sub(r"[ \t]+", " ", result)
    return result


# ==========================================================================
# 跨页合并
# ==========================================================================

def merge_cross_page(contents: list["ParsedContent"]) -> list["ParsedContent"]:  # noqa: F821
    """
    检测跨页截断并合并"""
    if len(contents) <= 1:
        return contents

    from ..base import ParsedContent

    merged = []
    i = 0
    while i < len(contents):
        current = contents[i]
        if i + 1 < len(contents):
            cur_text = current.text.strip()
            nxt_text = contents[i + 1].text.strip()

            ends_mid = bool(cur_text and cur_text[-1] not in "。！？.!?》\")」\'\n")
            new_section = bool(
                nxt_text and (
                    re.match(r'^#{1,4}\s', nxt_text) or
                    re.match(r'^第[一二三四五六七八九十百千\d]+[章节]', nxt_text) or
                    re.match(r'^(一|二|三|四|五|六|七|八|九|十)[、．.]', nxt_text)
                )
            )
            if ends_mid and not new_section:
                merged_text = current.text.rstrip() + " " + nxt_text
                new_meta = {**current.metadata, "merged_from": [
                    current.metadata.get("page", "?"),
                    contents[i + 1].metadata.get("page", "?"),
                ]}
                new_images = current.images + contents[i + 1].images
                new_tables = current.tables + contents[i + 1].tables
                merged.append(ParsedContent(
                    text=merged_text, metadata=new_meta,
                    images=new_images, tables=new_tables,
                    raw_type=current.raw_type,
                ))
                i += 2
                continue
        merged.append(current)
        i += 1

    if len(merged) < len(contents):
        print(f"  [merge] 跨页合并: {len(contents)} → {len(merged)} 块")
    return merged
