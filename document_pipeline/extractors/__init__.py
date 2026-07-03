"""
==============================================================================
extractors — 内容提取器（图片、表格、OCR）

与解析器解耦，可以被多个解析器复用。
例如 PDF 和 DOCX 都可能用到表格提取逻辑。
"""

import re
import os
from pathlib import Path
from typing import Optional


# ==========================================================================
# 表格提取
# ==========================================================================

def table_to_markdown(table: list[list[Optional[str]]]) -> str:
    """将二维数组转为 Markdown 表格"""
    if not table or not table[0]:
        return ""

    cleaned = []
    for row in table:
        cleaned_row = [
            str(cell).replace("\n", " ").strip() if cell else ""
            for cell in row
        ]
        cleaned.append(cleaned_row)
    cleaned = [r for r in cleaned if any(c for c in r)]
    if not cleaned:
        return ""

    header = cleaned[0]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in cleaned[1:]:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(padded[:len(header)]) + " |")
    return "\n".join(lines)


# PDF 表格提取
def extract_pdf_tables(pdf_path: str) -> dict[int, list[str]]:
    """用 pdfplumber 提取 PDF 所有表格 → {页码: [md_table, ...]}"""
    try:
        import pdfplumber
    except ImportError:
        print("  [table] pdfplumber 未安装")
        return {}

    tables_by_page: dict[int, list[str]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            if not tables:
                continue
            md_tables = [table_to_markdown(t) for t in tables]
            md_tables = [t for t in md_tables if t]
            if md_tables:
                tables_by_page[page_num] = md_tables
    return tables_by_page


# ==========================================================================
# 图片提取
# ==========================================================================

IMAGES_DIR = Path(__file__).parent.parent / "data" / "images"


def _ensure_images_dir():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def extract_pdf_images(doc, file_name: str) -> dict[int, list[dict]]:
    """从 PDF 逐页提取图片并保存 → {页码: [{path, bbox, width, height}, ...]}"""
    _ensure_images_dir()
    import fitz

    images_by_page: dict[int, list[dict]] = {}
    stem = Path(file_name).stem

    for page_num in range(len(doc)):
        page = doc[page_num]
        for idx, img_info in enumerate(page.get_images(full=True)):
            try:
                base = doc.extract_image(img_info[0])
                ext = base.get("ext", "png")
                img_name = f"{stem}_p{page_num + 1}_img{idx}.{ext}"
                img_path = IMAGES_DIR / img_name
                with open(img_path, "wb") as f:
                    f.write(base["image"])

                p_num = page_num + 1
                if p_num not in images_by_page:
                    images_by_page[p_num] = []
                images_by_page[p_num].append({
                    "path": str(img_path),
                    "relative_path": f"data/images/{img_name}",
                    "width": base.get("width", 0),
                    "height": base.get("height", 0),
                })
            except Exception as e:
                print(f"  [image] 提取失败 p{page_num + 1}: {e}")

    total = sum(len(v) for v in images_by_page.values())
    if total:
        print(f"  [image] {total} 张图片（{len(images_by_page)} 页）")
    return images_by_page


def extract_docx_images(doc, file_name: str) -> list[str]:
    """从 DOCX 提取图片到磁盘 → 返回相对路径列表"""
    _ensure_images_dir()
    stem = Path(file_name).stem
    saved = []

    try:
        for idx, rel in enumerate(doc.part.rels.values()):
            if "image" not in rel.reltype:
                continue
            ext = Path(rel.target_ref).suffix or ".png"
            img_name = f"{stem}_img{idx}{ext}"
            img_path = IMAGES_DIR / img_name
            with open(img_path, "wb") as f:
                f.write(rel.target_part.blob)
            saved.append(f"data/images/{img_name}")
    except Exception as e:
        print(f"  [image] DOCX 提取失败: {e}")
    if saved:
        print(f"  [image] DOCX: {len(saved)} 张图片")
    return saved


# ==========================================================================
# 图片上下文
# ==========================================================================

def get_image_context(page_text: str, max_len: int = 250) -> str:
    """从页面文字中取图片附近的上下文"""
    text = page_text.strip()
    if not text:
        return ""
    mid = len(text) // 2
    start = max(0, mid - 120)
    end = min(len(text), mid + 150)
    ctx = text[start:end].strip()
    return ctx if len(ctx) > 15 else text[:max_len]


# ==========================================================================
# OCR 引擎（图片文件解析用）
# ==========================================================================

_ocr_reader = None


def _get_ocr():
    """懒加载 easyocr / paddleocr"""
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            _ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
            print("[ocr] EasyOCR 已加载（CPU 模式）")
        except ImportError:
            try:
                from paddleocr import PaddleOCR
                _ocr_reader = PaddleOCR(lang="ch")
                print("[ocr] PaddleOCR 已加载")
            except ImportError:
                print("[ocr] 未安装 OCR 引擎（easyocr 或 paddleocr）")
                _ocr_reader = False
    return _ocr_reader


def ocr_image(image_path: str) -> str:
    """对单张图片做 OCR → 返回识别文字"""
    reader = _get_ocr()
    if not reader:
        return f"[图片: {image_path}]（未安装 OCR 引擎）"

    try:
        # easyocr
        result = reader.readtext(image_path)
        return "\n".join([r[1] for r in result])
    except AttributeError:
        # paddleocr
        result = reader.ocr(image_path, cls=True)
        if result and result[0]:
            return "\n".join([line[1][0] for line in result[0] if line])
    except Exception as e:
        print(f"  [ocr] 识别失败: {e}")

    return f"[图片: {image_path}]"
