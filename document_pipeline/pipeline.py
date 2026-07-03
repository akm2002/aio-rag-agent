"""
==============================================================================
pipeline.py — 统一的文档处理管道
==============================================================================

调用方式：
  from document_pipeline import load_document
  docs = load_document("path/to/file.pdf", chunk_size=800)

管道流程：
  文件 → 格式检测 → 选择解析器 → 解析 → 预处理 → 后处理(切分) → LangChain Document[]
"""

import os
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from .base import ParsedContent, ParseError
from .registry import get_registry
from .parsers import *  # 触发注册
from .preprocessors import clean_text, merge_cross_page
from .postprocessors import chunk_all, choose_strategy


# ==========================================================================
# 管道
# ==========================================================================

class DocumentPipeline:
    """
    文档处理管道 — 单例

    Usage:
        pipeline = DocumentPipeline()
        docs = pipeline.process("report.pdf", chunk_size=800)
    """

    _instance: "DocumentPipeline | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._registry = get_registry()
        return cls._instance

    def process(
        self,
        file_path: str,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        chunk_strategy: str = "auto",
        clean: bool = True,
    ) -> list[Document]:
        """
        完整处理流程：检测 → 解析 → 清洗 → 切分 → Documents

        参数
        ----------
        file_path : str
            文件绝对路径
        chunk_size : int
            chunk 目标大小
        chunk_overlap : int
            chunk 重叠字符数
        chunk_strategy : str
            "auto" | "recursive" | "sentence" | "semantic" | "none"
        clean : bool
            是否清洗文本

        返回
        ----------
        list[Document] : LangChain Document，可直接入库
        """
        ext = Path(file_path).suffix.lower()
        parser = self._registry.get_parser(ext)

        if parser is None:
            supported = self._registry.supported_extensions
            raise ParseError(
                file_path, ext,
                f"不支持的格式。当前支持: {', '.join(supported)}",
            )

        file_name = os.path.basename(file_path)
        print(f"[pipeline] {file_name} ({ext}) → {parser.name}")

        # 1. 解析
        contents = parser.parse(file_path)

        # 2. 清洗
        if clean:
            for c in contents:
                c.text = clean_text(c.text)

        # 3. 切分
        docs = chunk_all(contents, chunk_strategy, chunk_size, chunk_overlap)

        total_chars = sum(c.char_count for c in contents)
        print(f"[pipeline] {file_name} → {len(contents)} 块 → {len(docs)} chunks ({total_chars} 字符)")
        return docs

    @property
    def supported_formats(self) -> list[str]:
        return self._registry.supported_extensions

    def get_strategy_for(self, file_path: str) -> str:
        """获取该文件的推荐切分策略"""
        ext = Path(file_path).suffix.lower().lstrip(".")
        raw_type_map = {
            "pdf": "pdf", "docx": "docx", "doc": "docx",
            "txt": "txt", "md": "markdown", "markdown": "markdown",
            "xlsx": "excel", "xls": "excel", "xlsm": "excel",
            "jpg": "image", "jpeg": "image", "png": "image",
            "gif": "image", "bmp": "image", "webp": "image",
            "pptx": "pptx", "ppt": "pptx",
            "eml": "email", "mht": "email", "msg": "email",
        }
        raw_type = raw_type_map.get(ext, "txt")
        return choose_strategy(raw_type)


# ==========================================================================
# 便捷函数
# ==========================================================================

_pipeline = DocumentPipeline()


def get_pipeline() -> DocumentPipeline:
    return _pipeline


def load_document(
    file_path: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    chunk_strategy: str = "auto",
) -> list[Document]:
    """便捷入口：加载一个文件并返回 LangChain Documents"""
    return _pipeline.process(
        file_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy,
    )
