"""
==============================================================================
loader.py — 文档加载模块（薄封装层）
==============================================================================

内部委托给 document_pipeline 处理。
保留此文件是为了向后兼容旧代码。
"""

from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

# 委托到新的文档管道
from document_pipeline import load_document as _load_document
from document_pipeline import get_pipeline


def load_file(
    file_path: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    chunk_strategy: str = "auto",
    clean: bool = True,
) -> list[Document]:
    """
    统一加载入口（兼容旧接口）

    参数
    ----------
    file_path : str
        文件绝对路径
    chunk_size : int
        chunk 目标大小（字符数）
    chunk_overlap : int
        chunk 重叠字符数
    chunk_strategy : str
        "auto" | "recursive" | "sentence" | "semantic" | "hierarchical" | "none"
    clean : bool
        是否清洗（新管道默认清洗）

    返回
    ----------
    list[Document] : LangChain Document 列表（已切分完成，可直接入库）
    """
    return _load_document(
        file_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy,
    )


def get_supported_formats() -> list[str]:
    """获取所有支持的文件格式"""
    return get_pipeline().supported_formats
