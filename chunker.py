"""
==============================================================================
chunker.py — 文本切分模块（薄封装层）
==============================================================================

内部委托给 document_pipeline.postprocessors。
"""

from langchain_core.documents import Document

# 委托到新的切分模块
from document_pipeline.postprocessors import (
    chunk_content as _chunk_content,
    chunk_all as _chunk_all,
    choose_strategy,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
)

# 兼容旧代码的常量
CHUNK_SIZE = DEFAULT_CHUNK_SIZE
CHUNK_OVERLAP = DEFAULT_CHUNK_OVERLAP


def chunk_documents(
    documents: list[Document],
    strategy: str = "auto",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    统一入口（兼容旧接口）

    策略映射：
      "recursive" → force recursive
      "sentence"  → force sentence
      "semantic"  → force semantic
      "auto"      → 根据 metadata 自动选择（推荐）
    """
    from document_pipeline.base import ParsedContent

    contents = []
    for doc in documents:
        c = ParsedContent(
            text=doc.page_content,
            metadata=doc.metadata,
            raw_type=doc.metadata.get("type", "txt"),
        )
        contents.append(c)

    return _chunk_all(contents, strategy, chunk_size, chunk_overlap)


# 导出供独立使用
get_recursive_splitter = None  # 已废弃，使用 chunk_documents(strategy="recursive")
recursive_split = None
semantic_split = None
sentence_split = None
