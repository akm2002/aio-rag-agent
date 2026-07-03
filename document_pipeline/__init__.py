"""
==============================================================================
document_pipeline — 可扩展的文档解析与预处理管道
==============================================================================

架构设计：
  BaseParser (ABC)
    ├── parse(file_path) → list[ParsedContent]
    └── supported_formats: list[str]

  Pipeline
    ├── 预处理层: 编码检测、文本清洗、跨页合并
    ├── 解析层:   格式专有解析器（PDF/Word/TXT/MD/Excel/Image）
    ├── 提取层:   图片提取、表格提取、OCR
    └── 后处理层: 分块策略（按格式自适应）

扩展方式：
  1. 在 parsers/ 目录新增解析器，继承 BaseParser
  2. 在 registry.py 注册格式映射
  3. 无需修改 pipeline 核心代码

==============================================================================
"""

from .base import BaseParser, ParsedContent, parse_error
from .registry import ParserRegistry, register_parser
from .pipeline import DocumentPipeline, load_document, get_pipeline

__all__ = [
    "BaseParser", "ParsedContent", "parse_error",
    "ParserRegistry", "register_parser",
    "DocumentPipeline", "load_document", "get_pipeline",
]
