"""
==============================================================================
base.py — 文档管道的抽象基类与数据模型
==============================================================================

所有解析器必须继承 BaseParser，实现 parse() 方法。
通过 ParsedContent 统一数据格式，解耦解析和后续处理。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ParsedContent:
    """
    解析后的统一数据格式

    无论什么原始格式，解析后都变成此结构，
    然后统一送入预处理和后处理管道。

    Attributes
    ----------
    text : str
        提取的纯文本内容
    metadata : dict
        元数据（来源、页码、类型等）
    images : list[dict]
        关联的图片 [{path, context, page}]
    tables : list[str]
        Markdown 格式的表格
    raw_type : str
        原始文件格式（用于后续策略选择）
    """
    text: str
    metadata: dict = field(default_factory=dict)
    images: list[dict] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    raw_type: str = "unknown"

    @property
    def has_images(self) -> bool:
        return len(self.images) > 0

    @property
    def has_tables(self) -> bool:
        return len(self.tables) > 0

    @property
    def char_count(self) -> int:
        return len(self.text)


class BaseParser(ABC):
    """
    文档解析器抽象基类

    每个格式（PDF/Word/TXT/...）一个子类。
    子类只需实现两个方法：

    - supported_formats: 声明支持的扩展名
    - parse(file_path): 返回 ParsedContent 列表
    """

    @property
    @abstractmethod
    def supported_formats(self) -> list[str]:
        """支持的扩展名列表，如 ['pdf']、['docx']"""
        ...

    @abstractmethod
    def parse(self, file_path: str) -> list[ParsedContent]:
        """
        解析文件

        Parameters
        ----------
        file_path : str
            文件绝对路径

        Returns
        -------
        list[ParsedContent]
            解析后的内容列表（可能包含多个段落/页面/章节）
        """
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ==========================================================================
# 解析错误
# ==========================================================================

class ParseError(Exception):
    """文件解析失败"""
    def __init__(self, file_path: str, format_type: str, reason: str):
        self.file_path = file_path
        self.format_type = format_type
        self.reason = reason
        super().__init__(f"[{format_type}] 解析失败: {file_path} — {reason}")


def parse_error(file_path: str, format_type: str, reason: str) -> ParseError:
    return ParseError(file_path, format_type, reason)
