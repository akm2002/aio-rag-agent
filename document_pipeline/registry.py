"""
==============================================================================
registry.py — 格式 → 解析器的注册表
==============================================================================

设计意图：
  - 注册表模式让新增文件格式只需一行注册，无需改动核心管道代码
  - 支持一个解析器处理多种扩展名（如 txt_parser 处理 .txt/.log）
  - 支持查询所有支持的格式（供 UI 使用）
"""

from .base import BaseParser


class ParserRegistry:
    """格式注册表 — 单例"""

    _instance: "ParserRegistry | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._parsers: dict[str, BaseParser] = {}
            cls._instance._formats: dict[str, BaseParser] = {}  # ext → parser
        return cls._instance

    def register(self, parser: BaseParser):
        """注册一个解析器"""
        self._parsers[parser.name] = parser
        for fmt in parser.supported_formats:
            fmt = fmt.lower().lstrip(".")
            self._formats[fmt] = parser
        print(f"[registry] 注册解析器: {parser.name} → {parser.supported_formats}")

    def get_parser(self, extension: str) -> BaseParser | None:
        """根据扩展名获取解析器"""
        ext = extension.lower().lstrip(".")
        return self._formats.get(ext)

    def get_parser_by_name(self, name: str) -> BaseParser | None:
        """根据类名获取解析器"""
        return self._parsers.get(name)

    @property
    def supported_extensions(self) -> list[str]:
        """所有支持的扩展名"""
        return sorted(self._formats.keys())

    @property
    def registered_parsers(self) -> list[str]:
        """所有已注册的解析器名称"""
        return list(self._parsers.keys())


# 全局单例
_global_registry = ParserRegistry()


def register_parser(parser: BaseParser):
    """注册解析器的便捷函数"""
    _global_registry.register(parser)


def get_registry() -> ParserRegistry:
    return _global_registry
