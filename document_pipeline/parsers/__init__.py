"""
自动注册所有内置解析器
"""
from ..registry import register_parser
from .pdf_parser import PDFParser
from .docx_parser import DOCXParser
from .txt_parser import TXTParser
from .markdown_parser import MarkdownParser
from .excel_parser import ExcelParser
from .image_parser import ImageParser
from .pptx_parser import PPTXParser
from .qa_parser import QAParser
from .email_parser import EmailParser

register_parser(PDFParser())
register_parser(DOCXParser())
register_parser(TXTParser())
register_parser(MarkdownParser())
register_parser(ExcelParser())
register_parser(ImageParser())
register_parser(PPTXParser())
register_parser(QAParser())
register_parser(EmailParser())
