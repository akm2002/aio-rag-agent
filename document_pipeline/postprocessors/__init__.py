"""
==============================================================================
postprocessors — 格式自适应分块策略（v2: 层级感知）
==============================================================================

策略：
  hierarchical — 识别标题层级，按章节目录合并（书籍/论文/手册）
  sentence     — 句子感知切分（通用）
  recursive    — 递归分隔符切分（TXT 快）
  semantic     — 先段落再递归
  none         — 不拆分（表格/图片）
"""

import re
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from ..base import ParsedContent


# ========== 可调参数 ==========
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
# ==============================


# ==========================================================================
# 策略选择
# ==========================================================================

def choose_strategy(raw_type: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """根据文件格式自动选择最优切分策略"""
    strategies = {
        "pdf":      "hierarchical",
        "docx":     "hierarchical",
        "markdown": "hierarchical",
        "txt":      "recursive",
        "excel":    "none",
        "pptx":     "sentence",
        "email":    "sentence",
        "qa":       "none",
        "image":    "none",
    }
    return strategies.get(raw_type, "recursive")


# ==========================================================================
# 层级感知分块（新增：核心策略）
# ==========================================================================

# 标题行正则：Markdown # / 中文编号 / 英文 Section
_HEADING_PATTERN = re.compile(
    r'^(#{1,4})\s+'                          # Markdown # ## ### ####
    r'|^(第[一二三四五六七八九十百千\d]+[章节])\s*'  # 第X章 第X节
    r'|^(第[一二三四五六七八九十百千\d]+条)\s*'       # 法律条款
    r'|^(([一二三四五六七八九十]+)[、．.]\s)'         # 一、二、三、
    r'|^(\d+(\.\d+)*\s+)'                     # 1. 1.1 1.1.1
    r'|^([A-Z][a-z]+ \d+[:.]?\s)'            # Section 1: Chapter 2.
)

# 摘要/摘要章节关键词
_ABSTRACT_KEYS = re.compile(
    r'^(摘要|摘要|Abstract|abstract|背景|概述|引言|引言|Introduction|Background)$'
)


def _detect_section_level(line: str) -> tuple[int, str] | None:
    """
    检测一行的标题层级

    Returns
    -------
    (level, title) or None
      level: 1~6（1 最高）
    """
    line = line.strip()

    # Markdown format: # → level 1, ## → level 2
    m = re.match(r'^(#{1,4})\s+(.+)', line)
    if m:
        return len(m.group(1)), m.group(2).strip()

    # Chinese: 第一章 → level 1, 第一节 → level 2
    if re.match(r'^第[一二三四五六七八九十百千\d]+章', line):
        return 1, line
    if re.match(r'^第[一二三四五六七八九十百千\d]+节', line):
        return 2, line
    if re.match(r'^第[一二三四五六七八九十百千\d]+条', line):
        return 2, line  # 法律条款按二级处理

    # Chinese: 一、二、 → level 2
    m = re.match(r'^([一二三四五六七八九十]+)[、．.]\s*(.+)', line)
    if m:
        return 2, m.group(2).strip()

    # Numeric: 1. → level 2, 1.1 → level 3
    m = re.match(r'^(\d+(\.\d+)*)\s+(.+)', line)
    if m:
        num = m.group(1)
        dots = num.count('.')
        title = m.group(3).strip()
        # 跳过纯数字行（可能是页码/数据）
        if len(title) < 3:
            return None
        return min(dots + 2, 4), title

    # English: Section X / Chapter X
    m = re.match(r'^((?:Section|Chapter|Part)\s+\d+)[:.]?\s*(.+)', line, re.IGNORECASE)
    if m:
        return 2, m.group(2).strip()

    return None


def _is_abstract_section(heading_text: str) -> bool:
    """判断是否为摘要/引言等特殊章节"""
    # 清理数字和标点
    cleaned = re.sub(r'[\d\s#*\-—]', '', heading_text)[:20]
    return bool(_ABSTRACT_KEYS.search(cleaned))


def _split_into_para_sentences(text: str) -> list[str]:
    """分句，但保留换行作为段落边界标记"""
    # 先按换行分，每段内部再分句
    result = []
    for para in text.split('\n'):
        para = para.strip()
        if not para:
            continue
        # 如果段落很短或者是标题，直接作为一个单元
        if len(para) < 80:
            result.append(para)
        else:
            # 长段落内部按句号分
            parts = re.split(r'(?<=[。！？.!?])\s*', para)
            for p in parts:
                p = p.strip()
                if p:
                    result.append(p)
    return result


def _hierarchical_chunk(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    parent_heading: str = "",
    depth: int = 0,
) -> list[tuple[str, str, int]]:
    """
    层级感知分块核心算法

    返回: [(chunk_text, section_heading, heading_level), ...]

    算法：
      1. 扫描文本找到所有标题
      2. 每个标题 + 其后续内容作为一个 section
      3. 如果 section 太大，递归内部再按子标题分
      4. 如果 section 适中，整体作为一个 chunk
    """
    lines = text.split('\n')
    if not lines:
        return []

    # 分析所有行的标题层级
    headings: list[tuple[int, str, int]] = []  # (line_idx, title, level)
    for i, line in enumerate(lines):
        h = _detect_section_level(line)
        if h:
            headings.append((i, h[1], h[0]))

    # 没有找到任何标题 → 用普通切分
    if not headings:
        return _fallback_chunk(text, chunk_size, chunk_overlap, parent_heading, depth)

    chunks: list[tuple[str, str, int]] = []

    # 标题前的文本单独成块
    if headings[0][0] > 0:
        pre_text = '\n'.join(lines[:headings[0][0]]).strip()
        if pre_text and len(pre_text) > 50:
            # 可能是文档摘要/前言
            if len(pre_text) <= chunk_size:
                chunks.append((pre_text, parent_heading or "前言", depth))
            else:
                chunks.extend(_fallback_chunk(pre_text, chunk_size, chunk_overlap, parent_heading or "前言", depth))

    # 处理每个 section
    for idx, (h_start, title, level) in enumerate(headings):
        # 确定该 section 的结束行
        end_lineno = len(lines)  # 默认到末尾
        for j in range(idx + 1, len(headings)):
            if headings[j][2] <= level:  # 遇到同级或更高级标题 → 结束
                end_lineno = headings[j][0]
                break

        section_text = '\n'.join(lines[h_start:end_lineno]).strip()
        if not section_text:
            continue

        # 构建完整标题路径
        if parent_heading:
            full_title = f"{parent_heading} > {title}"
        else:
            full_title = title

        # 判断是否需要继续递归
        has_sub_heading = any(
            headings[k][2] > level
            for k in range(idx + 1, len(headings))
            if headings[k][0] < end_lineno
        )

        if len(section_text) <= chunk_size:
            # 适中：直接作为一个 chunk
            chunks.append((section_text, full_title, level + depth))
        elif has_sub_heading:
            # 有子标题：递归
            subs = _hierarchical_chunk(
                section_text, chunk_size, chunk_overlap,
                parent_heading=full_title, depth=depth + 1,
            )
            chunks.extend(subs)
        else:
            # 纯长文本：普通切分但保留标题上下文
            sub_chunks = _fallback_chunk(
                section_text, chunk_size, chunk_overlap, full_title, depth,
            )
            chunks.extend(sub_chunks)

    return chunks


def _fallback_chunk(
    text: str, chunk_size: int, chunk_overlap: int,
    heading: str, depth: int,
) -> list[tuple[str, str, int]]:
    """兜底切分：句子感知 + 标题前缀"""
    sentences = _split_into_para_sentences(text)
    if not sentences:
        return []

    result: list[tuple[str, str, int]] = []
    current: list[str] = []
    cur_len = 0

    for s in sentences:
        overhead = 0
        if len(s) + cur_len > chunk_size and current:
            chunk_text = '\n'.join(current)
            result.append((chunk_text, heading, depth))
            # overlap 回退
            if chunk_overlap > 0 and len(chunk_text) > chunk_overlap:
                current = [chunk_text[-chunk_overlap:]]
                cur_len = chunk_overlap
            else:
                current = []
                cur_len = 0
        current.append(s)
        cur_len += len(s)

    if current:
        result.append(('\n'.join(current), heading, depth))

    return result


def chunk_content(
    content: ParsedContent,
    strategy: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """将 ParsedContent 切分为 LangChain Document"""
    if strategy == "auto":
        strategy = choose_strategy(content.raw_type, chunk_size)

    if strategy == "none" or len(content.text) <= chunk_size:
        meta = {**content.metadata, "chunk_strategy": strategy}
        if content.images:
            meta["image_path"] = content.images[0].get("relative_path", "")
        return [Document(page_content=content.text, metadata=meta)]

    # === 层级感知切分（新增）===
    if strategy == "hierarchical":
        chunks = _hierarchical_chunk(content.text, chunk_size, chunk_overlap)
        docs = []
        for chunk_text, heading, level in chunks:
            if not chunk_text.strip():
                continue
            meta = {
                **content.metadata,
                "chunk_strategy": "hierarchical",
                "section_heading": heading,
                "heading_level": level,
            }
            # 标注是否为摘要章节
            if _is_abstract_section(heading):
                meta["is_abstract"] = True
                # 摘要优先级更高，检索时可能加权
            docs.append(Document(page_content=chunk_text, metadata=meta))

        if docs:
            sizes = [len(d.page_content) for d in docs]
            print(f"[hierarchical] {len(chunks)} sections → {len(docs)} chunks "
                  f"(min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)//len(sizes)})")
        return docs

    # 递归切分
    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", ". ", "！", "？", "，", ", ", " ", ""],
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            length_function=len, is_separator_regex=False,
        )
        docs = splitter.create_documents([content.text])
        for d in docs:
            d.metadata = {**content.metadata, "chunk_strategy": strategy}
        return docs

    # 语义切分
    if strategy == "semantic":
        paragraphs = [p.strip() for p in content.text.split("\n\n") if p.strip()]
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", ". ", "，", ", ", " ", ""],
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            length_function=len, is_separator_regex=False,
        )
        docs = []
        for para in paragraphs:
            for d in splitter.create_documents([para]):
                d.metadata = {**content.metadata, "chunk_strategy": strategy}
                docs.append(d)
        return docs

    # 句子感知切分
    if strategy == "sentence":
        sentences = _split_into_para_sentences(content.text)
        current = []
        cur_len = 0
        docs = []
        for s in sentences:
            if cur_len + len(s) > chunk_size and current:
                chunk_text = "\n".join(current)
                docs.append(Document(
                    page_content=chunk_text,
                    metadata={**content.metadata, "chunk_strategy": strategy},
                ))
                if chunk_overlap > 0 and len(chunk_text) > chunk_overlap:
                    current = [chunk_text[-chunk_overlap:]]
                    cur_len = chunk_overlap
                else:
                    current = []
                    cur_len = 0
            current.append(s)
            cur_len += len(s)
        if current:
            docs.append(Document(
                page_content="\n".join(current),
                metadata={**content.metadata, "chunk_strategy": strategy},
            ))
        return docs

    return [Document(
        page_content=content.text,
        metadata={**content.metadata, "chunk_strategy": "fallback"},
    )]


def chunk_all(
    contents: list[ParsedContent],
    strategy: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """批量切分"""
    all_docs = []
    for c in contents:
        docs = chunk_content(c, strategy, chunk_size, chunk_overlap)
        all_docs.extend(docs)

    if all_docs:
        sizes = [len(d.page_content) for d in all_docs]
        print(f"[chunker] {len(contents)} 块 → {len(all_docs)} chunks "
              f"(min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)//len(sizes)})")
    return all_docs
