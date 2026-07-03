"""
==============================================================================
badcase.py — Bad Case 记录与分析模块
==============================================================================

让 RAG 系统具备"自我诊断"能力：
  1. 用户在 UI 上给答案打 👎 / 👍
  2. 系统记录完整上下文（问题、检索结果、答案、配置）
  3. 提供分析入口，找出高频失败模式

存储：JSON 文件，简单可读，方便后续导入数据库
==============================================================================
"""

import json
import os
import hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

# 北京时间时区
TZ_CN = timezone(timedelta(hours=8))

DATA_DIR = Path(__file__).parent / "data"
CASE_FILE = DATA_DIR / "bad_cases.json"


def _ensure_data_dir():
    DATA_DIR.mkdir(exist_ok=True)


def _load_all() -> list[dict]:
    """加载全部 Bad Case"""
    _ensure_data_dir()
    if not CASE_FILE.exists():
        return []
    try:
        with open(CASE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def _save_all(cases: list[dict]):
    """保存全部 Bad Case"""
    _ensure_data_dir()
    with open(CASE_FILE, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)


def record_bad_case(
    query: str,
    answer: str,
    retrieved_docs: list,
    feedback: str,           # "bad" or "good"
    search_mode: str = "",
    chunk_size: int = 0,
    note: str = "",
) -> dict:
    """
    记录一条 Bad Case

    参数
    ----------
    query : str
        用户问题
    answer : str
        AI 生成的答案
    retrieved_docs : list
        检索到的相关文档 (Document 对象或 dict)
    feedback : str
        反馈类型: "bad" 或 "good"
    search_mode : str
        当前使用的检索模式（用于分析哪种模式容易出问题）
    chunk_size : int
        当前使用的 chunk 大小
    note : str
        用户补充备注

    返回
    ----------
    dict : 记录的对象
    """
    # 生成唯一 ID（基于 query + answer 的 hash）
    raw = f"{query}|{answer}"
    case_id = hashlib.md5(raw.encode()).hexdigest()[:12]

    # 提取检索来源摘要
    sources = []
    for i, doc in enumerate(retrieved_docs):
        if isinstance(doc, dict):
            content = doc.get("page_content", "")
            meta = doc.get("metadata", {})
        else:
            content = doc.page_content
            meta = doc.metadata

        sources.append({
            "rank": i + 1,
            "source": meta.get("source", "?"),
            "page": meta.get("page", ""),
            "snippet": content[:200].replace("\n", " "),
        })

    case = {
        "id": case_id,
        "timestamp": datetime.now(TZ_CN).strftime("%Y-%m-%d %H:%M:%S"),
        "feedback": feedback,
        "query": query,
        "answer": answer,
        "retrieved_count": len(retrieved_docs),
        "sources": sources,
        "search_mode": search_mode,
        "chunk_size": chunk_size,
        "note": note,
    }

    cases = _load_all()
    cases.append(case)
    _save_all(cases)

    return case


def get_stats() -> dict:
    """获取 Bad Case 统计数据"""
    cases = _load_all()
    bad_cases = [c for c in cases if c["feedback"] == "bad"]
    good_cases = [c for c in cases if c["feedback"] == "good"]

    # 按检索模式分组
    mode_stats = {}
    for c in bad_cases:
        mode = c.get("search_mode", "未知")
        if mode not in mode_stats:
            mode_stats[mode] = 0
        mode_stats[mode] += 1

    # 按 chunk_size 分组
    chunk_stats = {}
    for c in bad_cases:
        cs = c.get("chunk_size", 0)
        key = str(cs) if cs else "未知"
        if key not in chunk_stats:
            chunk_stats[key] = 0
        chunk_stats[key] += 1

    return {
        "total": len(cases),
        "bad_count": len(bad_cases),
        "good_count": len(good_cases),
        "bad_rate": round(len(bad_cases) / len(cases) * 100, 1) if cases else 0,
        "bad_by_mode": mode_stats,
        "bad_by_chunk": chunk_stats,
    }


def get_recent_bad_cases(limit: int = 20) -> list[dict]:
    """获取最近的 Bad Case（仅 negative）"""
    cases = _load_all()
    bad = [c for c in cases if c["feedback"] == "bad"]
    return sorted(bad, key=lambda c: c["timestamp"], reverse=True)[:limit]


def get_all_cases(limit: int = 50) -> list[dict]:
    """获取所有反馈记录（含好坏）"""
    cases = _load_all()
    return sorted(cases, key=lambda c: c["timestamp"], reverse=True)[:limit]


def delete_case(case_id: str) -> bool:
    """删除某条记录"""
    cases = _load_all()
    original_len = len(cases)
    cases = [c for c in cases if c["id"] != case_id]
    if len(cases) < original_len:
        _save_all(cases)
        return True
    return False


def clear_all_cases() -> int:
    """清空所有记录，返回清空的数量"""
    cases = _load_all()
    count = len(cases)
    _save_all([])
    return count
