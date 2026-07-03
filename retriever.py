"""
==============================================================================
retriever.py — 向量检索模块
==============================================================================

这是 RAG 的核心：把文字变成向量 → 存到向量库 → 用查询语义检索

流程：
  1. 加载 Embedding 模型（把文本变成一串数字）
  2. 对每个 chunk 生成向量，存入 ChromaDB
  3. 用户提问时，把问题也变成向量，在库中搜索最相似的 chunk

为什么用 ChromaDB？
  - 轻量级，纯 Python，零配置
  - 本地运行，不需要搭服务
  - 自动持久化到磁盘
==============================================================================
"""

import os
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# 向量库持久化路径
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "data", "chroma_db")

# ========== Reranker 延迟加载 ==========
# 首次调用才加载模型，避免启动时拖慢 Streamlit
_reranker = None
_reranker_model_name = "BAAI/bge-reranker-v2-m3"


def _get_reranker():
    """懒加载 BGE Reranker 模型（首次下载约 1.5GB）"""
    global _reranker
    if _reranker is None:
        from FlagEmbedding import FlagReranker
        print(f"[reranker] 加载模型: {_reranker_model_name}（首次运行会下载 ~1.5GB）")
        _reranker = FlagReranker(
            _reranker_model_name,
            use_fp16=True,  # 半精度，省内存
        )
    return _reranker


def get_embeddings():
    """
    获取 Embedding 模型，支持三种模式（通过 EMBEDDING_MODE 环境变量切换）：

    - "local" (默认，适合 DeepSeek): 本地 HuggingFace 模型，免费，CPU 可跑
    - "openai": OpenAI / 硅基流动等兼容接口
    - 未设置 EMBEDDING_MODE 但有 OPENAI_BASE_URL: 尝试用 chat 接口的 embedding

    本地模型推荐：
      BAAI/bge-small-zh-v1.5   → 小，快，中文好（默认）
      BAAI/bge-large-zh-v1.5  → 大，更准，需要更多内存
    """
    mode = os.getenv("EMBEDDING_MODE", "local")

    if mode == "local":
        model_name = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
        print(f"[retriever] 使用本地 Embedding 模型: {model_name} (首次运行会自动下载 ~100MB)")
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    # OpenAI 兼容模式
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    base_url = os.getenv("OPENAI_BASE_URL", None)

    if base_url:
        return OpenAIEmbeddings(model=model, base_url=base_url)
    return OpenAIEmbeddings(model=model)


def build_index(chunks: list[Document], collection_name: str = "my_knowledge_base"):
    """
    构建向量索引

    参数
    ----------
    chunks : list[Document]
        chunker 切分后的文档块列表
    collection_name : str
        知识库名称（支持多个知识库）

    返回
    ----------
    retriever : 可调用的检索器对象
    """
    embeddings = get_embeddings()
    chunk_count = len(chunks)

    print(f"[retriever] Embedding 模型: {os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')}")
    print(f"[retriever] 正在向量化 {chunk_count} 个 chunk...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    print(f"[retriever] 向量索引构建完成！存储位置: {CHROMA_PERSIST_DIR}")
    return vectorstore.as_retriever()


def add_to_index(chunks: list[Document], collection_name: str = "my_knowledge_base"):
    """
    追加文档到已有索引（不覆盖）

    参数
    ----------
    chunks : list[Document]
        新文档的 chunk 列表
    collection_name : str
        知识库名称

    返回
    ----------
    retriever : 可调用的检索器对象
    """
    embeddings = get_embeddings()
    chunk_count = len(chunks)

    print(f"[retriever] 追加 {chunk_count} 个 chunk 到索引...")

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    # 检查是否已有数据，如果没有则新建；如果有则追加
    try:
        existing_count = vectorstore._collection.count()
        if existing_count > 0:
            vectorstore.add_documents(chunks)
            print(f"[retriever] 追加完成！总 chunk: {existing_count} → {existing_count + chunk_count}")
        else:
            vectorstore = Chroma.from_documents(
                documents=chunks, embedding=embeddings,
                collection_name=collection_name,
                persist_directory=CHROMA_PERSIST_DIR,
            )
            print(f"[retriever] 新建索引，共 {chunk_count} 个 chunk")
    except Exception:
        vectorstore = Chroma.from_documents(
            documents=chunks, embedding=embeddings,
            collection_name=collection_name,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        print(f"[retriever] 新建索引，共 {chunk_count} 个 chunk")

    return vectorstore.as_retriever()


def load_existing_index(collection_name: str = "my_knowledge_base"):
    """
    加载已有的向量索引（不需要重复构建）

    参数
    ----------
    collection_name : str
        知识库名称

    返回
    ----------
    retriever 或 None（如果索引不存在）
    """
    embeddings = get_embeddings()

    try:
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        return vectorstore.as_retriever()
    except Exception:
        return None


def clear_index(collection_name: str = "my_knowledge_base"):
    """
    清空索引

    参数
    ----------
    collection_name : str
        知识库名称
    """
    embeddings = get_embeddings()
    try:
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        ids = vectorstore._collection.get()["ids"]
        if ids:
            vectorstore._collection.delete(ids=ids)
            print(f"[retriever] 已清空索引，删除了 {len(ids)} 条记录")
        else:
            print("[retriever] 索引已为空")
    except Exception as e:
        print(f"[retriever] 清空失败: {e}")


def get_index_count(collection_name: str = "my_knowledge_base") -> int:
    """
    获取索引中的 chunk 数量

    参数
    ----------
    collection_name : str
        知识库名称

    返回
    ----------
    int : chunk 总数，如果索引不存在返回 0
    """
    embeddings = get_embeddings()
    try:
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        return vectorstore._collection.count()
    except Exception:
        return 0


def retrieve(
    query: str,
    retriever,
    top_k: int = 5,
) -> list[Document]:
    """
    执行检索：从向量库中找到与 query 最相似的 top_k 个 chunk

    参数
    ----------
    query : str
        用户的问题
    retriever :
        build_index 或 load_existing_index 返回的检索器
    top_k : int
        返回多少个最相关的 chunk

    返回
    ----------
    list[Document] : 最相关的文档块，按相似度降序排列
    """
    docs = retriever.invoke(query)[:top_k]

    print(f"[retriever] 查询: \"{query[:80]}{'...' if len(query) > 80 else ''}\"")
    print(f"[retriever] 找到 {len(docs)} 个相关 chunk")

    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        preview = doc.page_content[:60].replace("\n", " ")
        print(f"  #{i+1} [{source} p{page}] {preview}...")

    return docs


# ==========================================================================
# 混合检索：BM25（关键词） + 向量（语义）
# ==========================================================================

def _tokenize_chinese(text: str) -> list[str]:
    """
    简易中文分词：按单字 + 双字组合切分
    对 BM25 来说，bigram 比单字效果更好，且无需 jieba 依赖
    """
    text = text.strip()
    tokens = []
    # 双字组合（bigram）
    for i in range(len(text) - 1):
        bigram = text[i:i + 2]
        if not bigram.isspace():
            tokens.append(bigram)
    # 也加上单字，避免漏掉关键单字
    for ch in text:
        if not ch.isspace():
            tokens.append(ch)
    return tokens


def _build_bm25_index(vectorstore: Chroma) -> tuple[BM25Okapi, list[Document]]:
    """从 ChromaDB 加载全部文档，构建 BM25 索引"""
    data = vectorstore._collection.get(include=["documents", "metadatas"])
    docs = []
    corpus = []

    for text, meta in zip(data["documents"], data["metadatas"]):
        docs.append(Document(page_content=text, metadata=meta))
        corpus.append(_tokenize_chinese(text))

    bm25 = BM25Okapi(corpus)
    print(f"[retriever] BM25 索引构建完成: {len(docs)} 个文档")
    return bm25, docs


def _rrf_fusion(
    results_a: list[tuple[Document, float]],
    results_b: list[tuple[Document, float]],
    top_k: int,
    k: int = 60,
) -> list[Document]:
    """
    Reciprocal Rank Fusion — 融合两路检索结果

    公式: score(d) = Σ 1/(k + rank_i)
    其中 rank_i 是文档 d 在第 i 路检索中的排名（从 1 开始）
    """
    chunk_scores: dict[int, float] = {}
    chunk_docs: dict[int, Document] = {}

    for rank, (doc, _) in enumerate(results_a):
        cid = doc.metadata.get("chunk_id", hash(doc.page_content))
        chunk_scores[cid] = chunk_scores.get(cid, 0) + 1.0 / (k + rank + 1)
        chunk_docs[cid] = doc

    for rank, (doc, _) in enumerate(results_b):
        cid = doc.metadata.get("chunk_id", hash(doc.page_content))
        chunk_scores[cid] = chunk_scores.get(cid, 0) + 1.0 / (k + rank + 1)
        chunk_docs[cid] = doc

    sorted_ids = sorted(chunk_scores, key=chunk_scores.get, reverse=True)
    return [chunk_docs[cid] for cid in sorted_ids[:top_k]]


def get_vectorstore(collection_name: str = "my_knowledge_base") -> Chroma:
    """获取 ChromaDB vectorstore 对象（非 retriever）"""
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def hybrid_retrieve(
    query: str,
    collection_name: str = "my_knowledge_base",
    top_k: int = 5,
) -> list[Document]:
    """
    混合检索：BM25 关键词 + 向量语义，用 RRF 融合排序

    优势：
    - BM25 擅长精确匹配（术语、编号、人名）
    - 向量检索擅长语义匹配（同义词、段落主题）
    - RRF 自动融合，无需手动调权重

    参数
    ----------
    query : str
        用户问题
    collection_name : str
        知识库名称
    top_k : int
        返回数量

    返回
    ----------
    list[Document] : 融合排序后的相关文档
    """
    vectorstore = get_vectorstore(collection_name)

    # 1. 向量检索（多取一些候选，留给 RRF 融合空间）
    vec_candidates = top_k * 2
    vec_results = vectorstore.similarity_search_with_score(query, k=vec_candidates)
    print(f"[hybrid] 向量检索完成: {len(vec_results)} 条")

    # 2. BM25 关键词检索
    bm25, all_docs = _build_bm25_index(vectorstore)
    tokenized_query = _tokenize_chinese(query)
    bm25_scores = bm25.get_scores(tokenized_query)

    # 取 top-N BM25 结果
    bm25_candidates = top_k * 2
    ranked_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[:bm25_candidates]
    bm25_results = [(all_docs[i], bm25_scores[i]) for i in ranked_indices]
    print(f"[hybrid] BM25 检索完成: {len(bm25_results)} 条")

    # 3. RRF 融合
    fused = _rrf_fusion(vec_results, bm25_results, top_k)
    print(f"[hybrid] RRF 融合完成 → {len(fused)} 条最终结果")

    return fused


# ==========================================================================
# Reranker 重排序
# ==========================================================================

def rerank(
    query: str,
    candidates: list[Document],
    top_k: int,
) -> list[Document]:
    """
    用 BGE-Reranker 对候选文档做精准重排序

    Reranker 是 cross-encoder 架构：把 (query, doc) 成对输入，
    输出一个精确的相关性分数。比 embedding 余弦相似度准确得多。

    流程：
      初检索（top_k * 3）→ Reranker 打分 → 取最终 top_k

    参数
    ----------
    query : str
        用户问题
    candidates : list[Document]
        初检索返回的候选文档（建议 3x top_k）
    top_k : int
        最终返回数量

    返回
    ----------
    list[Document] : 重排序后的 top_k 文档
    """
    if len(candidates) <= top_k:
        return candidates

    reranker = _get_reranker()

    # 构造 (query, doc) 对
    pairs = [[query, doc.page_content] for doc in candidates]
    scores = reranker.compute_score(pairs, normalize=True)

    # 按分数降序排列
    if isinstance(scores, float):
        scores = [scores]
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

    print(f"[reranker] 重排序: {len(candidates)} → {top_k} 条")
    print(f"[reranker] 最高分: {ranked[0][1]:.3f}, 最低分: {ranked[-1][1]:.3f}")

    return [doc for doc, score in ranked[:top_k]]


def hybrid_retrieve_with_rerank(
    query: str,
    collection_name: str = "my_knowledge_base",
    top_k: int = 5,
) -> list[Document]:
    """
    混合检索 + Reranker：完整的高精度检索管线

    流程：
      1. BM25 + 向量混合检索 → 初筛 top_k * 3 候选
      2. BGE-Reranker 重排序 → 精确 top_k
    """
    candidates = hybrid_retrieve(query, collection_name, top_k=top_k * 3)
    return rerank(query, candidates, top_k)


# ==========================================================================
# 检索质量检测（方案 B：相关性阈值）
# ==========================================================================

# 相关性阈值（用 Embedding 余弦相似度衡量）
# - >= 0.55: 合格 — 检索内容很可能相关
# - 0.35~0.55: 低质量 — 可能只匹配到关键词，内容不精确
# - < 0.35: 不相关 — 检索结果几乎是噪音
RELEVANCE_THRESHOLD_GOOD = 0.55
RELEVANCE_THRESHOLD_LOW  = 0.35


def check_retrieval_quality(query: str, docs: list[Document]) -> dict:
    """
    检测检索结果的质量

    用 Embedding 模型计算 query 与每个 doc 的余弦相似度，
    根据最高分和平均分判断检索质量。

    参数
    ----------
    query : str
        用户问题
    docs : list[Document]
        检索返回的文档列表

    返回
    ----------
    dict : {
        "score_max": float,       # 最高相似度
        "score_avg": float,       # 平均相似度
        "level": "good"|"low"|"bad",  # 质量等级
        "warning": str | None,    # 警告信息
        "thresholds": (low, high),# 分数阈值
    }
    """
    if not docs:
        return {
            "score_max": 0, "score_avg": 0,
            "level": "bad",
            "warning": "未检索到任何结果",
            "thresholds": (RELEVANCE_THRESHOLD_LOW, RELEVANCE_THRESHOLD_GOOD),
        }

    embeddings = get_embeddings()

    # 用 Embedding 模型计算 query-doc 余弦相似度
    scores = []
    for doc in docs:
        try:
            q_emb = embeddings.embed_query(query)
            d_emb = embeddings.embed_query(doc.page_content)
            # 余弦相似度
            sim = float(np.dot(q_emb, d_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(d_emb) + 1e-8))
            scores.append(sim)
        except Exception:
            scores.append(0.5)  # 兜底

    max_score = max(scores) if scores else 0
    avg_score = sum(scores) / len(scores) if scores else 0

    # 判定等级
    if max_score >= RELEVANCE_THRESHOLD_GOOD:
        level = "good"
        warning = None
    elif max_score >= RELEVANCE_THRESHOLD_LOW:
        level = "low"
        warning = (
            f"⚠️ 检索质量偏低（最高相似度 {max_score:.1%}）。"
            "参考资料可能与问题**仅关键词匹配**但内容不精确，请谨慎对待回答。"
        )
    else:
        level = "bad"
        warning = (
            f"❌ 检索质量差（最高相似度 {max_score:.1%}）。"
            "参考资料与问题**很可能不相关**，答案可能是编造的，建议换种方式提问或补充相关文档。"
        )

    return {
        "score_max": round(max_score, 4),
        "score_avg": round(avg_score, 4),
        "level": level,
        "warning": warning,
        "thresholds": (RELEVANCE_THRESHOLD_LOW, RELEVANCE_THRESHOLD_GOOD),
        "per_doc": [round(s, 4) for s in scores],
    }
