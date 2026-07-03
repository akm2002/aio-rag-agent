"""
==============================================================================
app.py — RAG 知识库管理平台（企业版）
==============================================================================
启动方式：
    streamlit run app.py

功能模块：
    1. Dashboard     — 首页总览，关键指标
    2. 知识库管理    — 文档上传、索引管理
    3. 智能问答      — 对话式检索问答
    4. 检索配置      — 切分参数、检索模式调优
    5. Bad Case 分析 — 反馈记录与失败模式分析
==============================================================================
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# ===== 页面配置 =====
st.set_page_config(
    page_title="RAG 知识库管理平台",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===== 专业 CSS 样式 =====
st.html("""
<style>
    /* ========== 全局 ========== */
    .stApp { background: #f5f7fa; }

    /* ========== 侧边栏 ========== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1923 0%, #1a2e44 100%);
        padding-top: 0;
    }
    [data-testid="stSidebar"] * {
        color: #e0e6ed !important;
    }
    [data-testid="stSidebar"] h1 { color: #ffffff !important; font-size: 1.3rem; }
    [data-testid="stSidebar"] h2 { color: #8899aa !important; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; }
    [data-testid="stSidebar"] .stButton > button {
        background: transparent !important;
        border: 1px solid #2a3f55 !important;
        color: #c0c8d0 !important;
        border-radius: 6px;
        text-align: left;
        padding: 0.5rem 1rem;
        width: 100%;
        font-size: 0.85rem;
        transition: all 0.2s;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255,255,255,0.06) !important;
        border-color: #4a6fa5 !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] .stButton > button:has-text("📊 首页仪表盘"),
    [data-testid="stSidebar"] .stButton > button:has-text("📂 知识库管理"),
    [data-testid="stSidebar"] .stButton > button:has-text("💬 智能问答"),
    [data-testid="stSidebar"] .stButton > button:has-text("⚙️ 检索配置"),
    [data-testid="stSidebar"] .stButton > button:has-text("🔬 Bad Case分析") {
        background: rgba(255,255,255,0.08) !important;
        border: none !important;
        padding: 0.7rem 1rem;
        margin: 2px 0;
    }

    /* ========== Dashboard 卡片 ========== */
    .metric-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        border: 1px solid #e8ecf0;
        transition: box-shadow 0.2s;
    }
    .metric-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
    .metric-card .label { font-size: 0.78rem; color: #8896a4; text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #1a2e44; margin: 0.3rem 0; }
    .metric-card .sub   { font-size: 0.8rem; color: #a0aab4; }

    /* ========== 状态徽标 ========== */
    .badge { display: inline-block; padding: 2px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
    .badge-green  { background: #e6f4ea; color: #137333; }
    .badge-red    { background: #fce8e6; color: #c5221f; }
    .badge-orange { background: #fef7e0; color: #b06000; }
    .badge-blue   { background: #e8f0fe; color: #1967d2; }

    /* ========== 页面标题 ========== */
    .page-title { font-size: 1.5rem; font-weight: 700; color: #1a2e44; margin-bottom: 0.3rem; }
    .page-subtitle { font-size: 0.85rem; color: #8896a4; margin-bottom: 1.5rem; }

    /* ========== 表格 ========== */
    .stTable { border-radius: 8px; overflow: hidden; }

    /* ========== 分割线 ========== */
    hr { border-color: #e8ecf0; margin: 1rem 0; }
</style>
""")

# ===== 导入自定义模块 =====
from loader import load_file
from retriever import (
    add_to_index, load_existing_index, retrieve,
    hybrid_retrieve, hybrid_retrieve_with_rerank,
    clear_index, get_index_count,
    check_retrieval_quality,
)
from generator import generate_answer
from badcase import record_bad_case, get_stats, get_recent_bad_cases, get_all_cases, clear_all_cases
from prompt_manager import (
    load_templates, save_templates, get_template_names, get_template_by_name,
    add_template, update_template, delete_template, rename_template,
    match_template,
)


# ===== Session State 初始化 =====
DEFAULTS = {
    "page": "dashboard",
    "indexed_files": [],
    "total_chunks": 0,
    "chat_history": [],
    "retriever_ready": False,
    "feedback_state": None,
    "query_count_today": 0,
    "edit_prompt": None,
    "force_prompt_template": None,
}
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ===== 侧边栏：导航 =====
with st.sidebar:
    st.title("📚 RAG 平台")
    st.caption("知识库检索增强生成系统")

    st.divider()

    # 导航按钮
    nav_items = [
        ("📊 首页仪表盘",   "dashboard"),
        ("📂 知识库管理",   "kb_manage"),
        ("💬 智能问答",     "chat"),
        ("⚙️ 检索配置",     "settings"),
        ("📝 Prompt 管理",  "prompts"),
        ("🔬 Bad Case分析", "badcase"),
    ]

    for label, page_key in nav_items:
        active = (st.session_state.page == page_key)
        btn_style = "primary" if active else "secondary"
        if st.button(label, key=f"nav_{page_key}", use_container_width=True, type=btn_style):
            st.session_state.page = page_key
            st.rerun()

    st.divider()

    # API 状态
    api_key = os.getenv("OPENAI_API_KEY")
    st.caption("🔑 API 状态")
    if api_key:
        masked = api_key[:8] + "..." + api_key[-4:]
        st.success(f"✅ {masked}")
        st.caption(f"模型: {os.getenv('MODEL_NAME', 'deepseek-chat')}")
    else:
        st.error("⚠️ 未配置")

    st.divider()
    st.caption("v2.0 · Enterprise Edition")


# ============================================================================
# 页面 1：仪表盘
# ============================================================================
def render_dashboard():
    st.markdown('<p class="page-title">📊 首页仪表盘</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">知识库运行概览与关键指标</p>', unsafe_allow_html=True)

    # === 顶部指标卡 ===
    stats = get_stats()
    actual_count = get_index_count()
    file_count = len(st.session_state.indexed_files)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">📄 已索引文件</div>
            <div class="value">{file_count}</div>
            <div class="sub">文档数</div>
        </div>
        ''', unsafe_allow_html=True)

    with col2:
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">🧩 向量块</div>
            <div class="value">{actual_count}</div>
            <div class="sub">Chunk 总数</div>
        </div>
        ''', unsafe_allow_html=True)

    with col3:
        status_class = "badge-green" if st.session_state.retriever_ready else "badge-orange"
        status_text = "就绪" if st.session_state.retriever_ready else "待配置"
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">🟢 系统状态</div>
            <div class="value"><span class="badge {status_class}">{status_text}</span></div>
            <div class="sub">检索服务</div>
        </div>
        ''', unsafe_allow_html=True)

    with col4:
        bad_rate = stats["bad_rate"]
        rate_class = "badge-green" if bad_rate < 20 else ("badge-orange" if bad_rate < 50 else "badge-red")
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">🎯 Bad Case 率</div>
            <div class="value"><span class="badge {rate_class}">{bad_rate}%</span></div>
            <div class="sub">{stats["bad_count"]}/{stats["total"]} 条反馈</div>
        </div>
        ''', unsafe_allow_html=True)

    st.divider()

    # === 中部：双栏 ===
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("📋 最近反馈")
        all_cases = get_all_cases(limit=8)
        if all_cases:
            for case in all_cases:
                emoji = "❌" if case["feedback"] == "bad" else "✅"
                st.markdown(
                    f"{emoji} **Q:** {case['query'][:60]}  "
                    f"`{case.get('search_mode', '?')}` "
                    f"`{case.get('chunk_size', '?')}ch` "
                    f"— {case['timestamp']}"
                )
                if case["feedback"] == "bad" and case.get("note"):
                    st.caption(f"     📝 {case['note']}")
        else:
            st.info("暂无反馈数据。开始提问后可在智能问答页点 👍👎 收集反馈。")

    with col_right:
        st.subheader("🔧 快捷操作")
        if st.button("📂 上传文档", use_container_width=True):
            st.session_state.page = "kb_manage"
            st.rerun()
        if st.button("💬 开始问答", use_container_width=True, disabled=not st.session_state.retriever_ready):
            st.session_state.page = "chat"
            st.rerun()
        if st.button("⚙️ 调整配置", use_container_width=True):
            st.session_state.page = "settings"
            st.rerun()

    # === 底部：管道说明 ===
    with st.expander("📖 管道说明", expanded=False):
        cols = st.columns(5)
        steps = [
            ("📄 文档加载", "PDF/TXT/MD/DOCX 提取纯文本"),
            ("✂️ 文本切分", "递归/语义切分为合适大小的块"),
            ("🧮 向量化", "文本 → Embedding → ChromaDB"),
            ("🔍 混合检索", "BM25 + 向量语义 + Reranker"),
            ("✍️ LLM 生成", "检索上下文 + 提示词 → 答案"),
        ]
        for i, (title, desc) in enumerate(steps):
            with cols[i]:
                st.markdown(f"**{title}**")
                st.caption(desc)
                if i < 4:
                    st.markdown("↓")


# ============================================================================
# 页面 2：知识库管理
# ============================================================================
def render_kb_manage():
    st.markdown('<p class="page-title">📂 知识库管理</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">文档上传、索引管理与状态查看</p>', unsafe_allow_html=True)

    # === 上排：上传区 + 状态卡 ===
    col_upload, col_status = st.columns([2, 1])

    with col_upload:
        st.subheader("📤 上传文档")
        uploaded_files = st.file_uploader(
            "拖拽或点击上传 — 支持 PDF / TXT / MD / DOCX",
            type=["pdf", "txt", "md", "docx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            new_files = [f for f in uploaded_files if f.name not in st.session_state.indexed_files]

            if new_files:
                total_files = len(new_files)
                # 进度分 3 阶段：保存(10%) + 解析切分(50%) + 向量化(40%)
                new_chunks_all = []

                for idx, f in enumerate(new_files):
                    # --- 阶段 1：保存 ---
                    base_pct = idx / total_files
                    progress = st.progress(base_pct, text=f"📥 保存: {f.name}")
                    save_path = Path(__file__).parent / "data" / f.name
                    save_path.parent.mkdir(exist_ok=True)
                    with open(save_path, "wb") as fw:
                        fw.write(f.getbuffer())

                    # --- 阶段 2：解析 + 切分（pipeline 内置） ---
                    progress.progress(base_pct + 0.4 / total_files, text=f"📖 解析+切分: {f.name}")
                    chunks = load_file(
                        str(save_path),
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        chunk_strategy=chunk_strategy,
                    )
                    new_chunks_all.extend(chunks)
                    st.session_state.indexed_files.append(f.name)

                    progress.progress(base_pct + 0.5 / total_files, text=f"✅ {f.name} 完成")

                # --- 阶段 3：向量化 ---
                if new_chunks_all:
                    total_chunks = len(new_chunks_all)
                    st.info(f"开始向量化 {total_chunks} 个 chunk（首次可能需下载 Embedding 模型 ~100MB）...")
                    add_to_index(new_chunks_all)
                    st.session_state.total_chunks = get_index_count()
                    st.session_state.retriever_ready = True

                st.success(f"🎉 已索引 {len(new_files)} 个文件，累计 {st.session_state.total_chunks} 个 chunk")
                st.rerun()
            else:
                st.info("所选文件已全部索引")

    with col_status:
        st.subheader("📊 索引概况")
        actual_count = get_index_count()
        st.metric("向量块总数", actual_count)
        st.metric("已索引文件", len(st.session_state.indexed_files))
        if st.session_state.indexed_files:
            avg_chunks = actual_count // max(len(st.session_state.indexed_files), 1)
            st.caption(f"平均 {avg_chunks} chunks / 文件")

    st.divider()

    # === 文件清单表格 ===
    st.subheader("📋 已索引文件清单")
    if st.session_state.indexed_files:
        file_data = []
        for i, fn in enumerate(st.session_state.indexed_files):
            path = Path(__file__).parent / "data" / fn
            size_kb = round(path.stat().st_size / 1024, 1) if path.exists() else "?"
            file_data.append({
                "#": i + 1,
                "文件名": fn,
                "类型": fn.rsplit(".", 1)[-1].upper() if "." in fn else "?",
                "大小(KB)": size_kb,
            })
        st.table(file_data)
    else:
        st.info("暂无文件，请上传文档")

    # === 操作区 ===
    st.divider()
    st.subheader("🔧 管理操作")
    col_op1, col_op2, col_op3 = st.columns(3)
    with col_op1:
        if st.button("🗑️ 清空知识库", use_container_width=True, type="secondary"):
            clear_index()
            st.session_state.indexed_files = []
            st.session_state.total_chunks = 0
            st.session_state.retriever_ready = False
            st.session_state.chat_history = []
            st.success("知识库已清空")
            st.rerun()
    with col_op2:
        st.caption("清空后需重新上传文档")


# ============================================================================
# 页面 3：智能问答
# ============================================================================
def render_chat():
    st.markdown('<p class="page-title">💬 智能问答</p>', unsafe_allow_html=True)

    # 状态栏
    if st.session_state.retriever_ready:
        file_n = len(st.session_state.indexed_files)
        chunk_n = st.session_state.total_chunks
        st.markdown(
            f'<span class="badge badge-green">● 在线</span> '
            f'{file_n} 文件 · {chunk_n} chunks',
            unsafe_allow_html=True,
        )
    else:
        st.warning("⚠️ 知识库为空，请先在 [📂 知识库管理] 页面上传文档")

    st.divider()

    # === 聊天历史 ===
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # === 输入区 ===
    query = st.chat_input("输入你的问题，按 Enter 发送...")

    if query:
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            # 检索
            with st.spinner("🔍 检索相关知识..."):
                if search_mode == "混合 + Reranker":
                    docs = hybrid_retrieve_with_rerank(query, top_k=top_k)
                elif "混合" in search_mode:
                    docs = hybrid_retrieve(query, top_k=top_k)
                else:
                    retriever = load_existing_index()
                    docs = retrieve(query, retriever, top_k=top_k)

            if not docs:
                st.warning("未找到相关内容")
            else:
                # 检索质量检测
                quality = check_retrieval_quality(query, docs)

                # 生成
                with st.spinner("✍️ 生成答案..."):
                    answer, match_info = generate_answer(
                        query, docs,
                        chat_history=st.session_state.chat_history[-6:],
                        force_template=st.session_state.get("force_prompt_template"),
                    )
                st.markdown(answer)

                # 检索质量警告
                if quality["level"] != "good":
                    if quality["level"] == "bad":
                        st.error(quality["warning"])
                    else:
                        st.warning(quality["warning"])
                    st.caption(
                        f"检索质量: 最高 {quality['score_max']:.1%} · "
                        f"平均 {quality['score_avg']:.1%} · "
                        f"阈值 {quality['thresholds'][0]:.0%}/{quality['thresholds'][1]:.0%}"
                    )

                # 透出 Prompt 匹配信息
                template_name = match_info.get("name", "?")
                template_score = match_info.get("score", 0)
                st.caption(f"📝 Prompt 模板: `{template_name}` (匹配度 {template_score:.0%})")

                # 检索来源
                with st.expander("🔎 检索来源", expanded=False):
                    for i, doc in enumerate(docs):
                        source = doc.metadata.get("source", "?")
                        page = doc.metadata.get("page", "")
                        pi = f" · 第{page}页" if page else ""
                        img_path = doc.metadata.get("image_path", "")

                        st.markdown(f"**参考 {i+1}** · `{source}`{pi}")
                        st.text(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))

                        # 图片展示
                        if img_path:
                            full_path = Path(__file__).parent / img_path
                            if full_path.exists():
                                st.image(str(full_path), width=260, caption=f"📷 {img_path}")

                        st.divider()

                # 反馈按钮
                col_fb1, col_fb2, col_fb3 = st.columns([1, 1, 6])
                msg_idx = len(st.session_state.chat_history)
                with col_fb1:
                    if st.button("👍 正确", key=f"good_{msg_idx}"):
                        record_bad_case(
                            query=query, answer=answer, retrieved_docs=docs,
                            feedback="good", search_mode=search_mode, chunk_size=chunk_size,
                        )
                        st.toast("✅ 已记录")
                with col_fb2:
                    if st.button("👎 有误", key=f"bad_{msg_idx}"):
                        st.session_state.feedback_state = {
                            "query": query, "answer": answer, "docs": docs,
                            "mode": search_mode, "chunk_size": chunk_size,
                        }
                        st.rerun()

                # Bad Case 备注
                if isinstance(st.session_state.feedback_state, dict):
                    with st.container(border=True):
                        st.caption("📝 反馈详情")
                        note = st.text_area("哪里有问题？", placeholder="例如：答案不完整、引用来错...", key="bc_note")
                        c1, c2 = st.columns(2)
                        with c1:
                            if st.button("💾 保存", use_container_width=True):
                                fb = st.session_state.feedback_state
                                record_bad_case(
                                    query=fb["query"], answer=fb["answer"],
                                    retrieved_docs=fb["docs"], feedback="bad",
                                    search_mode=fb["mode"], chunk_size=fb["chunk_size"],
                                    note=note,
                                )
                                st.session_state.feedback_state = None
                                st.toast("🔬 Bad Case 已保存")
                                st.rerun()
                        with c2:
                            if st.button("取消", use_container_width=True):
                                st.session_state.feedback_state = None
                                st.rerun()

        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.session_state.query_count_today += 1


# ============================================================================
# 页面 4：检索配置
# ============================================================================
def render_settings():
    st.markdown('<p class="page-title">⚙️ 检索配置</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">调整切分参数与检索策略以优化效果</p>', unsafe_allow_html=True)

    # === 配置区：双栏 ===
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("✂️ 文档切分")

        chunk_strategy = st.selectbox(
            "切分策略",
            ["recursive", "sentence", "semantic"],
            index=0,
            key="cfg_chunk_strategy",
            format_func=lambda s: {
                "recursive": "递归切分（默认，快）",
                "sentence":  "句子感知（不破坏句子完整性）",
                "semantic":  "语义切分（段落优先）",
            }.get(s, s),
        )
        st.caption({
            "recursive": "按分隔符优先级逐级切，适合绝大多数场景",
            "sentence":  "先分句再贪心合并，表格/代码块不拆散",
            "semantic":  "先按空行拆段落再递归切，适合结构清晰的文档",
        }.get(chunk_strategy, ""))

        st.caption("")
        chunk_size = st.select_slider(
            "Chunk 大小（字符数）",
            options=[256, 512, 800, 1024, 1536, 2048],
            value=800,
            key="cfg_chunk_size",
        )
        chunk_overlap = st.slider(
            "Chunk 重叠（字符数）",
            0, 300, 150, 50,
            key="cfg_chunk_overlap",
        )
        st.caption(f"≈ {chunk_size // 2}~{chunk_size} 中文字 / chunk · {chunk_overlap}ch 重叠")
        st.warning("⚠️ 切分参数影响向量化结果，修改后需**重新上传文档**才生效")

        st.caption("")
        st.markdown("""
        **为什么需要重建？**  
        文档切分发生在向量化之前。改 chunk size 意味着每个块的
        内容和向量都变了，必须重新切分 + 重新编码才能生效。
        """)

    with col2:
        st.subheader("🔍 检索策略")

        search_mode = st.radio(
            "检索模式",
            ["仅向量", "混合检索 (向量 + BM25)", "混合 + Reranker"],
            index=0,
            key="cfg_search_mode",
        )
        top_k = st.slider(
            "返回数量 (top_k)",
            1, 10, 5,
            key="cfg_top_k",
        )
        st.caption("检索返回的相关文档块数量")
        st.success("🚀 检索模式**即时切换**，无需重建索引")
        st.caption("")
        st.markdown("""
        **为什么不用重建？**  
        三种模式共用同一个向量库，区别只在于读库的算法：
        - 检索模式 = 怎么问（运行时）
        - 文档切分 = 怎么存（构建时）
        """)

    st.divider()

    # === Prompt 模板选择 ===
    st.subheader("📝 Prompt 模板")
    template_names = ["自动匹配"] + get_template_names()

    selected = st.selectbox(
        "选择 Prompt 模板",
        template_names,
        index=0,
        key="cfg_prompt_template",
        help="自动匹配 = 根据问题语义自动选择最合适的模板；手动锁定 = 固定使用某个模板",
    )
    if selected == "自动匹配":
        st.session_state.force_prompt_template = None
        st.success("🤖 自动匹配 — 根据问题语义选择最优 Prompt")
    else:
        st.session_state.force_prompt_template = selected
        st.info(f"🔒 已锁定: {selected} — 所有问题都使用此模板")

    st.divider()

    # === 模式说明 ===
    st.subheader("📖 检索模式详解")
    mode_data = [
        ("仅向量", "速度快", "纯语义相似度匹配，适合短文本", "专有名词、编号等精确匹配较弱"),
        ("混合检索", "精度高", "BM25关键词 + 向量语义双路融合", "速度略慢于纯向量"),
        ("混合 + Reranker", "精度最高", "混合检索后 BGE-Reranker 精排", "最慢，首次需下载 1.5GB 模型"),
    ]
    cols = st.columns(3)
    for i, (name, tag, desc, weakness) in enumerate(mode_data):
        with cols[i]:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(f"`{tag}`")
                st.markdown(f"✅ {desc}")
                st.markdown(f"⚠️ {weakness}")

    st.divider()

    # === 实验提示 ===
    st.subheader("🧪 实验建议")
    st.markdown("""
    1. **先粗后细** — 从默认 800 字符起步，极端场景（超长文档）再用大 chunk
    2. **同问对比** — 同一个问题分别用三种检索模式对比答案质量
    3. **看引用源** — 不只是看答案，点击「检索来源」检查 chunk 是否真的相关
    4. **收集反馈** — 在问答页点 👎 记录 Bad Case，回来看分析
    """)


# ============================================================================
# 页面 5：Bad Case 分析
# ============================================================================
def render_badcase():
    st.markdown('<p class="page-title">🔬 Bad Case 分析</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">反馈记录、失败模式统计与根因分析</p>', unsafe_allow_html=True)

    stats = get_stats()
    recent = get_recent_bad_cases(limit=20)

    # === 顶部统计卡 ===
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">📊 总反馈</div>
            <div class="value">{stats["total"]}</div>
            <div class="sub">含正负样本</div>
        </div>
        ''', unsafe_allow_html=True)

    with col2:
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">❌ Bad Cases</div>
            <div class="value">{stats["bad_count"]}</div>
            <div class="sub">回答有误的记录</div>
        </div>
        ''', unsafe_allow_html=True)

    with col3:
        rate = stats["bad_rate"]
        rc = "badge-green" if rate < 20 else ("badge-orange" if rate < 50 else "badge-red")
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">📈 Bad Rate</div>
            <div class="value"><span class="badge {rc}">{rate}%</span></div>
            <div class="sub">回答错误率</div>
        </div>
        ''', unsafe_allow_html=True)

    with col4:
        st.markdown(f'''
        <div class="metric-card">
            <div class="label">✅ 好评</div>
            <div class="value">{stats["good_count"]}</div>
            <div class="sub">回答正确的记录</div>
        </div>
        ''', unsafe_allow_html=True)

    st.divider()

    # === 中部分布 ===
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("按检索模式")
        if stats["bad_by_mode"]:
            for mode, count in sorted(stats["bad_by_mode"].items(), key=lambda x: x[1], reverse=True):
                bar = "█" * min(count, 30)
                st.markdown(f"`{mode}`  {bar} **{count}**")
        else:
            st.caption("暂无数据")

    with col_right:
        st.subheader("按 Chunk Size")
        if stats["bad_by_chunk"]:
            for cs, count in sorted(stats["bad_by_chunk"].items(), key=lambda x: x[1], reverse=True):
                bar = "█" * min(count, 30)
                st.markdown(f"`{cs}ch`  {bar} **{count}**")
        else:
            st.caption("暂无数据")

    st.divider()

    # === 底部：Bad Case 列表 ===
    st.subheader("📋 最近 Bad Cases")
    if recent:
        for case in recent:
            with st.expander(
                f"{case['timestamp']} | {case.get('search_mode', '?')} | "
                f"chunk={case.get('chunk_size', '?')} | Q: {case['query'][:50]}",
                expanded=False,
            ):
                st.markdown(f"**问题:** {case['query']}")
                st.markdown(f"**回答:** {case['answer']}")
                if case.get("note"):
                    st.warning(f"📝 用户备注: {case['note']}")
                st.caption(f"检索到 {case['retrieved_count']} 个 chunk")
                if case.get("sources"):
                    for s in case["sources"][:3]:
                        st.text(f"  [{s['rank']}] {s['source']}: {s['snippet'][:100]}")
    else:
        st.info("暂无 Bad Case。在智能问答页点 👎 即可记录。")

    st.divider()

    # === 操作 ===
    if stats["total"] > 0:
        if st.button("🗑️ 清空所有反馈记录", type="secondary"):
            cleared = clear_all_cases()
            st.success(f"已清空 {cleared} 条记录")
            st.rerun()


# ============================================================================
# 页面 6：Prompt 管理
# ============================================================================
def render_prompts():
    st.markdown('<p class="page-title">📝 Prompt 管理</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">管理多个 Prompt 模板，支持语义自动匹配</p>', unsafe_allow_html=True)

    templates = load_templates()

    # === 顶部：模板列表 ===
    st.subheader("📋 已有模板")
    if templates:
        for t in templates:
            with st.expander(f"{t['name']}  —  {t['description'][:50]}...", expanded=False):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.caption(f"描述: {t['description']}")
                    st.text_area(
                        "System Prompt",
                        t["system_prompt"],
                        height=200,
                        key=f"view_{t['name']}",
                        disabled=True,
                    )
                    st.caption(f"Temperature: {t.get('temperature', 0.3)}")
                with col2:
                    st.caption("操作")
                    if st.button("✏️ 编辑", key=f"edit_btn_{t['name']}", use_container_width=True):
                        st.session_state.edit_prompt = t["name"]
                        st.rerun()
                    if len(templates) > 1:
                        if st.button("🗑️ 删除", key=f"del_btn_{t['name']}", use_container_width=True):
                            ok, msg = delete_template(t["name"])
                            if ok:
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)
    else:
        st.warning("暂无模板，请添加")

    st.divider()

    # === 编辑/新增表单 ===
    editing = st.session_state.get("edit_prompt")
    if editing:
        existing = get_template_by_name(editing)
        st.subheader(f"✏️ 编辑模板: {editing}")
        default_desc = existing["description"] if existing else ""
        default_prompt = existing["system_prompt"] if existing else ""
        default_temp = existing.get("temperature", 0.3) if existing else 0.3
        mode = "edit"
    else:
        st.subheader("➕ 新增模板")
        default_desc = ""
        default_prompt = ""
        default_temp = 0.3
        mode = "add"

    with st.form("prompt_form"):
        name = st.text_input("模板名称", value=editing if editing else "", disabled=bool(editing))
        description = st.text_input("描述（用于语义匹配，请用关键词描述适用场景）", value=default_desc)
        system_prompt = st.text_area(
            "System Prompt（使用 {context} 作为参考资料占位符）",
            value=default_prompt,
            height=200,
        )
        temperature = st.slider("Temperature", 0.0, 1.0, default_temp, 0.05)

        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            submitted = st.form_submit_button("💾 保存", use_container_width=True, type="primary")
        with col_btn2:
            if editing:
                if st.form_submit_button("取消编辑", use_container_width=True):
                    st.session_state.edit_prompt = None
                    st.rerun()
        with col_btn3:
            st.caption(f"占位符: `{'{context}'}`")

        if submitted:
            if not name.strip():
                st.error("模板名称不能为空")
            elif not description.strip():
                st.error("描述不能为空")
            elif "{context}" not in system_prompt:
                st.error("System Prompt 必须包含 {context} 占位符")
            else:
                if mode == "add":
                    ok, msg = add_template(name, description, system_prompt, temperature)
                else:
                    ok, msg = update_template(name, description, system_prompt, temperature)

                if ok:
                    st.success(msg)
                    st.session_state.edit_prompt = None
                    st.rerun()
                else:
                    st.error(msg)

    st.divider()

    # === 测试匹配 ===
    st.subheader("🧪 测试语义匹配")
    test_query = st.text_input("输入测试问题", placeholder="例如：怎么配置这个 API 接口？")
    if test_query:
        result = match_template(test_query)
        st.success(f"匹配: **{result['name']}** (score: {result['score']:.4f})")
        st.caption(f"Temperature: {result.get('temperature', 0.3)}")

        if result.get("all_scores"):
            st.caption("全部得分:")
            for n, s in sorted(result["all_scores"].items(), key=lambda x: x[1], reverse=True):
                bar = "█" * int(s * 40)
                st.text(f"  {n:12s} {bar} {s:.4f}")

    st.divider()
    st.caption("💡 语义匹配基于 Embedding 余弦相似度，<10ms 完成，不消耗 API Token")


# ============================================================================
# 主渲染：根据 page 状态切换
# ============================================================================

# 从 session state 读取当前配置（供 chat 页面使用）
chunk_strategy = st.session_state.get("cfg_chunk_strategy", "recursive")
chunk_size  = st.session_state.get("cfg_chunk_size", 800)
chunk_overlap = st.session_state.get("cfg_chunk_overlap", 150)
search_mode = st.session_state.get("cfg_search_mode", "仅向量")
top_k       = st.session_state.get("cfg_top_k", 5)

pages = {
    "dashboard": render_dashboard,
    "kb_manage": render_kb_manage,
    "chat":      render_chat,
    "settings":  render_settings,
    "prompts":   render_prompts,
    "badcase":   render_badcase,
}

render_fn = pages.get(st.session_state.page, render_dashboard)
render_fn()
