"""
==============================================================================
generator.py — LLM 问答生成模块
==============================================================================

把检索到的相关文档 + 用户问题组装成 Prompt，发送给 LLM 生成答案。

核心 Prompt 策略：
  1. 系统提示词设定角色和规则
  2. 把检索到的 chunk 拼接为"参考资料"
  3. 要求 LLM 基于参考资料回答，找不到就说不知道（防幻觉）
  4. 回答末尾标注引用来源
==============================================================================
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from prompt_manager import match_template, build_system_prompt, load_templates


def get_llm():
    """
    获取 LLM 实例

    通过环境变量配置：
    - OPENAI_API_KEY: 必填
    - OPENAI_BASE_URL: 可选，兼容 DeepSeek/通义千问
    - MODEL_NAME: 可选，默认 gpt-4o-mini（便宜好用）
    """
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", None)

    kwargs = {"model": model, "temperature": 0.3}
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def build_prompt(
    query: str,
    retrieved_docs: list[Document],
    chat_history: list[dict] | None = None,
    force_template: str | None = None,
) -> tuple[list, dict]:
    """
    组装 Prompt（语义自动匹配模板）

    结构：
      系统消息 → 自动匹配的 Prompt 模板（含角色 + 规则 + 参考资料）
                 + (可选)聊天历史
      用户问题 → 原始问题

    参数
    ----------
    query : str
        用户的原始问题
    retrieved_docs : list[Document]
        retriever 返回的相关文档块
    chat_history : list[dict] | None
        最近几轮对话历史
    force_template : str | None
        强制使用某个模板名（None = 自动匹配）

    返回
    ----------
    (messages, match_info)
      messages  : list — LangChain Message 列表
      match_info: dict — {"template": "技术专家", "score": 0.87, "all_scores": {...}}
    """
    # 拼接参考资料
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        source = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "")
        page_info = f"第{page}页" if page else ""
        context_parts.append(
            f"[参考{i + 1}] 来源: {source} {page_info}\n{doc.page_content}"
        )
    context_text = "\n\n---\n\n".join(context_parts)

    # 语义匹配最佳 Prompt 模板
    templates = load_templates()
    if force_template:
        template = next((t for t in templates if t["name"] == force_template), None)
        if template is None:
            template = match_template(query, templates)
        else:
            template = {
                "name": template["name"],
                "system_prompt": template["system_prompt"],
                "temperature": template.get("temperature", 0.3),
                "score": 1.0,
                "all_scores": {},
            }
    else:
        template = match_template(query, templates)

    # 构建最终 system prompt
    system_prompt = build_system_prompt(template, context_text, chat_history)

    return (
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ],
        template,
    )


def generate_answer(
    query: str,
    retrieved_docs: list[Document],
    chat_history: list[dict] | None = None,
    force_template: str | None = None,
    stream: bool = False,
):
    """
    生成答案（语义自动匹配 Prompt 模板）

    参数
    ----------
    query : str
        用户问题
    retrieved_docs : list[Document]
        检索到的相关文档
    chat_history : list[dict] | None
        最近几轮对话历史
    force_template : str | None
        强制使用某个模板名，None = 自动匹配
    stream : bool
        是否流式输出

    返回
    ----------
    (answer, match_info)
      answer     : str  — 生成的答案
      match_info : dict — {"template": "...", "score": 0.87, "temperature": 0.3}
    """
    llm = get_llm()
    messages, match_info = build_prompt(
        query, retrieved_docs,
        chat_history=chat_history,
        force_template=force_template,
    )

    # 用模板指定的 temperature 覆盖默认
    temp = match_info.get("temperature", 0.3)
    if hasattr(llm, "temperature"):
        llm.temperature = temp

    print(f"[generator] 使用 Prompt 模板: {match_info['name']} (score={match_info['score']})")

    if stream:
        return llm.stream(messages), match_info
    else:
        response = llm.invoke(messages)
        return response.content, match_info
