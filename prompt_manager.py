"""
==============================================================================
prompt_manager.py — Prompt 模板管理 + 语义自动匹配
==============================================================================

功能：
  1. 从 YAML 加载多个 Prompt 模板
  2. 增删改查模板（CRUD）
  3. 根据用户 query 的语义自动匹配最合适的模板
  4. 匹配结果可被 UI 透出，也可手动覆盖

语义匹配原理：
  - 每个模板都有一段"描述"（description 字段）
  - 用本地的 Embedding 模型把 query 和所有描述都向量化
  - 计算余弦相似度，选最高分的模板
  - 整个过程在 CPU 上完成，<10ms，不消耗 API
==============================================================================
"""

import os
from pathlib import Path

import yaml
import numpy as np

# 延迟导入 Embedding，避免 Streamlit 启动拖慢
_embedding_model = None


def _get_embedder():
    """懒加载 Embedding 模型（复用 sentence-transformers，与 retriever 共享）"""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv(
            "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        )
        _embedding_model = SentenceTransformer(model_name)
    return _embedding_model


# ==========================================================================
# 数据加载/保存
# ==========================================================================

TEMPLATES_PATH = Path(__file__).parent / "prompts" / "templates.yaml"


def load_templates() -> list[dict]:
    """加载全部 Prompt 模板"""
    if not TEMPLATES_PATH.exists():
        return []
    with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("templates", []) if data else []


def save_templates(templates: list[dict]):
    """保存全部 Prompt 模板到 YAML"""
    TEMPLATES_PATH.parent.mkdir(exist_ok=True)
    with open(TEMPLATES_PATH, "w", encoding="utf-8") as f:
        yaml.dump({"templates": templates}, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def get_template_names() -> list[str]:
    """获取所有模板名称列表"""
    return [t["name"] for t in load_templates()]


def get_template_by_name(name: str) -> dict | None:
    """按名称查找模板"""
    for t in load_templates():
        if t["name"] == name:
            return t
    return None


# ==========================================================================
# CRUD
# ==========================================================================

def add_template(name: str, description: str, system_prompt: str, temperature: float = 0.3):
    """新增模板（名称重复则拒绝）"""
    templates = load_templates()
    if any(t["name"] == name for t in templates):
        return False, f"模板 '{name}' 已存在"
    templates.append({
        "name": name,
        "description": description,
        "system_prompt": system_prompt,
        "temperature": temperature,
    })
    save_templates(templates)
    return True, f"模板 '{name}' 已添加"


def update_template(name: str, description: str, system_prompt: str, temperature: float = 0.3):
    """更新已有模板"""
    templates = load_templates()
    for t in templates:
        if t["name"] == name:
            t["description"] = description
            t["system_prompt"] = system_prompt
            t["temperature"] = temperature
            save_templates(templates)
            return True, f"模板 '{name}' 已更新"
    return False, f"模板 '{name}' 不存在"


def delete_template(name: str):
    """删除模板"""
    templates = load_templates()
    if len(templates) <= 1:
        return False, "至少保留一个模板"
    new_list = [t for t in templates if t["name"] != name]
    if len(new_list) == len(templates):
        return False, f"模板 '{name}' 不存在"
    save_templates(new_list)
    return True, f"模板 '{name}' 已删除"


def rename_template(old_name: str, new_name: str):
    """重命名模板"""
    templates = load_templates()
    if any(t["name"] == new_name for t in templates):
        return False, f"名称 '{new_name}' 已被使用"
    for t in templates:
        if t["name"] == old_name:
            t["name"] = new_name
            save_templates(templates)
            return True, f"已重命名为 '{new_name}'"
    return False, f"模板 '{old_name}' 不存在"


# ==========================================================================
# 语义匹配
# ==========================================================================

def match_template(
    query: str,
    templates: list[dict] | None = None,
) -> dict:
    """
    根据 query 语义自动匹配最佳 Prompt 模板

    参数
    ----------
    query : str
        用户问题
    templates : list[dict] | None
        模板列表，不传则自动 load

    返回
    ----------
    dict : {
        "name": 模板名,
        "system_prompt": 系统提示词（{context} 已占位）,
        "temperature": 温度参数,
        "score": 匹配分数 0~1,
        "all_scores": {"模板名": 分数, ...},
    }
    """
    if templates is None:
        templates = load_templates()

    if not templates:
        # 兜底：返回硬编码的默认 Prompt
        return {
            "name": "内置默认",
            "system_prompt": _default_prompt(),
            "temperature": 0.3,
            "score": 1.0,
            "all_scores": {},
        }

    if len(templates) == 1:
        t = templates[0]
        return {
            "name": t["name"],
            "system_prompt": t["system_prompt"],
            "temperature": t.get("temperature", 0.3),
            "score": 1.0,
            "all_scores": {t["name"]: 1.0},
        }

    # 收集所有描述
    descriptions = [t["description"] for t in templates]
    names = [t["name"] for t in templates]

    # Embedding
    embedder = _get_embedder()
    query_vec = embedder.encode([query], normalize_embeddings=True)
    desc_vecs = embedder.encode(descriptions, normalize_embeddings=True)

    # 余弦相似度
    scores = (query_vec @ desc_vecs.T).flatten()

    best_idx = int(np.argmax(scores))
    all_scores = {names[i]: round(float(scores[i]), 4) for i in range(len(names))}

    print(f"[prompt_manager] 匹配: '{query[:60]}' → {names[best_idx]} (score={scores[best_idx]:.3f})")

    t = templates[best_idx]
    return {
        "name": t["name"],
        "system_prompt": t["system_prompt"],
        "temperature": t.get("temperature", 0.3),
        "score": round(float(scores[best_idx]), 4),
        "all_scores": all_scores,
    }


def _default_prompt() -> str:
    """硬编码兜底 Prompt（YAML 损坏时用）"""
    return """你是一个知识库问答助手。请严格按照以下规则回答用户问题：

1. **只基于下面的「参考资料」回答**，不要编造参考资料中没有的信息。
2. 如果参考资料中没有相关信息，直接说「参考资料中没有找到相关信息」，不要猜测。
3. 回答要**简洁清晰**，使用中文。
4. 在回答末尾，用「📚 参考来源:」标注引用了哪些资料（编号即可）。
5. 如果用户问的是总结性问题，可以使用列表或分点的方式组织答案。

---
【参考资料】
{context}
---"""


# ==========================================================================
# 构建最终 Prompt
# ==========================================================================

def build_system_prompt(
    template: dict,
    context_text: str,
    chat_history: list[dict] | None = None,
) -> str:
    """
    把模板的 system_prompt + 检索到的参考资料 + 聊天历史，拼接为最终系统提示

    参数
    ----------
    template : dict
        match_template 返回的模板字典
    context_text : str
        检索到的参考资料文本（已拼接好）
    chat_history : list[dict] | None
        最近几轮对话历史

    返回
    ----------
    str : 完整的系统提示词
    """
    prompt = template["system_prompt"].replace("{context}", context_text)

    # --- 图片引用规则（注入到所有模板） ---
    if "[图片:" in context_text:
        prompt += """

---
【图片引用规则】
参考资料中包含图片。当回答涉及图表、截图、架构图等视觉内容时：
- 在相关段落使用「📷 查看图片」标记（不要输出图片路径）
- 结合图片上下文文字描述来解释图表内容
- 例如：「根据系统架构（📷 查看图片），分为三层...」
---"""

    if chat_history:
        lines = [
            f"{'用户' if m['role'] == 'user' else 'AI'}: {m['content']}"
            for m in chat_history
        ]
        history_text = "\n".join(lines)
        prompt += f"""

---
【聊天历史 — 帮助理解对话上下文】
{history_text}
---"""

    return prompt
