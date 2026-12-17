"""
结构化记忆的提取与压缩 —— 调用本地 Ollama 模型完成，并做鲁棒性增强。

两个能力：
  1. 提取：从一段对话里抽取"事实/决定/偏好/任务/事件"，附标签与重要度。
     鲁棒性增强（针对小模型易漏记/乱记/幻觉）：
       - 角色感知提示：记忆主体是【用户】，助手的话只作背景；
       - 规则兜底：邮箱/IP/端口/链接用正则确定性抽取，弥补小模型漏提取；
       - 落地校验(grounding)：丢弃无法在用户原话里找到支撑的记忆（幻觉/助手话痨）。
  2. 压缩：把一条记忆压成更短但保真的版本（用于二次/三次压缩）。
"""

from __future__ import annotations

import json
import re
from typing import Callable, List, Optional

VALID_TYPES = ("fact", "decision", "preference", "task", "event")

EXTRACT_INSTRUCTION = (
    "你是记忆提取器。从下面的对话片段中提取值得长期记住的信息，输出一个 JSON 数组。\n"
    "【重要】记忆的主体是【用户】。只提取用户明确表达或认可的事实、决定、偏好、任务、事件；\n"
    "助手的回答只是背景，不要把助手的话当成用户的记忆，尤其不要记录助手的建议、客套、解释。\n"
    "每条记忆是一个对象，字段如下：\n"
    "  type        : fact(事实)/decision(决定)/preference(偏好)/task(任务)/event(事件)\n"
    "  content     : 一句话概括，中文，尽量具体（保留名字/邮箱/编号/路径/IP/端口/参数/结论）\n"
    "  tags        : 2~5 个简短标签（中文或英文词），用于以后检索\n"
    "  importance  : 0~1 的重要度，越重要越接近 1\n"
    "要求：只提取对话中真实出现的信息，不要编造或推断；忽略寒暄和一次性内容；\n"
    "只输出 JSON 数组本身，不要任何解释、代码围栏或前后缀。"
)

COMPRESS_INSTRUCTION = (
    "你是记忆压缩器。把下面这条记忆压缩成更简短但保真的版本。\n"
    "必须保留：关键事实、名字/编号/路径/参数、决定、偏好、结论；删除次要或可推导的细节。\n"
    "只输出一个 JSON 对象：{\"content\": \"压缩后的记忆（一句话）\", \"tags\": [\"标签1\", ...]}，"
    "不要任何解释。"
)


# ---------------------------------------------------------------------------
# 鲁棒性增强：规则兜底 + 落地校验
# ---------------------------------------------------------------------------

def extract_static_facts(text: str) -> List[dict]:
    """用正则确定性提取小模型容易漏掉、但可精确匹配的事实。"""
    facts: List[dict] = []
    seen: set = set()

    def add(content: str, tags: List[str], imp: float):
        if content not in seen:
            seen.add(content)
            facts.append({"content": content, "tags": tags, "mtype": "fact", "importance": imp})

    for m in re.findall(r"[A-Za-z0-9.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.]{2,}", text):
        add(f"邮箱 {m}", ["邮箱"], 0.9)
    for m in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
        add(f"IP 地址 {m}", ["IP地址"], 0.85)
    for m in re.findall(r"(?:端口|port)\s*[:：]?\s*(\d{1,5})", text, flags=re.I):
        add(f"端口 {m}", ["端口"], 0.75)
    for m in re.findall(r"\b(?:https?://|www\.)[^\s一-鿿]+", text, flags=re.I):
        add(f"链接 {m}", ["链接"], 0.7)
    return facts


def _sig_tokens(text: str) -> set:
    """显著 token：字母数字词（邮箱/IP/编号等）+ 中文双字子串。"""
    toks: set = set()
    for m in re.findall(r"[A-Za-z0-9][A-Za-z0-9._@:/%\-]*", text or ""):
        if len(m) >= 2:
            toks.add(m.lower())
    cjk = re.sub(r"[^一-鿿]", "", text or "")
    for i in range(len(cjk) - 1):
        toks.add(cjk[i:i + 2])
    return toks


def _overlap_ratio(mem: str, ref: str) -> float:
    mt = _sig_tokens(mem)
    if not mt:
        return 0.0
    rt = _sig_tokens(ref)
    return len(mt & rt) / len(mt)


def ground_memory(content: str, user_text: str, all_text: str) -> bool:
    """落地校验：记忆必须能在用户原话里找到支撑，否则视为幻觉/助手话痨丢弃。

    仅看 user_text（不看助手回复），因为助手的建议/解释常是"话痨"，不该被记为
    用户记忆；用户亲口说的才可靠。
    """
    return _overlap_ratio(content, user_text) >= 0.25


# ---------------------------------------------------------------------------
# JSON 容错解析
# ---------------------------------------------------------------------------

def _extract_json_array(text: str) -> List[dict]:
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    start, end = t.find("["), t.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(t[start:end + 1])
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            pass
    out = []
    for obj in re.findall(r"\{[^{}]*\}", t):
        try:
            out.append(json.loads(obj))
        except json.JSONDecodeError:
            continue
    return out


def _extract_json_object(text: str) -> Optional[dict]:
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(t[start:end + 1])
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[^{}]*\}", t)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _infer_tags(content: str) -> List[str]:
    """标签推断：LLM 漏给标签时，从内容里确定性补标签。"""
    tags = []
    if re.search(r"[A-Za-z0-9.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.]{2,}", content):
        tags.append("邮箱")
    if re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", content):
        tags.append("IP地址")
    if re.search(r"(?:端口|port)\s*[:：]?\s*\d{1,5}", content, flags=re.I):
        tags.append("端口")
    if re.search(r"\b(?:https?://|www\.)[^\s一-鿿]+", content, flags=re.I):
        tags.append("链接")
    return tags


def _clean_tags(tags) -> List[str]:
    if not tags:
        return []
    if isinstance(tags, str):
        tags = re.split(r"[,，、\s]+", tags)
    out = []
    for tg in tags:
        tg = str(tg).strip().lstrip("#")
        if tg and tg not in out:
            out.append(tg)
    return out[:8]


def _normalize_item(it: dict) -> Optional[dict]:
    """把 LLM 输出的一项规整成标准结构；无效项返回 None。"""
    if not isinstance(it, dict):
        return None
    content = str(it.get("content", "")).strip()
    if not content:
        return None
    mtype = str(it.get("type", "fact")).strip()
    if mtype not in VALID_TYPES:
        mtype = "fact"
    try:
        imp = float(it.get("importance", 0.5))
    except (TypeError, ValueError):
        imp = 0.5
    imp = max(0.0, min(1.0, imp))
    return {"content": content, "tags": _clean_tags(it.get("tags")), "mtype": mtype, "importance": imp}


def _dedup(items: List[dict]) -> List[dict]:
    # 1) 完全一致去重
    by_key = {}
    for it in items:
        key = re.sub(r"\s+", "", it["content"]).lower()
        if key and key not in by_key:
            by_key[key] = it
    # 2) 包含去重：短内容被长内容完全包含时丢弃短的（保留信息更全的一条）
    out = list(by_key.values())
    keys = [re.sub(r"\s+", "", it["content"]).lower() for it in out]
    result = []
    for i, it in enumerate(out):
        if any(keys[i] != k and keys[i] in k for k in keys):
            continue
        result.append(it)
    return result


# ---------------------------------------------------------------------------
# 对外工厂
# ---------------------------------------------------------------------------

def make_extractor(chat_fn: Callable, model: str):
    """返回 extract(turns) -> List[dict]，dict 含 content/tags/mtype/importance。"""
    def extract(turns: List[dict]) -> List[dict]:
        if not turns:
            return []
        user_text = "\n".join(m["content"] for m in turns if m.get("role") == "user")
        all_text = "\n".join(m["content"] for m in turns)

        # 1) 规则兜底（不依赖 LLM，先兜住邮箱/IP/端口/链接）
        items = extract_static_facts(user_text or all_text)

        # 2) LLM 结构化提取（角色感知）
        text = "\n".join(f"[{m['role']}] {m['content']}" for m in turns)
        prompt = f"{EXTRACT_INSTRUCTION}\n\n【对话片段】\n{text}\n\nJSON 数组："
        try:
            resp = chat_fn(model, "", [{"role": "user", "content": prompt}], temperature=0.2, num_predict=1024)
            raw = resp["message"]["content"]
            for it in _extract_json_array(raw):
                norm = _normalize_item(it)
                if norm:
                    items.append(norm)
        except Exception:
            pass  # LLM 不可用/失败时，至少还有规则兜底的结果

        # 3) 去重 + 落地校验（丢弃幻觉/助手话痨）
        items = _dedup(items)
        result = [it for it in items if ground_memory(it["content"], user_text, all_text)]
        # 4) 标签兜底：LLM 漏给标签时，从内容确定性推断
        for it in result:
            if not it["tags"]:
                it["tags"] = _infer_tags(it["content"])
        return result
    return extract


def make_compressor(chat_fn: Callable, model: str):
    """返回 compress(item_dict, target_level) -> dict(content, tags) 或 None。"""
    def compress(item: dict, target_level: int) -> Optional[dict]:
        prompt = (
            f"{COMPRESS_INSTRUCTION}\n\n"
            f"目标压缩级别：第 {target_level} 级\n"
            f"待压缩记忆：{json.dumps({'content': item.get('content', ''), 'tags': item.get('tags', []), 'type': item.get('mtype', '')}, ensure_ascii=False)}\n\n"
            f"压缩结果 JSON："
        )
        try:
            resp = chat_fn(model, "", [{"role": "user", "content": prompt}], temperature=0.2, num_predict=256)
            raw = resp["message"]["content"]
        except Exception:
            return None
        obj = _extract_json_object(raw)
        if not obj:
            return None
        content = str(obj.get("content", "")).strip()
        if not content:
            return None
        tags = _clean_tags(obj.get("tags")) or item.get("tags", [])
        return {"content": content, "tags": tags}
    return compress
