"""
本地大模型"外挂记忆"核心模块（无第三方依赖，纯标准库）。

核心思路：不是真正突破模型上下文窗口的硬限制，而是"管理进入窗口的内容"。
三层数据，职责分明：

  history  —— 完整对话日志（只增不删，事实来源，将来可检索回补）
  recent   —— 当前保留在上下文里的近期原始消息
  summary  —— 更早消息被折叠成的滚动摘要（分层摘要，摘要太长会继续折叠）

每轮发送前：
  1. 估算 (system + summary + recent) 的 token 数
  2. 超预算就把 recent 里最旧的一批消息折叠进 summary（调用模型重新摘要）
  3. 组装出预算内的上下文发给模型

存储按 model 分目录，互不影响：
  memory/<model>/history.jsonl   完整对话日志
  memory/<model>/summary.json    滚动摘要
  memory/<model>/meta.json       元信息 + token 校准数据
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

CJK_RE = re.compile(r"[一-鿿　-〿＀-￯]")

# ---------------------------------------------------------------------------
# token 估算（近似，可替换）
# ---------------------------------------------------------------------------
# 注意：这是启发式估算，不是精确 tokenizer。Ollama 没有暴露分词接口，
# 精确值以每次响应里的 prompt_eval_count 为准，可据此校准下面的系数。
# 常见经验值：中文每字约 1 token（部分老式 byte-level 分词器可达 2+），
# 英文每词约 1.3 token。不同模型差异较大，务必用 meta.json 里的
# last_prompt_tokens / last_estimate_tokens 做校准。
def estimate_tokens(
    text: str, tokens_per_cjk: float = 1.0, tokens_per_word: float = 1.3
) -> int:
    if not text:
        return 0
    cjk = len(CJK_RE.findall(text))
    non_cjk = CJK_RE.sub(" ", text)
    words = len(non_cjk.split())
    return int(cjk * tokens_per_cjk + words * tokens_per_word) + 1


def _sanitize_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


@dataclass
class MemoryConfig:
    max_context_tokens: int = 8192        # 给上下文的总预算（应 <= 模型的 num_ctx）
    reserve_for_reply: int = 2048         # 预留给模型回答的 token
    tokens_per_cjk: float = 1.0           # token 估算系数（校准用）
    tokens_per_word: float = 1.3
    max_fold_batch: int = 30              # 每次摘要折叠的最大消息条数
    system_prompt: str = "你是一个乐于助人的助手。"

    @property
    def budget(self) -> int:
        """留给 system + summary + recent 的 token 上限。"""
        return max(256, self.max_context_tokens - self.reserve_for_reply)


class MemoryManager:
    """管理单个模型的记忆：日志、近期消息、滚动摘要、token 预算。"""

    def __init__(
        self,
        model: str,
        base_dir: str = "memory",
        config: Optional[MemoryConfig] = None,
    ):
        self.model = model
        self.config = config or MemoryConfig()
        self.dir = Path(base_dir) / _sanitize_name(model)
        self.dir.mkdir(parents=True, exist_ok=True)

        self.history_path = self.dir / "history.jsonl"
        self.summary_path = self.dir / "summary.json"
        self.meta_path = self.dir / "meta.json"

        self.recent: List[dict] = []          # 当前上下文中的近期原始消息
        self.summary: str = ""                # 滚动摘要
        self.context_extra: str = ""          # 每轮额外注入的上下文（如检索到的相关记忆）
        self.meta: dict = {}
        self._summarizer: Optional[Callable[[str, List[dict]], str]] = None

        self._load()

    # ------------------------- 持久化 -------------------------
    def _load(self) -> None:
        if self.summary_path.exists():
            self.summary = json.loads(self.summary_path.read_text(encoding="utf-8")).get("summary", "")
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        else:
            self.meta = {
                "model": self.model,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "message_count": 0,
                "last_prompt_tokens": None,
                "last_estimate_tokens": None,
            }

    def save(self) -> None:
        self.meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.summary_path.write_text(
            json.dumps({"summary": self.summary, "updated_at": self.meta["updated_at"]},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.meta_path.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _append_history(self, role: str, content: str) -> None:
        line = json.dumps(
            {"role": role, "content": content, "ts": time.time()}, ensure_ascii=False
        )
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def history_count(self) -> int:
        if not self.history_path.exists():
            return 0
        return sum(1 for _ in self.history_path.open("r", encoding="utf-8"))

    # ------------------------- 消息与摘要 -------------------------
    def set_summarizer(self, fn: Callable[[str, List[dict]], str]) -> None:
        """注入摘要函数：fn(旧摘要, 待折叠消息列表) -> 新摘要。"""
        self._summarizer = fn

    def add_message(self, role: str, content: str) -> None:
        self.recent.append({"role": role, "content": content})
        self._append_history(role, content)
        self.meta["message_count"] = self.history_count()

    def system_text(self) -> str:
        """system 提示 + 摘要 + 额外上下文（摘要/记忆以 system 身份注入）。"""
        parts = [self.config.system_prompt]
        if self.summary:
            parts.append("[更早对话摘要]\n" + self.summary)
        if self.context_extra:
            parts.append(self.context_extra)
        return "\n\n".join(parts)

    def set_context_extra(self, text: str) -> None:
        """设置每轮额外注入的上下文（如检索到的相关记忆），空串即清除。"""
        self.context_extra = text or ""

    def estimated_tokens(self) -> int:
        cfg = self.config
        total = estimate_tokens(self.system_text(), cfg.tokens_per_cjk, cfg.tokens_per_word)
        for m in self.recent:
            total += estimate_tokens(m["content"], cfg.tokens_per_cjk, cfg.tokens_per_word)
        return total

    def reduce_to_budget(self) -> List[dict]:
        """把超预算的最旧消息折叠进摘要。返回被折叠的消息列表（供提取结构化记忆）。"""
        folded_msgs: List[dict] = []
        while self.estimated_tokens() > self.config.budget:
            if len(self.recent) > 1:
                # 从最旧开始，凑一批一起摘要（一次模型调用处理一批）
                batch = [self.recent.pop(0)]
                while (
                    self.estimated_tokens() > self.config.budget
                    and len(self.recent) > 1
                    and len(batch) < self.config.max_fold_batch
                ):
                    batch.append(self.recent.pop(0))
                if self._summarizer is not None:
                    self.summary = self._summarizer(self.summary, batch)
                # 无摘要器时静默丢弃（有损），但完整内容仍在 history.jsonl 里
                folded_msgs.extend(batch)
            elif self.recent:
                # 只剩一条仍超预算：硬截断（极少数情况，如一次性粘贴超大文本）
                self.recent[0]["content"] = _truncate(
                    self.recent[0]["content"],
                    self.config.budget - estimate_tokens(self.system_text()),
                )
                break
            else:
                break
        return folded_msgs

    def note_usage(self, prompt_tokens: Optional[int]) -> None:
        """记录真实 token 数，用于校准估算系数。"""
        self.meta["last_prompt_tokens"] = prompt_tokens
        self.meta["last_estimate_tokens"] = self.estimated_tokens()

    def clear_context(self) -> None:
        """清空 recent + 摘要，开始全新上下文；完整日志仍保留。"""
        self.recent = []
        self.summary = ""

    # ------------------------- 多模型 -------------------------
    @staticmethod
    def list_models(base_dir: str = "memory") -> List[dict]:
        base = Path(base_dir)
        if not base.exists():
            return []
        out = []
        for d in sorted(base.iterdir()):
            if d.is_dir():
                meta_path = d / "meta.json"
                meta = {}
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                out.append({
                    "name": meta.get("model", d.name),
                    "dir": str(d),
                    "message_count": meta.get("message_count", 0),
                })
        return out


def _truncate(text: str, budget_tokens: int) -> str:
    budget_tokens = max(1, budget_tokens)
    est = estimate_tokens(text)
    if est <= budget_tokens:
        return text
    ratio = budget_tokens / est
    cut = max(1, int(len(text) * ratio))
    return text[:cut] + "\n…(超出上下文预算，已截断)"
