# Ollama 外挂记忆（滚动摘要 + 结构化记忆库）

> ⚠️ **项目状态：测试阶段**。如遇问题或有反馈，请发送邮件至 [cybervm.lrk@outlook.com](mailto:cybervm.lrk@outlook.com)。

让本地大模型在长对话中"越过"上下文窗口限制。两层记忆，职责分明：

1. **滚动摘要**（`memory.py`）—— 旧的原始对话被折叠成摘要，完整日志落盘，
   进入窗口的始终是"近期原始消息 + 早期摘要"。
2. **结构化记忆库**（`memstore.py`）—— 用 Python 标准库 `sqlite3` 充当"伪数据库"，
   把对话里的"事实/决定/偏好/任务/事件"抽出来，**结构化 + 标签化 + 分层压缩**，
   随时间**二次压缩 → 三次压缩 → 归档 → 遗忘**，并按标签/关键词**快速检索**。

> 说明：这不是真的突破模型上下文窗口的硬上限，而是**管理进入窗口的内容**。
> 单次请求能接收的 token 数由模型 `num_ctx` 决定，这里做的是压缩 + 召回。
> 摘要与压缩都是有损的，所以完整日志（`history.jsonl`）一定保留，可随时回补细节。

## 依赖

零第三方依赖（仅 Python 标准库 + SQLite，SQLite 需 ≥ 3.34 以启用中文子串检索）。
需本机运行 `ollama serve`。

## 用法

```bash
python chat.py qwen3:0.6b          # 指定模型，自动使用该模型的独立记忆
python chat.py                     # 缺省用 OLLAMA_MODEL 环境变量，否则 llama3
```

每个模型的记忆**独立存放**在 `memory/<模型名>/`：

```
memory/qwen3_0.6b/
  history.jsonl      完整对话日志（只增不删）
  summary.json       滚动摘要
  meta.json          元信息 + token 校准数据
  memory.db          结构化记忆库（活跃，SQLite）
  archive/           三次压缩后的归档（"另一个文件夹"）
    archive.db       归档记忆库
    forgotten.log    遗忘审计（记录被删掉的内容）
```

切换模型即切换记忆，互不干扰。

## 结构化记忆的时间调度

每条结构化记忆从"提取入库"起算（`created_at`），按以下时间点自动演进：

| 时间点 | 动作 | 默认 |
|--------|------|------|
| 0 天 | 原始（level 0，提取时的一句话事实） | — |
| 7 天 | **二次压缩**（level 1，模型重新压缩成更短版本） | `STAGE2_DAYS` |
| 21 天 | **三次压缩**（level 2）后**归档**到 `archive/` 文件夹 | `STAGE3_DAYS` |
| 30 天 | **遗忘**（从库中删除，内容写入 `forgotten.log`） | `FORGET_DAYS` |

二次压缩、三次压缩、遗忘的时间**可自行定义**（环境变量，单位天）：

```bash
STAGE2_DAYS=3 STAGE3_DAYS=14 FORGET_DAYS=28 python chat.py qwen3:0.6b
```

维护时机：启动时自动执行一次 + 对话内 `/maintain` 手动触发。
压缩/遗忘都相对 `created_at`；若程序长时间未运行，`/maintain` 会一次补齐到期项。

## 检索（按标签 / 关键词）

- 提取时模型会给每条记忆打 **2~5 个标签**，标签建独立索引。
- 内容走 **FTS5(trigram)** 全文检索，中文子串（≥3 字）秒级命中，短词回退 LIKE。
- 每轮对话前自动用当前输入做「标签命中 + 全文」检索，把最相关的记忆注入上下文，
  实现上下文连贯（`MEMORY_RETRIEVE_K` 控制注入条数，默认 4）。

## 对话内命令

| 命令 | 作用 |
|------|------|
| `/summary` | 查看当前滚动摘要 |
| `/recent`  | 近期消息数 + token 估算（对照真实值校准） |
| `/history` | 完整日志条数 |
| `/models`  | 列出已有记忆的模型 |
| `/mem [查询]` | 检索结构化记忆（标签/关键词，含归档），不带参数则列出全部 |
| `/tags` | 列出所有标签及计数 |
| `/maintain` | 立即执行时间调度（二次/三次压缩、归档、遗忘） |
| `/remember` | 立即把最近对话提取为结构化记忆 |
| `/clear`   | 清空上下文与摘要（日志与记忆库保留） |
| `/exit`    | 退出 |

## 可调参数（环境变量）

| 变量 | 默认 | 说明 |
|------|------|------|
| `MAX_CONTEXT_TOKENS` | 8192 | 上下文总预算（应 ≤ 模型 num_ctx） |
| `RESERVE_FOR_REPLY`  | 2048 | 预留给回答的 token |
| `TOKENS_PER_CJK`     | 1.0  | 中文字符的 token 估算系数 |
| `TOKENS_PER_WORD`    | 1.3  | 英文单词的 token 估算系数 |
| `STAGE2_DAYS`        | 7    | 二次压缩（天） |
| `STAGE3_DAYS`        | 21   | 三次压缩并归档（天） |
| `FORGET_DAYS`        | 30   | 遗忘（天） |
| `EXTRACT_EVERY_N`    | 8    | 每 N 轮周期性提取一次结构化记忆 |
| `MEMORY_RETRIEVE_K`  | 4    | 每轮注入的相关记忆条数 |
| `NUM_PREDICT`        | 无(不限) | 单次回答最大输出 token 数（含思考模型的"思考"token） |
| `OLLAMA_HOST`        | `http://localhost:11434` | Ollama 地址 |

> 注意：qwen3 等"思考型"模型默认会先输出 `message.thinking`（推理过程），
> `num_predict` 同时约束"思考 + 正文"。设太小（如 <64）会正文为空；
> 提取/摘要内部用 1024、压缩用 256，实测够用。主对话如需限长请设 ≥256。

## 重要：token 估算校准

Ollama 不提供分词接口，代码里的 token 数是**启发式估算**，不同模型差异很大。
每次请求后，真实值 `prompt_eval_count` 会记录在 `meta.json` 的
`last_prompt_tokens`（真实）与 `last_estimate_tokens`（估算）里。
用 `/recent` 对照两者，调整 `TOKENS_PER_CJK` / `TOKENS_PER_WORD` 使估算接近真实值。
估算偏小会导致偶发超限报错，偏大则浪费窗口。

## 后续可扩展

1. **检索层**：把 `history.jsonl` 分块做嵌入，用当前问题检索相关历史注入上下文，
   补回被摘要丢掉的长尾细节（可用 sqlite-vec / faiss / chroma）。
2. **相似记忆去重/合并**：按语义合并近义记忆（当前只做内容完全相同的去重）。
3. **重要度加权遗忘**：低重要度记忆提前遗忘，高重要度延长保留。
4. **分层摘要升级**：摘要本身过长时对摘要再做摘要（现有滚动摘要已支持增量合并）。
