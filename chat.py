"""
本地 Ollama 对话 + 外挂记忆（滚动摘要 + 结构化记忆库），零第三方依赖。

用法：
    python chat.py [模型名]

  模型名缺省时依次取：命令行参数 > 环境变量 OLLAMA_MODEL > llama3
  每个模型的记忆独立存放在 memory/<模型名>/ 下，切换模型即切换记忆。

记忆分两层：
  1) 滚动摘要：旧对话折叠成摘要（memory.py）
  2) 结构化记忆库：从对话中提取"事实/决定/偏好/任务/事件"，打标签入库，
     随时间二次压缩→三次压缩→归档→遗忘，并按标签/关键词检索注入（memstore.py）

对话内命令见 /help。
"""

import os
import sys
import urllib.error

import ollama_client as ollama
from memory import MemoryConfig, MemoryManager
from memstore import MemStore, MaintenanceConfig, run_maintenance
from extract import make_extractor, make_compressor

SUMMARY_INSTRUCTION = (
    "你是对话记忆整理器。请把【已有摘要】和【新增对话】合并成一份更简洁但保真的摘要。\n"
    "必须尽量保留：用户的目标/任务、已做的决定、关键事实（名字/编号/路径/参数）、"
    "用户的偏好、尚未解决的问题、以及后续可能有用的上下文。\n"
    "用中文分条输出，只输出摘要正文，不要任何解释或寒暄。"
)

_HELP = """\
命令：
  /help       显示帮助
  /summary    查看当前滚动摘要
  /recent     当前上下文消息数与 token 估算
  /history    完整日志条数
  /models     列出已有记忆的模型
  /mem [查询] 检索结构化记忆（标签/关键词，含归档），不带参数则列出全部
  /tags       列出所有标签及计数
  /maintain   立即执行时间调度（二次/三次压缩、归档、遗忘）
  /remember   立即把最近的对话提取为结构化记忆
  /clear      清空当前上下文与摘要（日志与记忆库保留）
  /exit       退出
"""


def make_summarizer(model):
    def summarize(old_summary, turns):
        new_text = "\n".join(f"[{m['role']}] {m['content']}" for m in turns)
        prompt = (
            f"{SUMMARY_INSTRUCTION}\n\n"
            f"【已有摘要】\n{old_summary or '(空)'}\n\n"
            f"【新增对话】\n{new_text}\n\n合并后的摘要："
        )
        resp = ollama.chat(model, "", [{"role": "user", "content": prompt}], temperature=0.3, num_predict=1024)
        return resp["message"]["content"].strip()
    return summarize


def build_memory_block(memories):
    if not memories:
        return ""
    lines = []
    for m in memories:
        tags = m.get("tags") or []
        tag_str = (" 标签:" + ",".join(tags)) if tags else ""
        lines.append(f"- [{m.get('mtype', 'fact')}/{m.get('level_label', '原始')}] {m.get('content', '')}{tag_str}")
    return "[相关记忆（供参考，如与当前问题无关请忽略）]\n" + "\n".join(lines)


def _store_items(store, items, source):
    added = 0
    for it in items:
        mid = store.add(it["content"], tags=it["tags"], mtype=it["mtype"],
                        importance=it["importance"], source=source)
        if mid is not None:
            added += 1
    return added


def _safe_maintain(store, compressor):
    try:
        stats = run_maintenance(store, compressor)
        if any(stats.values()):
            print(f"[记忆库维护] 二次压缩 {stats['compressed']} 条，归档 {stats['archived']} 条，"
                  f"遗忘 {stats['forgotten']} 条，跳过 {stats['skipped']} 条")
    except Exception as e:
        print(f"[记忆库维护失败] {ollama.describe_error(e)}")


def _print_memories(memories):
    if not memories:
        print("（无匹配记忆）")
        return
    for m in memories:
        tags = m.get("tags") or []
        tag_str = (" 标签:" + ",".join(tags)) if tags else ""
        origin = "归档" if m.get("_origin") == "archive" else "活跃"
        imp = m.get("importance", 0.5)
        print(f"  #{m['id']} [{origin}/{m.get('mtype', 'fact')}/{m.get('level_label', '原始')}/重要度{imp:.2f}] "
              f"{m.get('content', '')}{tag_str}")


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OLLAMA_MODEL", "llama3")

    cfg = MemoryConfig()
    cfg.max_context_tokens = int(os.environ.get("MAX_CONTEXT_TOKENS", cfg.max_context_tokens))
    cfg.reserve_for_reply = int(os.environ.get("RESERVE_FOR_REPLY", cfg.reserve_for_reply))
    cfg.tokens_per_cjk = float(os.environ.get("TOKENS_PER_CJK", cfg.tokens_per_cjk))
    cfg.tokens_per_word = float(os.environ.get("TOKENS_PER_WORD", cfg.tokens_per_word))

    mcfg = MaintenanceConfig()
    mcfg.stage2_days = float(os.environ.get("STAGE2_DAYS", mcfg.stage2_days))
    mcfg.stage3_days = float(os.environ.get("STAGE3_DAYS", mcfg.stage3_days))
    mcfg.forget_days = float(os.environ.get("FORGET_DAYS", mcfg.forget_days))

    extract_every = int(os.environ.get("EXTRACT_EVERY_N", 8))
    retrieve_k = int(os.environ.get("MEMORY_RETRIEVE_K", 4))
    _np = os.environ.get("NUM_PREDICT")
    num_predict = int(_np) if _np else None

    mgr = MemoryManager(model, config=cfg)
    mgr.set_summarizer(make_summarizer(model))
    store = MemStore(model, config=mcfg)
    extractor = make_extractor(ollama.chat, model)
    compressor = make_compressor(ollama.chat, model)

    print("=" * 60)
    print(f"模型：{model}")
    print(f"滚动摘要目录：{mgr.dir}")
    print(f"结构化记忆库：{store.db_path}")
    print(f"归档目录（三次压缩后）：{store.archive_dir}")
    print(f"时间调度：{mcfg.stage2_days:.0f} 天后二次压缩 / {mcfg.stage3_days:.0f} 天后三次压缩并归档 / "
          f"{mcfg.forget_days:.0f} 天后遗忘")
    print("输入 /help 查看命令，直接输入内容开始对话。")
    print("=" * 60)

    _safe_maintain(store, compressor)

    turn = 0
    buffer = []  # 尚未提取为结构化记忆的最近若干轮

    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text:
            continue

        if text.startswith("/"):
            cmd = text.split()[0].lower()
            arg = text[len(cmd):].strip()
            if cmd in ("/exit", "/quit"):
                break
            elif cmd == "/help":
                print(_HELP)
            elif cmd == "/summary":
                print("[滚动摘要]\n" + (mgr.summary or "(暂无摘要)"))
            elif cmd == "/recent":
                print(f"近期消息 {len(mgr.recent)} 条，估算约 {mgr.estimated_tokens()} token")
                print(f"  （上次真实 prompt_eval_count={mgr.meta.get('last_prompt_tokens')}，"
                      f"估算 {mgr.meta.get('last_estimate_tokens')}）")
            elif cmd == "/history":
                print(f"完整日志共 {mgr.history_count()} 条")
            elif cmd == "/models":
                for m in MemoryManager.list_models(mgr.dir.parent):
                    print(f"  {m['name']}  ({m['message_count']} 条)  {m['dir']}")
            elif cmd == "/mem":
                if arg:
                    print(f"[记忆检索] {arg}")
                    _print_memories(store.search_related(arg, limit=20, include_archive=True))
                else:
                    print(f"[结构化记忆] 活跃 {store.count()} 条，归档 {store.count_archive()} 条")
                    _print_memories(store.all_active())
            elif cmd in ("/tag", "/tags"):
                tags = store.all_tags(include_archive=True)
                if tags:
                    for tag, c in tags:
                        print(f"  #{tag}  ({c} 条)")
                else:
                    print("（暂无标签）")
            elif cmd == "/maintain":
                _safe_maintain(store, compressor)
            elif cmd == "/remember":
                if buffer:
                    items = extractor(buffer)
                    n = _store_items(store, items, source="manual")
                    print(f"[记忆] 已从最近 {len(buffer)} 轮中提取并保存 {n} 条结构化记忆")
                    buffer = []
                else:
                    print("（暂无待提取的对话，先聊几句）")
            elif cmd == "/clear":
                mgr.clear_context()
                print("已清空当前上下文与摘要（完整日志与记忆库仍保留）。")
            else:
                print("未知命令，输入 /help 查看。")
            mgr.save()
            continue

        # 1. 加入用户消息
        mgr.add_message("user", text)

        # 2. 超预算则折叠旧消息为摘要，并从中提取结构化记忆
        folded = mgr.reduce_to_budget()
        if folded:
            print(f"[记忆] 已折叠 {len(folded)} 条旧消息为摘要")
            items = extractor(folded)
            n = _store_items(store, items, source="fold")
            if n:
                print(f"[记忆] 提取并保存 {n} 条结构化记忆")

        # 3. 检索相关记忆注入上下文
        related = store.search_related(text, limit=retrieve_k)
        mgr.set_context_extra(build_memory_block(related))

        # 4. 请求模型
        try:
            resp = ollama.chat(model, mgr.system_text(), mgr.recent, num_predict=num_predict)
        except (urllib.error.URLError, urllib.error.HTTPError) as e:
            print(f"[错误] {ollama.describe_error(e)}")
            continue

        reply = resp["message"]["content"]
        mgr.add_message("assistant", reply)
        mgr.note_usage(resp.get("prompt_eval_count"))
        mgr.save()

        print(f"模型> {reply}")

        # 5. 周期性提取结构化记忆
        buffer.append({"role": "user", "content": text})
        buffer.append({"role": "assistant", "content": reply})
        turn += 1
        if turn % extract_every == 0 and buffer:
            items = extractor(buffer)
            n = _store_items(store, items, source="periodic")
            if n:
                print(f"[记忆] 周期性提取 {n} 条结构化记忆")
            buffer = []


if __name__ == "__main__":
    main()
