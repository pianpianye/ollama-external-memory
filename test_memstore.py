#!/usr/bin/env python3
"""
memstore 离线自测 —— 不依赖 Ollama，用假压缩器验证结构化记忆库的全部核心逻辑。

用法：python test_memstore.py
覆盖：写入/去重、标签检索（任一/全匹配）、中文全文检索、相关检索、
     二次压缩、三次压缩并归档、遗忘、FTS 随压缩同步。
"""

import os
import shutil
import tempfile
import time

from memstore import MemStore, MaintenanceConfig, run_maintenance

FAILED = []


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        FAILED.append(name)


def main():
    base = tempfile.mkdtemp(prefix="memtest_")
    try:
        cfg = MaintenanceConfig(stage2_days=7, stage3_days=21, forget_days=30)
        s = MemStore("test-model", base_dir=base, config=cfg)

        print("== 写入 / 去重 ==")
        s.add("项目使用 qwen3:0.6b 部署，端口 8000", tags=["部署", "qwen3", "端口"], mtype="fact", importance=0.8)
        s.add("用户偏好中文回复", tags=["偏好"], mtype="preference", importance=0.6)
        s.add("决定把记忆存到 SQLite", tags=["决定", "记忆"], mtype="decision", importance=0.7)
        check("写入 3 条", s.count() == 3)
        check("内容去重", s.add("用户偏好中文回复", tags=["偏好"], mtype="preference", importance=0.6) is None)

        print("== 标签检索 ==")
        check("单标签命中", [m["content"] for m in s.search_by_tags(["部署"])]
              == ["项目使用 qwen3:0.6b 部署，端口 8000"])
        check("多标签(全匹配)", len(s.search_by_tags(["决定", "记忆"], match_all=True)) == 1)

        print("== 全文检索（FTS5 trigram） ==")
        check("中文子串「端口」", len(s.search("端口")) == 1)
        check("英文「qwen3」", len(s.search("qwen3")) == 1)

        print("== 相关检索（注入用） ==")
        check("search_related", len(s.search_related("那个部署的端口是多少")) >= 1)

        def fake_compressor(item, level):
            return {"content": "[压缩%d] %s" % (level, item["content"][:20]), "tags": item.get("tags", [])}

        print("== 时间调度：8 天前 → 二次压缩 ==")
        s._conn.execute(
            "UPDATE memories SET created_at=?, updated_at=? WHERE content LIKE '%端口 8000%'",
            (time.time() - 8 * 86400, time.time() - 8 * 86400),
        )
        s._conn.commit()
        st = run_maintenance(s, fake_compressor)
        check("二次压缩计数", st["compressed"] == 1)
        check("level=1", [m["level"] for m in s.all_active() if "压缩1" in m["content"]] == [1])

        print("== 时间调度：25 天前 → 三次压缩并归档 ==")
        s._conn.execute(
            "UPDATE memories SET created_at=?, updated_at=? WHERE content LIKE '%压缩1%'",
            (time.time() - 25 * 86400, time.time() - 25 * 86400),
        )
        s._conn.commit()
        st = run_maintenance(s, fake_compressor)
        check("归档计数", st["archived"] == 1 and s.count_archive() == 1)
        check("归档仍可检索", len(s.search("压缩2", include_archive=True)) == 1)

        print("== 时间调度：40 天前 → 遗忘 ==")
        s._conn.execute(
            "UPDATE memories SET created_at=?, updated_at=? WHERE content LIKE '%中文回复%'",
            (time.time() - 40 * 86400, time.time() - 40 * 86400),
        )
        s._conn.commit()
        st = run_maintenance(s, fake_compressor)
        check("遗忘计数", st["forgotten"] == 1)
        check("遗忘审计日志", os.path.exists(os.path.join(s.archive_dir, "forgotten.log")))

        print("== FTS 随压缩同步 ==")
        check("旧词「8000」已不可检索", len(s.search("8000", include_archive=True)) == 0)

        s.close()
        print()
        if FAILED:
            print(f"结果：{len(FAILED)} 项失败 -> {FAILED}")
            return 1
        print("结果：全部通过 ✅")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
