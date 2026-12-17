"""
结构化记忆库 —— 用 Python 标准库 sqlite3 + FTS5 充当"伪数据库"。

设计目标：把长对话里的"长期事实"抽出来，结构化 + 标签化 + 分层压缩，
随时间自动二次压缩、三次压缩、归档、遗忘，并支持按标签/关键词快速检索。

存储布局（按模型分目录，互不影响）：
  memory/<model>/memory.db              活跃记忆（SQLite 单文件）
  memory/<model>/archive/archive.db     三次压缩后归档的记忆（"另一个文件夹"）
  memory/<model>/archive/forgotten.log  遗忘审计（可选，保留被删内容）

压缩级别（level）：
  0 = 原始（提取时的一句话事实）
  1 = 二次压缩（默认 7 天后）
  2 = 三次压缩（默认 21 天后，完成后即归档到 archive/）
  —— 归档后默认第 30 天遗忘（删除）

时间点可自定义（MaintenanceConfig 或环境变量 STAGE2_DAYS / STAGE3_DAYS / FORGET_DAYS）。
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from memory import _sanitize_name

LEVEL_LABELS = {0: "原始", 1: "二次压缩", 2: "三次压缩"}
VALID_TYPES = ("fact", "decision", "preference", "task", "event")


@dataclass
class MaintenanceConfig:
    """记忆的时间调度（单位：天，均相对记忆的 created_at）。"""
    stage2_days: float = 7.0     # 二次压缩
    stage3_days: float = 21.0    # 三次压缩（完成后立即归档）
    forget_days: float = 30.0    # 遗忘（从活跃库或归档库删除）
    keep_forgotten_log: bool = True


def _bigrams(s: str) -> set:
    """中文/英文双字(双字符)子串集合，用于标签与查询的模糊匹配。"""
    s = (s or "").lower()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _clean_tags(tags) -> List[str]:
    if not tags:
        return []
    if isinstance(tags, str):
        tags = re.split(r"[,，、\s]+", tags)
    out: List[str] = []
    for t in tags:
        t = str(t).strip().lstrip("#")
        if t and t not in out:
            out.append(t)
    return out[:12]


class MemStore:
    def __init__(
        self,
        model: str,
        base_dir: str = "memory",
        config: Optional[MaintenanceConfig] = None,
    ):
        self.model = model
        self.config = config or MaintenanceConfig()
        self.dir = Path(base_dir) / _sanitize_name(model)
        self.archive_dir = self.dir / "archive"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.dir / "memory.db"
        self.archive_db_path = self.archive_dir / "archive.db"

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._fts = self._init_schema(self._conn)

        self._aconn = sqlite3.connect(self.archive_db_path)
        self._aconn.row_factory = sqlite3.Row
        self._init_schema(self._aconn)

    # ------------------------------------------------------------------ schema
    def _init_schema(self, conn: sqlite3.Connection) -> bool:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                mtype TEXT NOT NULL DEFAULT 'fact',
                tags TEXT NOT NULL DEFAULT '[]',
                importance REAL NOT NULL DEFAULT 0.5,
                level INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                source TEXT
            );
            CREATE TABLE IF NOT EXISTS memory_tags (
                memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                tag TEXT NOT NULL,
                PRIMARY KEY (memory_id, tag)
            );
            CREATE INDEX IF NOT EXISTS idx_tags ON memory_tags(tag);
            CREATE INDEX IF NOT EXISTS idx_level ON memories(level);
            CREATE INDEX IF NOT EXISTS idx_created ON memories(created_at);
            """
        )
        # FTS5 trigram：中文子串检索（需 SQLite >= 3.34），失败则回退 LIKE
        try:
            conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(content, tokenize='trigram');
                CREATE TRIGGER IF NOT EXISTS mem_fts_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS mem_fts_ad AFTER DELETE ON memories BEGIN
                    DELETE FROM memory_fts WHERE rowid = old.id;
                END;
                CREATE TRIGGER IF NOT EXISTS mem_fts_au AFTER UPDATE OF content ON memories BEGIN
                    DELETE FROM memory_fts WHERE rowid = old.id;
                    INSERT INTO memory_fts(rowid, content) VALUES (new.id, new.content);
                END;
                """
            )
            return True
        except sqlite3.OperationalError:
            return False

    def close(self) -> None:
        self._conn.close()
        self._aconn.close()

    # ------------------------------------------------------------------ 读取辅助
    @staticmethod
    def _decode(row: sqlite3.Row) -> dict:
        d = dict(row)
        try:
            d["tags"] = json.loads(d.get("tags") or "[]")
        except (json.JSONDecodeError, TypeError):
            d["tags"] = []
        d["level_label"] = LEVEL_LABELS.get(d.get("level", 0), str(d.get("level")))
        return d

    def _decode_row(self, row: sqlite3.Row, conn: sqlite3.Connection) -> dict:
        d = self._decode(row)
        d["_origin"] = "archive" if conn is self._aconn else "active"
        return d

    # ------------------------------------------------------------------ 写入
    def add(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        mtype: str = "fact",
        importance: float = 0.5,
        source: Optional[str] = None,
        now: Optional[float] = None,
    ):
        content = (content or "").strip()
        if not content:
            return None
        now = now if now is not None else time.time()
        tags = _clean_tags(tags)
        if mtype not in VALID_TYPES:
            mtype = "fact"
        if self._conn.execute(
            "SELECT 1 FROM memories WHERE content=? LIMIT 1", (content,)
        ).fetchone():
            return None  # 去重：内容完全相同则跳过
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO memories(content, mtype, tags, importance, level, created_at, updated_at, source) "
                "VALUES (?,?,?,?,0,?,?,?)",
                (content, mtype, json.dumps(tags, ensure_ascii=False), float(importance), now, now, source),
            )
            mid = cur.lastrowid
            for t in tags:
                self._conn.execute("INSERT INTO memory_tags(memory_id, tag) VALUES (?,?)", (mid, t))
        return mid

    def compress(self, memory_id: int, new_content: str, new_tags=None, target_level: int = 1) -> bool:
        row = self._conn.execute(
            "SELECT level, tags FROM memories WHERE id=?", (memory_id,)
        ).fetchone()
        if row is None:
            return False
        tags = _clean_tags(new_tags) if new_tags is not None else json.loads(row["tags"] or "[]")
        with self._conn:
            self._conn.execute(
                "UPDATE memories SET content=?, tags=?, level=?, updated_at=? WHERE id=?",
                (new_content, json.dumps(tags, ensure_ascii=False), int(target_level), time.time(), memory_id),
            )
            self._conn.execute("DELETE FROM memory_tags WHERE memory_id=?", (memory_id,))
            for t in tags:
                self._conn.execute("INSERT INTO memory_tags(memory_id, tag) VALUES (?,?)", (memory_id, t))
        return True

    def archive(self, memory_id: int) -> bool:
        """把一条记忆从活跃库搬到归档库（另一个文件夹）。"""
        row = self._conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            return False
        d = dict(row)
        with self._aconn:
            cur = self._aconn.execute(
                "INSERT INTO memories(content, mtype, tags, importance, level, created_at, updated_at, source) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (d["content"], d["mtype"], d["tags"], d["importance"], d["level"],
                 d["created_at"], d["updated_at"], d["source"]),
            )
            aid = cur.lastrowid
            for t in json.loads(d["tags"] or "[]"):
                self._aconn.execute("INSERT INTO memory_tags(memory_id, tag) VALUES (?,?)", (aid, t))
        with self._conn:
            self._conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return True

    def forget(self, memory_id: int, from_archive: bool = False) -> bool:
        conn = self._aconn if from_archive else self._conn
        row = conn.execute("SELECT content FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            return False
        if self.config.keep_forgotten_log:
            log_path = self.archive_dir / "forgotten.log"
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": time.time(),
                    "ts_human": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "from": "archive" if from_archive else "active",
                    "content": row["content"],
                }, ensure_ascii=False) + "\n")
        with conn:
            conn.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        return True

    # ------------------------------------------------------------------ 检索
    def _search_by_tags_in(self, conn, tags: List[str], match_all: bool, limit: int) -> List[dict]:
        ph = ",".join("?" * len(tags))
        if match_all:
            sql = (
                f"SELECT m.* FROM memories m JOIN memory_tags t ON t.memory_id=m.id "
                f"WHERE t.tag IN ({ph}) GROUP BY m.id HAVING COUNT(DISTINCT t.tag)=? "
                f"ORDER BY m.importance DESC, m.updated_at DESC LIMIT ?"
            )
            params = tags + [len(tags), limit]
        else:
            sql = (
                f"SELECT DISTINCT m.* FROM memories m JOIN memory_tags t ON t.memory_id=m.id "
                f"WHERE t.tag IN ({ph}) ORDER BY m.importance DESC, m.updated_at DESC LIMIT ?"
            )
            params = tags + [limit]
        return [self._decode_row(r, conn) for r in conn.execute(sql, params)]

    def search_by_tags(self, tags, match_all: bool = False, limit: int = 20, include_archive: bool = False) -> List[dict]:
        tags = _clean_tags(tags)
        if not tags:
            return []
        out = self._search_by_tags_in(self._conn, tags, match_all, limit)
        if include_archive:
            out += self._search_by_tags_in(self._aconn, tags, match_all, limit)
            out = out[:limit]
        return out

    def _search_in(self, conn, query: str, limit: int) -> List[dict]:
        q = (query or "").strip()
        if not q:
            return []
        compact = re.sub(r"\s+", "", q)
        if self._fts and len(compact) >= 3:
            phrase = '"' + q.replace('"', '""') + '"'
            try:
                rows = conn.execute(
                    "SELECT m.* FROM memory_fts f JOIN memories m ON m.id=f.rowid "
                    "WHERE memory_fts MATCH ? ORDER BY bm25(memory_fts), m.importance DESC LIMIT ?",
                    (phrase, limit),
                ).fetchall()
                if rows:
                    return [self._decode_row(r, conn) for r in rows]
            except sqlite3.OperationalError:
                pass
        # LIKE 兜底（也覆盖短于 3 字符的查询）
        like = "%" + q.replace("%", "").replace("_", "") + "%"
        rows = conn.execute(
            "SELECT * FROM memories WHERE content LIKE ? ORDER BY importance DESC, updated_at DESC LIMIT ?",
            (like, limit),
        ).fetchall()
        return [self._decode_row(r, conn) for r in rows]

    def search(self, query: str, limit: int = 20, include_archive: bool = False) -> List[dict]:
        out = self._search_in(self._conn, query, limit)
        if include_archive:
            out += self._search_in(self._aconn, query, limit)
            out = out[:limit]
        return out

    def search_related(self, text: str, limit: int = 5, include_archive: bool = False) -> List[dict]:
        """按标签命中 + 全文检索，合并去重，用于给模型注入相关记忆。"""
        q = (text or "").strip()
        if not q:
            return []
        known = [r["tag"] for r in self._conn.execute("SELECT DISTINCT tag FROM memory_tags")]
        if include_archive:
            known += [r["tag"] for r in self._aconn.execute("SELECT DISTINCT tag FROM memory_tags")]
        q_bigrams = _bigrams(q)
        matched = [t for t in dict.fromkeys(known) if t and (t in q or q in t or (_bigrams(t) & q_bigrams))]
        by_tag = self.search_by_tags(matched, limit=limit, include_archive=include_archive) if matched else []
        by_text = self.search(q, limit=limit, include_archive=include_archive)
        seen = {}
        for m in by_tag:
            seen[(m["_origin"], m["id"])] = m
        for m in by_text:
            if (m["_origin"], m["id"]) not in seen:
                seen[(m["_origin"], m["id"])] = m
        return list(seen.values())[:limit]

    # ------------------------------------------------------------------ 统计/遍历
    def all_tags(self, include_archive: bool = False) -> List[tuple]:
        out = self._all_tags_in(self._conn)
        if include_archive:
            out += self._all_tags_in(self._aconn)
        return out

    def _all_tags_in(self, conn) -> List[tuple]:
        rows = conn.execute(
            "SELECT tag, COUNT(*) c FROM memory_tags GROUP BY tag ORDER BY c DESC, tag"
        ).fetchall()
        return [(r["tag"], r["c"]) for r in rows]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def count_archive(self) -> int:
        return self._aconn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def all_active(self) -> List[dict]:
        rows = self._conn.execute("SELECT * FROM memories ORDER BY created_at").fetchall()
        return [self._decode_row(r, self._conn) for r in rows]

    def all_archive(self) -> List[dict]:
        rows = self._aconn.execute("SELECT * FROM memories ORDER BY created_at").fetchall()
        return [self._decode_row(r, self._aconn) for r in rows]


def run_maintenance(
    store: "MemStore",
    compressor: Optional[Callable] = None,
    now: Optional[float] = None,
) -> dict:
    """按时间调度处理记忆：二次压缩 → 三次压缩并归档 → 遗忘。

    compressor: 函数 f(memory_dict, target_level) -> dict(content, tags) 或 None。
                需要 LLM，传入 None 时只做"遗忘"，跳过压缩。
    """
    now = now if now is not None else time.time()
    cfg = store.config
    stats = {"compressed": 0, "archived": 0, "forgotten": 0, "skipped": 0}
    DAY = 86400.0

    for m in store.all_active():
        age_days = (now - m["created_at"]) / DAY
        if age_days >= cfg.forget_days:
            if store.forget(m["id"]):
                stats["forgotten"] += 1
            continue
        if age_days >= cfg.stage3_days and m["level"] < 2:
            if compressor is None:
                stats["skipped"] += 1
                continue
            res = compressor(m, 2)
            if res and res.get("content"):
                store.compress(m["id"], res["content"], res.get("tags"), target_level=2)
                store.archive(m["id"])
                stats["archived"] += 1
            else:
                stats["skipped"] += 1
            continue
        if age_days >= cfg.stage2_days and m["level"] < 1:
            if compressor is None:
                stats["skipped"] += 1
                continue
            res = compressor(m, 1)
            if res and res.get("content"):
                store.compress(m["id"], res["content"], res.get("tags"), target_level=1)
                stats["compressed"] += 1
            else:
                stats["skipped"] += 1

    for m in store.all_archive():
        age_days = (now - m["created_at"]) / DAY
        if age_days >= cfg.forget_days:
            if store.forget(m["id"], from_archive=True):
                stats["forgotten"] += 1

    return stats
