"""SQLite 持久化层。

- scores_old / scores_new 两张表按匿名答卷号保存整表评分。
- 换报在单个事务内完成：先全部校验，再 DELETE + 批量 INSERT，
  任何一步失败则回滚，旧数据照旧可用。
- WAL 模式下读写不互斥；查询在一个只读事务（同一快照）里读两张表，
  保证换报期间查询看到的是同一已提交状态。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, List, Optional, Sequence, Tuple

from .scoring import ScoreRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS scores_old (
    paper_id TEXT PRIMARY KEY,
    score    INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100)
);
CREATE TABLE IF NOT EXISTS scores_new (
    paper_id TEXT PRIMARY KEY,
    score    INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100)
);
CREATE TABLE IF NOT EXISTS upload_meta (
    table_name TEXT PRIMARY KEY CHECK (table_name IN ('scores_old', 'scores_new')),
    row_count  INTEGER NOT NULL,
    filename   TEXT,
    uploaded_at TEXT NOT NULL
);
"""

VALID_TABLES = ("scores_old", "scores_new")


def connect(db_path: str, timeout: float = 30.0) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=timeout)
    conn.row_factory = sqlite3.Row
    # WAL 让换报写入与网页查询并发执行；foreign_keys 仅作常规加固。
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def replace_table(
    conn: sqlite3.Connection,
    table_name: str,
    rows: Sequence[ScoreRow],
    filename: Optional[str],
) -> int:
    """整表换报。单事务原子替换，失败抛异常并回滚，旧表保持不变。"""
    if table_name not in VALID_TABLES:
        raise ValueError(f"非法表名：{table_name}")
    if not rows:
        raise ValueError("换报数据为空，已拒绝以保留现有数据")

    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(f"DELETE FROM {table_name}")
        conn.executemany(
            f"INSERT INTO {table_name} (paper_id, score) VALUES (?, ?)",
            [(r.paper_id, r.score) for r in rows],
        )
        conn.execute(
            "INSERT INTO upload_meta (table_name, row_count, filename, uploaded_at)"
            " VALUES (?, ?, ?, ?)"
            " ON CONFLICT(table_name) DO UPDATE SET"
            " row_count=excluded.row_count,"
            " filename=excluded.filename,"
            " uploaded_at=excluded.uploaded_at",
            (
                table_name,
                len(rows),
                filename,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return len(rows)


def table_meta(conn: sqlite3.Connection) -> dict:
    out = {}
    for table_name in VALID_TABLES:
        row = conn.execute(
            "SELECT row_count, filename, uploaded_at FROM upload_meta"
            " WHERE table_name = ?",
            (table_name,),
        ).fetchone()
        count = conn.execute(
            f"SELECT COUNT(*) AS c FROM {table_name}"
        ).fetchone()["c"]
        out[table_name] = {
            "row_count": count,
            "filename": row["filename"] if row else None,
            "uploaded_at": row["uploaded_at"] if row else None,
        }
    return out


@contextmanager
def read_snapshot(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """开启一个只读事务，事务内两次读表落在同一已提交快照上。"""
    conn.execute("BEGIN")
    try:
        yield conn
    finally:
        conn.rollback()


def fetch_pairs_in_range(
    conn: sqlite3.Connection, low: int, high: int
) -> List[Tuple[str, int, int]]:
    """取旧评落在 [low, high] 且两版都有分的答卷，按旧评分升序返回。"""
    with read_snapshot(conn):
        cur = conn.execute(
            """
            SELECT o.paper_id AS paper_id,
                   o.score    AS old_score,
                   n.score    AS new_score
              FROM scores_old AS o
              JOIN scores_new AS n
                ON n.paper_id = o.paper_id
             WHERE o.score BETWEEN ? AND ?
             ORDER BY o.score ASC, o.paper_id ASC
            """,
            (low, high),
        )
        return [
            (r["paper_id"], int(r["old_score"]), int(r["new_score"]))
            for r in cur.fetchall()
        ]
