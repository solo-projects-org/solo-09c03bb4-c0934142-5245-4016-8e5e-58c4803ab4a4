"""SQLite 持久化层。

表结构：
- ``scores_old`` / ``scores_new``：按匿名答卷号保存整表评分（逐卷明细）。
- ``score_distribution``：(旧分, 新分) → 参算人数的汇总表，只含两版都有分的
  答卷（内连接聚合）。区间计数直接读它，省去逐卷评分表的联结。
- ``range_count_cache``：按区间 [low, high] 缓存上次出数，带分布指纹；
  指纹一致即复用反转对数，否则按当前分布重新计数并回写。多个 Gunicorn
  worker 共用同一个 SQLite 文件，因此缓存天然跨进程共享。

事务保证：
- 换报在单个事务内完成明细 DELETE + INSERT、汇总重建与元数据更新，
  任一步失败整体回滚，旧明细、旧汇总照旧可查（评分和汇总一起生效）。
- WAL 模式下读写不互斥；查询在一个只读事务（同一快照）里读汇总与明细，
  保证换报期间查询看到的是同一已提交状态。
- 旧版本 SQLite 数据卷没有两张新表时，``init_db`` 会从既有明细一次性
  回填汇总，已有的逐卷数据无需重新上传。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .scoring import (
    PaperScores,
    ScoreRow,
    count_reversals_from_distribution,
    distribution_signature,
)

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
CREATE TABLE IF NOT EXISTS score_distribution (
    old_score   INTEGER NOT NULL CHECK (old_score BETWEEN 0 AND 100),
    new_score   INTEGER NOT NULL CHECK (new_score BETWEEN 0 AND 100),
    paper_count INTEGER NOT NULL CHECK (paper_count > 0),
    PRIMARY KEY (old_score, new_score)
);
CREATE TABLE IF NOT EXISTS range_count_cache (
    low             INTEGER NOT NULL CHECK (low BETWEEN 0 AND 100),
    high            INTEGER NOT NULL CHECK (high BETWEEN 0 AND 100),
    signature       TEXT NOT NULL,
    paper_count     INTEGER NOT NULL,
    reversal_pairs  INTEGER NOT NULL,
    computed_at     TEXT NOT NULL,
    PRIMARY KEY (low, high)
);
"""

VALID_TABLES = ("scores_old", "scores_new")

# 由两版明细内连接重建汇总：只统计两版都有分的答卷，与查询口径一致。
REBUILD_DISTRIBUTION_SQL = """
INSERT OR IGNORE INTO score_distribution (old_score, new_score, paper_count)
SELECT o.score AS old_score,
       n.score AS new_score,
       COUNT(*) AS paper_count
  FROM scores_old AS o
  JOIN scores_new AS n ON n.paper_id = o.paper_id
 GROUP BY o.score, n.score
"""


@dataclass(frozen=True)
class RangeQueryResult:
    """一次区间查询的完整结果。"""

    low: int
    high: int
    paper_count: int
    reversal_pairs: int
    example: Optional[Tuple[PaperScores, PaperScores]]
    reused: bool            # True=复用区间缓存计数；False=按当前分布新算
    computed_at: str        # 本次出数时间（UTC，ISO 字符串；复用时为上次出数时间）
    signature: str          # 本次查询所用分布的指纹


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: str, timeout: float = 30.0) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=timeout)
    conn.row_factory = sqlite3.Row
    # WAL 让换报写入与网页查询并发执行；foreign_keys 仅作常规加固。
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """建表；若为旧版数据卷（有明细而无汇总），在事务内一次性回填汇总。"""
    conn.executescript(SCHEMA)
    conn.commit()

    dist_rows = conn.execute("SELECT COUNT(*) AS c FROM score_distribution").fetchone()
    detail_rows = conn.execute(
        "SELECT (SELECT COUNT(*) FROM scores_old)"
        " + (SELECT COUNT(*) FROM scores_new) AS c"
    ).fetchone()
    if dist_rows["c"] == 0 and detail_rows["c"] > 0:
        # 旧卷迁移：两个 worker 同时启动时允许并发回填，相同主键由
        # INSERT OR IGNORE 去重，结果幂等。
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(REBUILD_DISTRIBUTION_SQL)
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def replace_table(
    conn: sqlite3.Connection,
    table_name: str,
    rows: Sequence[ScoreRow],
    filename: Optional[str],
) -> int:
    """整表换报。

    单事务内原子完成：明细 DELETE + 批量 INSERT、汇总表重建、元数据更新。
    失败抛异常并回滚，旧明细与旧汇总同时保持不变。
    """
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
        # 评分明细已变，同一事务内重建汇总，保证两者要么一起生效要么一起回滚。
        conn.execute("DELETE FROM score_distribution")
        conn.execute(REBUILD_DISTRIBUTION_SQL)
        # 区间缓存不删除：分布指纹变化后旧缓存自动失效，指纹一致仍可复用。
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
                _utc_now(),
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
    """开启一个只读事务，事务内所有读表落在同一已提交快照上。"""
    conn.execute("BEGIN")
    try:
        yield conn
    finally:
        conn.rollback()


def fetch_pairs_in_range(
    conn: sqlite3.Connection, low: int, high: int
) -> List[Tuple[str, int, int]]:
    """取旧评落在 [low, high] 且两版都有分的答卷，按旧评分升序返回。

    保留逐卷入口（测试与外部脚本使用）；网页区间查询改走汇总表，见
    :func:`query_range`。
    """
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


def fetch_distribution_in_range(
    conn: sqlite3.Connection, low: int, high: int
) -> List[Tuple[int, int, int]]:
    """从汇总表读取区间内 (旧分, 新分, 人数) 分布，不联结逐卷评分表。

    须在 :func:`read_snapshot` 事务内调用，以与复核样例的补取共用同一快照。
    """
    cur = conn.execute(
        """
        SELECT old_score, new_score, paper_count
          FROM score_distribution
         WHERE old_score BETWEEN ? AND ?
         ORDER BY old_score ASC, new_score ASC
        """,
        (low, high),
    )
    return [
        (int(r["old_score"]), int(r["new_score"]), int(r["paper_count"]))
        for r in cur.fetchall()
    ]


def _get_cached_count(
    conn: sqlite3.Connection, low: int, high: int
) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT signature, paper_count, reversal_pairs, computed_at"
        " FROM range_count_cache WHERE low = ? AND high = ?",
        (low, high),
    ).fetchone()


def _upsert_cached_count(
    conn: sqlite3.Connection,
    low: int,
    high: int,
    signature: str,
    paper_count: int,
    reversal_pairs: int,
    computed_at: str,
) -> None:
    """回写区间计数（独立写事务，并发回写以最后提交者为准，内容等价）。"""
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO range_count_cache
                (low, high, signature, paper_count, reversal_pairs, computed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(low, high) DO UPDATE SET
                signature=excluded.signature,
                paper_count=excluded.paper_count,
                reversal_pairs=excluded.reversal_pairs,
                computed_at=excluded.computed_at
            """,
            (low, high, signature, paper_count, reversal_pairs, computed_at),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _pick_example_paper(
    conn: sqlite3.Connection, old_score: int, new_score: int
) -> Optional[PaperScores]:
    """在当前快照内取一个落在指定 (旧分, 新分) 桶的真实答卷。"""
    row = conn.execute(
        """
        SELECT o.paper_id AS paper_id,
               o.score    AS old_score,
               n.score    AS new_score
          FROM scores_old AS o
          JOIN scores_new AS n ON n.paper_id = o.paper_id
         WHERE o.score = ? AND n.score = ?
         LIMIT 1
        """,
        (old_score, new_score),
    ).fetchone()
    if row is None:
        return None
    return PaperScores(
        paper_id=row["paper_id"],
        old_score=int(row["old_score"]),
        new_score=int(row["new_score"]),
    )


def query_range(
    conn: sqlite3.Connection, low: int, high: int
) -> RangeQueryResult:
    """区间查询编排（同一快照内完成）。

    1. 直接从汇总表取区间内 (旧分, 新分, 人数) 分布并计算分布指纹；
    2. 该区间已有缓存且指纹一致 → 直接复用反转对数（复用）；
       指纹不一致或无缓存 → 按当前分布用树状数组重新计数（新算）并回写；
    3. 有反转时，在同一快照内从明细表补取一对真实反转答卷作为复核样例；
       样例始终取自本次快照，不随缓存复用。
    """
    with read_snapshot(conn):
        distribution = fetch_distribution_in_range(conn, low, high)
        signature = distribution_signature(distribution)
        dist_result = count_reversals_from_distribution(distribution)
        paper_count = dist_result.paper_count

        cached = _get_cached_count(conn, low, high)
        if cached is not None and cached["signature"] == signature:
            reused = True
            reversal_pairs = int(cached["reversal_pairs"])
            computed_at = cached["computed_at"]
        else:
            reused = False
            reversal_pairs = dist_result.reversal_pairs
            computed_at = _utc_now()

        example: Optional[Tuple[PaperScores, PaperScores]] = None
        if dist_result.example_buckets is not None:
            (low_old, high_new), (high_old, low_new) = dist_result.example_buckets
            paper_a = _pick_example_paper(conn, low_old, high_new)
            paper_b = _pick_example_paper(conn, high_old, low_new)
            if paper_a is not None and paper_b is not None:
                example = (paper_a, paper_b)

    if not reused:
        _upsert_cached_count(
            conn, low, high, signature, paper_count, reversal_pairs, computed_at
        )

    return RangeQueryResult(
        low=low,
        high=high,
        paper_count=paper_count,
        reversal_pairs=reversal_pairs,
        example=example,
        reused=reused,
        computed_at=computed_at,
        signature=signature,
    )
