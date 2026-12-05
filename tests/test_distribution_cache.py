"""新增功能测试：分布计数、分布指纹、区间缓存复用/失效、旧卷迁移、
跨进程共享、复核样例真实性、汇总与明细同事务原子性。"""

import itertools
import os
import random
import sqlite3
import subprocess
import sys

import pytest

from app.db import (
    connect,
    fetch_distribution_in_range,
    fetch_pairs_in_range,
    init_db,
    query_range,
    read_snapshot,
    replace_table,
    table_meta,
)
from app.scoring import (
    ScoreRow,
    count_reversals,
    count_reversals_from_distribution,
    distribution_signature,
)


# ---------------------------------------------------------------------------
# 纯算法层：分布计数与逐卷计数同口径，对拍暴力解
# ---------------------------------------------------------------------------


def brute_force(pairs):
    total = 0
    for (_, old_a, new_a), (_, old_b, new_b) in itertools.combinations(pairs, 2):
        if old_a == old_b or new_a == new_b:
            continue
        if (old_a - old_b) * (new_a - new_b) < 0:
            total += 1
    return total


def _to_distribution(pairs):
    bucket = {}
    for _, old, new in pairs:
        bucket[(old, new)] = bucket.get((old, new), 0) + 1
    return [(o, n, c) for (o, n), c in bucket.items()]


def test_distribution_matches_paper_level_and_brute_force():
    rng = random.Random(20261205)
    for _ in range(300):
        n = rng.randint(0, 50)
        pairs = [
            (f"P{i:03d}", rng.randint(0, 100), rng.randint(0, 100))
            for i in range(n)
        ]
        dist = _to_distribution(pairs)
        r_paper = count_reversals(pairs)
        r_dist = count_reversals_from_distribution(dist)
        assert r_dist.paper_count == n
        assert r_dist.reversal_pairs == r_paper.reversal_pairs
        assert r_dist.reversal_pairs == brute_force(pairs)
        if r_dist.reversal_pairs > 0:
            (lo, hn), (ho, ln) = r_dist.example_buckets
            assert lo < ho and hn > ln
        else:
            assert r_dist.example_buckets is None


def test_distribution_input_order_independent():
    dist = [(70, 90, 2), (80, 60, 1), (75, 95, 3)]
    shuffled = list(reversed(dist))
    a = count_reversals_from_distribution(dist)
    b = count_reversals_from_distribution(shuffled)
    assert (a.paper_count, a.reversal_pairs, a.example_buckets) == (
        b.paper_count,
        b.reversal_pairs,
        b.example_buckets,
    )


def test_signature_stable_sensitive_and_order_free():
    d1 = [(70, 80, 2), (90, 60, 1)]
    d1_perm = [(90, 60, 1), (70, 80, 2)]
    assert distribution_signature(d1) == distribution_signature(d1_perm)

    # 人数变化（同一区间组合参算人数变了）→ 指纹变
    d2 = [(70, 80, 3), (90, 60, 1)]
    assert distribution_signature(d1) != distribution_signature(d2)
    # 分数组合变化 → 指纹变
    d3 = [(70, 81, 2), (90, 60, 1)]
    assert distribution_signature(d1) != distribution_signature(d3)
    # 空分布有稳定指纹
    assert distribution_signature([]) == distribution_signature([])


def test_two_equal_old_papers_swap_new_scores_keeps_count():
    # 两份旧评同分（均 80）的答卷，对调新评后：
    # (80,70)/(80,90) -> (80,90)/(80,70)，分布多重集不变，反转对数不变。
    pairs_before = [("X", 80, 70), ("Y", 80, 90), ("Z", 90, 60)]
    pairs_after = [("X", 80, 90), ("Y", 80, 70), ("Z", 90, 60)]
    dist_before = _to_distribution(pairs_before)
    dist_after = _to_distribution(pairs_after)
    assert distribution_signature(dist_before) == distribution_signature(dist_after)
    rb = count_reversals_from_distribution(dist_before)
    ra = count_reversals_from_distribution(dist_after)
    assert rb.reversal_pairs == ra.reversal_pairs == brute_force(pairs_before)


# ---------------------------------------------------------------------------
# 持久化层 fixture 与辅助
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path):
    path = str(tmp_path / "test.db")
    conn = connect(path)
    init_db(conn)
    conn.close()
    return path


def _upload_rows(path, table, rows, name="x.csv"):
    conn = connect(path)
    try:
        replace_table(conn, table, rows, name)
    finally:
        conn.close()


def _distribution_map(path, low=0, high=100):
    conn = connect(path)
    try:
        with read_snapshot(conn):
            rows = fetch_distribution_in_range(conn, low, high)
        return {(o, n): c for o, n, c in rows}
    finally:
        conn.close()


def test_replace_rebuilds_distribution_in_same_commit(db_path):
    old = [ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("C", 80)]
    new = [ScoreRow("A", 60), ScoreRow("B", 90), ScoreRow("C", 70)]
    _upload_rows(db_path, "scores_old", old, "old.csv")
    _upload_rows(db_path, "scores_new", new, "new.csv")

    dist = _distribution_map(db_path)
    # B、C 旧评同为 80，新评分别 90、70；A 旧 90 新 60
    assert dist == {(90, 60): 1, (80, 90): 1, (80, 70): 1}

    # 只换报旧评：汇总随之整体重建（明细与汇总同一事务生效）
    _upload_rows(db_path, "scores_old", [ScoreRow("A", 85), ScoreRow("B", 80), ScoreRow("C", 80)])
    dist = _distribution_map(db_path)
    assert dist == {(85, 60): 1, (80, 90): 1, (80, 70): 1}


def test_distribution_excludes_papers_missing_either_version(db_path):
    _upload_rows(db_path, "scores_old", [
        ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("ONLYOLD", 70)
    ])
    _upload_rows(db_path, "scores_new", [
        ScoreRow("A", 60), ScoreRow("B", 85), ScoreRow("ONLYNEW", 50)
    ])
    dist = _distribution_map(db_path)
    # ONLYOLD / ONLYNEW 不参算，汇总里只有 A、B 两个桶
    assert sum(dist.values()) == 2
    assert set(dist) == {(90, 60), (80, 85)}


def test_failed_replace_keeps_old_detail_and_distribution(db_path):
    good_old = [ScoreRow(f"P{i}", 50 + i) for i in range(4)]
    good_new = [ScoreRow(f"P{i}", 60 + i) for i in range(4)]
    _upload_rows(db_path, "scores_old", good_old)
    _upload_rows(db_path, "scores_new", good_new)
    before = _distribution_map(db_path)

    conn = connect(db_path)
    # 空数据被业务层拒绝
    with pytest.raises(ValueError):
        replace_table(conn, "scores_old", [], "empty.csv")
    # 触发 CHECK 约束失败：明细与汇总必须一起回滚
    conn2 = connect(db_path)
    init_db(conn2)
    with pytest.raises(sqlite3.IntegrityError):
        conn2.execute("BEGIN IMMEDIATE")
        conn2.execute("DELETE FROM scores_old")
        conn2.execute("INSERT INTO scores_old (paper_id, score) VALUES ('X', 999)")
        conn2.commit()
    conn2.rollback()
    conn2.close()
    conn.close()

    assert _distribution_map(db_path) == before
    assert table_meta(connect(db_path))["scores_old"]["row_count"] == 4


# ---------------------------------------------------------------------------
# 区间查询：首次新算、二次复用、分布变化失效、复核样例真实
# ---------------------------------------------------------------------------


def test_query_first_fresh_then_reused(db_path):
    old = [ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("C", 70), ScoreRow("D", 60)]
    new = [ScoreRow("A", 60), ScoreRow("B", 85), ScoreRow("C", 75), ScoreRow("D", 90)]
    _upload_rows(db_path, "scores_old", old)
    _upload_rows(db_path, "scores_new", new)

    conn = connect(db_path)
    r1 = query_range(conn, 60, 90)
    assert r1.reused is False
    assert r1.paper_count == 4
    assert r1.reversal_pairs == 5  # 与 test_web 手算值一致

    r2 = query_range(conn, 60, 90)
    assert r2.reused is True
    assert r2.reversal_pairs == r1.reversal_pairs
    assert r2.paper_count == r1.paper_count
    assert r2.computed_at == r1.computed_at  # 复用沿用上次出数时间
    assert r2.signature == r1.signature

    # 缓存表确实落库（跨 worker 共享的前提）
    row = conn.execute(
        "SELECT reversal_pairs FROM range_count_cache WHERE low=60 AND high=90"
    ).fetchone()
    assert row["reversal_pairs"] == 5
    conn.close()


def test_cache_invalidated_when_distribution_changes(db_path):
    old = [ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("C", 70), ScoreRow("D", 60)]
    new = [ScoreRow("A", 60), ScoreRow("B", 85), ScoreRow("C", 75), ScoreRow("D", 90)]
    _upload_rows(db_path, "scores_old", old)
    _upload_rows(db_path, "scores_new", new)

    conn = connect(db_path)
    r1 = query_range(conn, 60, 90)
    assert r1.reused is False

    # 改变区间内 (旧分, 新分) 组合人数：把 A 的新评改为 90（与 D 同新评分）
    _upload_rows(db_path, "scores_new", [
        ScoreRow("A", 90), ScoreRow("B", 85), ScoreRow("C", 75), ScoreRow("D", 90)
    ])
    r2 = query_range(conn, 60, 90)
    assert r2.reused is False  # 指纹变了 → 按新分布重新计数
    assert r2.signature != r1.signature

    # 与逐卷口径对拍
    pairs = fetch_pairs_in_range(conn, 60, 90)
    assert r2.reversal_pairs == count_reversals(pairs).reversal_pairs

    r3 = query_range(conn, 60, 90)
    assert r3.reused is True  # 新分布下再次查询即复用
    conn.close()


def test_equal_old_swap_reuses_count_and_refreshes_real_example(db_path):
    # 场景还原：两份旧评同分答卷对调新评分。分布多重集不变 → 复用反转对数。
    old = [ScoreRow("X", 80), ScoreRow("Y", 80), ScoreRow("Z", 90)]
    new_v1 = [ScoreRow("X", 70), ScoreRow("Y", 90), ScoreRow("Z", 60)]
    _upload_rows(db_path, "scores_old", old)
    _upload_rows(db_path, "scores_new", new_v1, "new_v1.csv")

    conn = connect(db_path)
    r1 = query_range(conn, 0, 100)
    assert r1.reused is False
    assert r1.example is not None
    first_example_ids = (r1.example[0].paper_id, r1.example[1].paper_id)

    # 对调 X、Y 的新评分（仅换报新评表）
    new_v2 = [ScoreRow("X", 90), ScoreRow("Y", 70), ScoreRow("Z", 60)]
    _upload_rows(db_path, "scores_new", new_v2, "new_v2.csv")

    r2 = query_range(conn, 0, 100)
    # 分布 (80,70)/(80,90)/(90,60) 各 1 人不变 → 直接复用反转对数
    assert r2.reused is True
    assert r2.reversal_pairs == r1.reversal_pairs

    # 复核样例必须是本次快照里真实存在的反转两卷及两版分数
    assert r2.example is not None
    a, b = r2.example
    assert a.old_score < b.old_score and a.new_score > b.new_score
    # 样例答卷号与分数必须能在当前明细中对上
    cur = conn.execute(
        "SELECT o.score AS old_s, n.score AS new_s FROM scores_old o"
        " JOIN scores_new n ON n.paper_id=o.paper_id WHERE o.paper_id=?",
        (a.paper_id,),
    ).fetchone()
    assert (cur["old_s"], cur["new_s"]) == (a.old_score, a.new_score)
    cur = conn.execute(
        "SELECT o.score AS old_s, n.score AS new_s FROM scores_old o"
        " JOIN scores_new n ON n.paper_id=o.paper_id WHERE o.paper_id=?",
        (b.paper_id,),
    ).fetchone()
    assert (cur["old_s"], cur["new_s"]) == (b.old_score, b.new_score)
    conn.close()


def test_no_reversal_returns_no_example(db_path):
    _upload_rows(db_path, "scores_old", [ScoreRow("A", 60), ScoreRow("B", 80)])
    _upload_rows(db_path, "scores_new", [ScoreRow("A", 60), ScoreRow("B", 90)])
    conn = connect(db_path)
    r = query_range(conn, 0, 100)
    assert r.reversal_pairs == 0
    assert r.example is None
    conn.close()


def test_range_bounds_filter_at_distribution_level(db_path):
    _upload_rows(db_path, "scores_old", [
        ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("C", 70), ScoreRow("D", 50)
    ])
    _upload_rows(db_path, "scores_new", [
        ScoreRow("A", 60), ScoreRow("B", 85), ScoreRow("C", 75), ScoreRow("D", 90)
    ])
    conn = connect(db_path)
    r = query_range(conn, 70, 90)  # D(旧 50) 被区间排除
    assert r.paper_count == 3
    pairs = fetch_pairs_in_range(conn, 70, 90)
    assert r.reversal_pairs == count_reversals(pairs).reversal_pairs
    conn.close()


# ---------------------------------------------------------------------------
# 旧版数据卷迁移：没有汇总表时自动回填，已有数据免重传
# ---------------------------------------------------------------------------


def test_legacy_volume_migrates_distribution_without_reupload(tmp_path):
    path = str(tmp_path / "legacy.db")
    # 用裸连接造出"旧版本"库：只有两张明细表，没有新表
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE scores_old (paper_id TEXT PRIMARY KEY,"
        " score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100))"
    )
    conn.execute(
        "CREATE TABLE scores_new (paper_id TEXT PRIMARY KEY,"
        " score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100))"
    )
    conn.executemany("INSERT INTO scores_old VALUES (?, ?)", [("A", 90), ("B", 80)])
    conn.executemany("INSERT INTO scores_new VALUES (?, ?)", [("A", 60), ("B", 85)])
    conn.commit()
    conn.close()

    # 首次以新代码打开：init_db 自动建表并从既有明细回填汇总
    migrated = connect(path)
    init_db(migrated)
    with read_snapshot(migrated):
        dist = fetch_distribution_in_range(migrated, 0, 100)
    assert {(o, n): c for o, n, c in dist} == {(90, 60): 1, (80, 85): 1}

    # 明细原样保留，无需重新上传，且查询立即可用
    r = query_range(migrated, 0, 100)
    assert r.paper_count == 2
    migrated.close()


# ---------------------------------------------------------------------------
# 跨进程共享：另一个 Python 进程（等价于第二个 Gunicorn worker）
# 直接命中第一个进程写入的区间缓存
# ---------------------------------------------------------------------------


def test_cache_shared_across_processes(db_path):
    old = [ScoreRow("A", 90), ScoreRow("B", 80), ScoreRow("C", 70)]
    new = [ScoreRow("A", 60), ScoreRow("B", 85), ScoreRow("C", 75)]
    _upload_rows(db_path, "scores_old", old)
    _upload_rows(db_path, "scores_new", new)

    conn = connect(db_path)
    r1 = query_range(conn, 70, 90)
    assert r1.reused is False
    conn.close()

    code = (
        "import sys; sys.path.insert(0, %r);"
        "from app.db import connect, init_db, query_range;"
        "c = connect(%r); init_db(c); r = query_range(c, 70, 90);"
        "print('REUSED' if r.reused else 'FRESH', r.reversal_pairs, r.paper_count);"
        "c.close()"
    ) % (os.getcwd(), db_path)
    env = dict(os.environ)
    env["PYTHONPATH"] = "/tmp/pylibs"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().startswith(f"REUSED {r1.reversal_pairs} {r1.paper_count}")
