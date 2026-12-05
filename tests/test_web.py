import io
import sqlite3
import threading
import time

import pytest

from app.db import connect, fetch_pairs_in_range, init_db, replace_table, table_meta
from app.scoring import ScoreRow, count_reversals
from app.web import create_app


@pytest.fixture()
def app(tmp_path):
    app = create_app(db_path=str(tmp_path / "test.db"))
    app.config.update(TESTING=True)
    return app


@pytest.fixture()
def client(app):
    return app.test_client()


OLD_CSV = b"\xef\xbb\xbf\xe7\xad\x94\xe5\x8d\xb7\xe5\x8f\xb7,\xe5\x88\x86\xe6\x95\xb0\nA,90\nB,80\nC,70\nD,60\n"
NEW_CSV = b"id,score\nA,60\nB,85\nC,75\nD,90\n"


def _upload(client, table, content, filename="x.csv"):
    return client.post(
        f"/upload/{table}",
        data={"csv_file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
        follow_redirects=True,
    )


def test_index_renders_empty_state(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "当前已提交数据状态".encode() in resp.data


def test_full_flow_upload_and_query(client):
    resp = _upload(client, "scores_old", OLD_CSV)
    assert "整表换报成功".encode() in resp.data
    resp = _upload(client, "scores_new", NEW_CSV)
    assert "整表换报成功".encode() in resp.data

    # 旧评 60~90 全部参算（4 份）
    resp = client.post(
        "/query", data={"low": "60", "high": "90"}, follow_redirects=True
    )
    text = resp.data.decode()
    assert "参算答卷数" in text
    assert ">4<" in text  # 参算答卷数
    # 手算反转对：
    # 旧评顺序 D60 C70 B80 A90；新评 D90 C75 B85 A60
    # D 对 A：60<90 而 90>60 反转；D 对 B：60<80 而 90>85 反转；D 对 C：60<70 而 90>75 反转
    # C 对 A：70<90 而 75>60 反转；B 对 A：80<90 而 85>60 反转；C 对 B：70<80 而 75<85 同向
    assert ">5<" in text  # 反转对数
    assert "复核样例" in text


def test_range_filters_and_missing_papers_excluded(client, tmp_path):
    _upload(client, "scores_old", b"id,s\nA,90\nB,80\nC,70\nONLYOLD,55\n")
    _upload(client, "scores_new", b"id,s\nA,60\nB,85\nC,75\nONLYNEW,50\n")
    resp = client.post(
        "/query", data={"low": "70", "high": "90"}, follow_redirects=True
    )
    text = resp.data.decode()
    assert ">3<" in text  # 仅 A/B/C 参算，ONLYOLD/ONLYNEW 被排除
    # A90->60, B80->85, C70->75：B、C 对 A 各反转 1 对，共 2
    assert ">2<" in text


def test_invalid_upload_keeps_old_data(client, app):
    _upload(client, "scores_old", OLD_CSV)
    bad = b"id,score\nA,90\nA,80\n"  # 重复答卷号
    resp = _upload(client, "scores_old", bad)
    assert "换报失败，已保留原表".encode() in resp.data

    # 分数越界同样拒绝
    resp = _upload(client, "scores_old", b"id,s\nA,150\n")
    assert "换报失败".encode() in resp.data

    with app.app_context():
        conn = app.get_conn()
        meta = table_meta(conn)
        assert meta["scores_old"]["row_count"] == 4  # 旧表完好


def test_empty_file_rejected(client):
    resp = _upload(client, "scores_old", b"")
    assert "换报失败".encode() in resp.data


def test_query_validation(client):
    for payload in [
        {"low": "a", "high": "90"},
        {"low": "90", "high": "60"},
        {"low": "-1", "high": "90"},
        {"low": "0", "high": "101"},
    ]:
        resp = client.post("/query", data=payload, follow_redirects=True)
        assert "区间".encode() in resp.data or "整数".encode() in resp.data


def test_load_sample_button(client, app):
    resp = client.post("/load-sample", follow_redirects=True)
    assert resp.status_code == 200
    assert "样例".encode() in resp.data
    with app.app_context():
        conn = app.get_conn()
        meta = table_meta(conn)
        assert meta["scores_old"]["row_count"] == 14
        assert meta["scores_new"]["row_count"] == 14


def test_sample_query_has_reversals(client):
    client.post("/load-sample", follow_redirects=True)
    resp = client.post(
        "/query", data={"low": "70", "high": "95"}, follow_redirects=True
    )
    text = resp.data.decode()
    assert "反转对数" in text
    assert "复核样例" in text


def test_replace_is_atomic_on_db_error(tmp_path):
    db = str(tmp_path / "atomic.db")
    conn = connect(db)
    init_db(conn)
    good = [ScoreRow(f"P{i}", i) for i in range(3)]
    replace_table(conn, "scores_old", good, "good.csv")

    # 破坏 CHECK 约束：直接构造非法行，replace_table 应整体回滚
    bad = [ScoreRow("X", 50), ScoreRow("Y", 999)]
    with pytest.raises(sqlite3.IntegrityError):
        replace_table(conn, "scores_old", bad, "bad.csv")
    assert table_meta(conn)["scores_old"]["row_count"] == 3
    rows = conn.execute("SELECT paper_id FROM scores_old ORDER BY paper_id").fetchall()
    assert [r[0] for r in rows] == ["P0", "P1", "P2"]
    conn.close()


def test_concurrent_read_during_write(tmp_path):
    """换报写入期间，查询要么读到旧快照要么读到新快照，不能读到半张表。"""
    db = str(tmp_path / "conc.db")
    conn = connect(db)
    init_db(conn)
    replace_table(
        conn,
        "scores_old",
        [ScoreRow(f"P{i}", 50) for i in range(20)],
        "old.csv",
    )
    replace_table(
        conn,
        "scores_new",
        [ScoreRow(f"P{i}", 50) for i in range(20)],
        "new.csv",
    )
    conn.commit()
    conn.close()

    errors = []
    seen_counts = set()

    def reader():
        try:
            c = connect(db)
            deadline = time.time() + 5
            while time.time() < deadline:
                pairs = fetch_pairs_in_range(c, 0, 100)
                seen_counts.add(len(pairs))
                r = count_reversals(pairs)
                assert r.paper_count == len(pairs)
            c.close()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def writer():
        c = connect(db)
        # 换报保持与新评表相同的答卷号集合（P0..P19），只改分数，
        # 因此任一已提交快照下 JOIN 行数都应是完整的 20。
        for k in range(5):
            rows = [ScoreRow(f"P{i}", 60 + (k % 40)) for i in range(20)]
            replace_table(c, "scores_old", rows, f"w{k}.csv")
            time.sleep(0.05)
        c.close()

    t_read = threading.Thread(target=reader)
    t_write = threading.Thread(target=writer)
    t_read.start()
    t_write.start()
    t_write.join()
    t_read.join()

    assert not errors
    # 读快照只能看到完整已提交表（20 行 JOIN 结果），绝不应出现中间行数
    assert seen_counts == {20}
