import pytest

from app.scoring import CSVParseError, parse_score_csv


def test_parse_basic_with_header():
    content = "答卷号,分数\nP01,88\nP02, 60 \n".encode("utf-8")
    rows = parse_score_csv(content)
    assert [(r.paper_id, r.score) for r in rows] == [("P01", 88), ("P02", 60)]


def test_parse_without_header_and_bom():
    content = b"\xef\xbb\xbfP01,0\nP02,100\n"
    rows = parse_score_csv(content)
    assert [(r.paper_id, r.score) for r in rows] == [("P01", 0), ("P02", 100)]


def test_parse_blank_lines_tolerated():
    rows = parse_score_csv(b"id,score\n\nP1,50\n\nP2,51\n")
    assert len(rows) == 2


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"   \n",
        b"id,score\n",                       # 只有表头
        b"P1\n",                             # 缺列
        b"P1,\n",                            # 分数空
        b"P1,abc\n",                         # 非整数
        b"P1,101\n",                         # 超上限
        b"P1,-1\n",                          # 低于下限
        b",80\n",                            # 答卷号空
        b"P1,80\nP1,90\n",                   # 答卷号重复
        b"\xff\xfe\x00bad",                  # 非 UTF-8
    ],
)
def test_parse_rejects_bad_inputs(content):
    with pytest.raises(CSVParseError):
        parse_score_csv(content)


def test_parse_header_only_after_skip_still_errors_when_data_bad():
    # 首行表头跳过，第二行仍非法
    with pytest.raises(CSVParseError):
        parse_score_csv(b"id,score\nP1,200\n")
