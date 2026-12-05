"""评分 CSV 解析与反转对统计。

规则：
- CSV 两列：匿名答卷号、分数（0～100 整数），允许带表头。
- 反转对：两份评分都在区间内、答卷号不同，旧评 A 高于 B 而新评 A 低于 B
  （或反之），即旧评与新评的高低关系恰好相反；任一版同分都不算。
- 统计算法用树状数组（Fenwick tree）按分数桶聚合，时间 O(n log 101)，
  只累计"对的数量"，不逐对枚举。
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

MIN_SCORE = 0
MAX_SCORE = 100


class CSVParseError(ValueError):
    """CSV 内容不符合上报格式。"""


@dataclass(frozen=True)
class ScoreRow:
    paper_id: str
    score: int


def parse_score_csv(content: bytes) -> List[ScoreRow]:
    """解析整表换报的 CSV 字节内容，全部校验通过才返回。

    校验失败抛 CSVParseError，由调用方保留旧表不变。
    """
    if content is None or not content.strip():
        raise CSVParseError("文件为空，请上传包含答卷号和分数的 CSV")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CSVParseError("文件不是 UTF-8 编码的 CSV") from exc

    rows: List[ScoreRow] = []
    seen: Dict[str, int] = {}
    reader = csv.reader(io.StringIO(text))
    try:
        records = list(reader)
    except csv.Error as exc:
        raise CSVParseError(f"CSV 格式无法解析：{exc}") from exc

    for line_no, raw in enumerate(records, start=1):
        if not raw or all(cell.strip() == "" for cell in raw):
            continue  # 容忍空行
        if len(raw) < 2:
            raise CSVParseError(f"第 {line_no} 行不足两列，应为：答卷号,分数")

        paper_id = raw[0].strip()
        score_text = raw[1].strip()
        if not paper_id:
            raise CSVParseError(f"第 {line_no} 行答卷号为空")

        # 首行若分数列不是整数，视为表头跳过。
        if line_no == 1 and not _is_int(score_text):
            continue
        if not _is_int(score_text):
            raise CSVParseError(
                f"第 {line_no} 行分数 {score_text!r} 不是整数"
            )
        score = int(score_text)
        if not MIN_SCORE <= score <= MAX_SCORE:
            raise CSVParseError(
                f"第 {line_no} 行分数 {score} 超出 0～100 范围"
            )
        if paper_id in seen:
            raise CSVParseError(
                f"答卷号 {paper_id} 在第 {seen[paper_id]} 行和第 {line_no} 行重复"
            )
        seen[paper_id] = line_no
        rows.append(ScoreRow(paper_id=paper_id, score=score))

    if not rows:
        raise CSVParseError("未解析到任何有效评分记录，请检查表头与数据行")
    return rows


def _is_int(text: str) -> bool:
    if not text:
        return False
    body = text[1:] if text[0] in "+-" else text
    return body.isdigit()


@dataclass(frozen=True)
class PaperScores:
    """一份答卷在两版评分下的分数，用于反转对复核样例。"""

    paper_id: str
    old_score: int
    new_score: int


@dataclass(frozen=True)
class ReversalResult:
    paper_count: int          # 参算答卷数（区间内两版都有分）
    reversal_pairs: int       # 反转对数（仅计数，未逐对枚举）
    example: Optional[Tuple[PaperScores, PaperScores]]  # 一对复核样例，可为空


def count_reversals(pairs: Sequence[Tuple[str, int, int]]) -> ReversalResult:
    """统计反转对数。

    :param pairs: (答卷号, 旧评分, 新评分)，调用方已保证旧评落在查询区间且
                  两版都有分。本函数不再按区间过滤；内部按旧评分排序后处理，
                  不依赖调用方的传入顺序。
    """
    n = len(pairs)
    if n < 2:
        # 单份答卷无法构成任何对，也没有可复核的反转样例。
        return ReversalResult(paper_count=n, reversal_pairs=0, example=None)

    pairs = sorted(pairs, key=lambda item: (item[1], item[0]))

    # 按旧评分升序处理。维护已处理答卷在"新评分"上的桶计数。
    # 当前答卷旧评严格大于此前所有答卷（同旧评分桶处理），
    # 反转对 = 此前新评严格大于当前新评的答卷数。
    bit = Fenwick(MAX_SCORE + 1)
    # 记录每个新评分桶里一个已处理答卷，用于取复核样例（不保存配对关系）。
    sample_by_new_score: Dict[int, Tuple[str, int, int]] = {}

    total = 0
    example: Optional[Tuple[PaperScores, PaperScores]] = None
    i = 0
    while i < n:
        j = i
        while j < n and pairs[j][1] == pairs[i][1]:
            j += 1
        group = pairs[i:j]
        # 同一旧评分的答卷之间旧评同分，不可能互为反转对：先查询后入桶。
        for paper_id, old_score, new_score in group:
            # 已入桶答卷中新评 > new_score 的数量（prefix_sum 含等于，故相减得严格大于）
            greater = bit.total() - bit.prefix_sum(new_score)
            total += greater
            if example is None and greater > 0:
                # 任取一个新评更高的已处理答卷作为复核样例（不枚举全部配对）。
                higher = _find_sample_with_higher_new_score(
                    sample_by_new_score, new_score
                )
                if higher is not None:
                    example = (
                        PaperScores(higher[0], higher[1], higher[2]),  # 旧评低、新评高
                        PaperScores(paper_id, old_score, new_score),   # 旧评高、新评低
                    )
        for paper_id, old_score, new_score in group:
            bit.add(new_score, 1)
            sample_by_new_score.setdefault(
                new_score, (paper_id, old_score, new_score)
            )
        i = j

    return ReversalResult(paper_count=n, reversal_pairs=total, example=example)


def _find_sample_with_higher_new_score(
    samples: Dict[int, Tuple[str, int, int]], threshold: int
) -> Optional[Tuple[str, int, int]]:
    for new_score in range(threshold + 1, MAX_SCORE + 1):
        if new_score in samples:
            return samples[new_score]
    return None


class Fenwick:
    """下标 0..size-1 的树状数组，prefix_sum(k) 统计 <= k 的元素数。"""

    def __init__(self, size: int) -> None:
        self._size = size
        self._tree = [0] * (size + 1)  # 内部使用 1 基下标
        self._total = 0

    def add(self, index: int, delta: int) -> None:
        self._total += delta
        pos = index + 1
        while pos <= self._size:
            self._tree[pos] += delta
            pos += pos & -pos

    def prefix_sum(self, index: int) -> int:
        """返回键值 <= index 的累计计数。"""
        pos = index + 1
        total = 0
        while pos > 0:
            total += self._tree[pos]
            pos -= pos & -pos
        return total

    def total(self) -> int:
        return self._total
