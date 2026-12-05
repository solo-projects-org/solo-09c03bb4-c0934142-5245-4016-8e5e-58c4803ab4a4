import itertools
import random

from app.scoring import Fenwick, count_reversals


def brute_force(pairs):
    """暴力枚举反转对数，仅用于测试对拍。"""
    total = 0
    for (id_a, old_a, new_a), (id_b, old_b, new_b) in itertools.combinations(pairs, 2):
        if old_a == old_b or new_a == new_b:
            continue
        if (old_a - old_b) * (new_a - new_b) < 0:
            total += 1
    return total


def test_fenwick_prefix_and_total():
    bit = Fenwick(5)
    for idx, cnt in [(0, 1), (2, 3), (4, 2)]:
        bit.add(idx, cnt)
    assert bit.prefix_sum(0) == 1
    assert bit.prefix_sum(1) == 1
    assert bit.prefix_sum(2) == 4
    assert bit.prefix_sum(3) == 4
    assert bit.prefix_sum(4) == 6
    assert bit.total() == 6


def test_empty_and_single():
    r = count_reversals([])
    assert (r.paper_count, r.reversal_pairs, r.example) == (0, 0, None)
    r = count_reversals([("P1", 70, 72)])
    assert (r.paper_count, r.reversal_pairs, r.example) == (1, 0, None)


def test_equal_scores_not_counted():
    # 旧评同分 / 新评同分都不算
    pairs = [("P1", 80, 70), ("P2", 80, 90)]  # 旧评同分
    r = count_reversals(pairs)
    assert r.reversal_pairs == 0 and r.example is None

    pairs = [("P1", 80, 75), ("P2", 70, 75)]  # 新评同分
    r = count_reversals(pairs)
    assert r.reversal_pairs == 0 and r.example is None


def test_simple_reversal_with_example():
    # A 旧评低、新评高；B 旧评高、新评低 -> 1 对
    pairs = [("A", 70, 90), ("B", 90, 60)]
    r = count_reversals(pairs)
    assert r.paper_count == 2
    assert r.reversal_pairs == 1
    ex_a, ex_b = r.example
    assert (ex_a.paper_id, ex_a.old_score, ex_a.new_score) == ("A", 70, 90)
    assert (ex_b.paper_id, ex_b.old_score, ex_b.new_score) == ("B", 90, 60)


def test_same_direction_not_reversal():
    pairs = [("A", 70, 60), ("B", 90, 95)]
    r = count_reversals(pairs)
    assert r.reversal_pairs == 0 and r.example is None


def test_matches_brute_force_small_cartesian():
    # 小规模全量枚举各种分数组合对拍
    scores = list(range(0, 101, 10))
    case_id = 0
    for old_a in scores:
        for new_a in scores:
            for old_b in scores:
                for new_b in scores:
                    pairs = [
                        ("A", old_a, new_a),
                        ("B", old_b, new_b),
                    ]
                    r = count_reversals(pairs)
                    assert r.reversal_pairs == brute_force(pairs), (
                        case_id, pairs
                    )
                    case_id += 1


def test_matches_brute_force_randomized():
    rng = random.Random(20261204)
    for _ in range(300):
        n = rng.randint(1, 40)
        ids = [f"P{i:03d}" for i in range(n)]
        pairs = [
            (pid, rng.randint(0, 100), rng.randint(0, 100)) for pid in ids
        ]
        pairs_sorted = sorted(pairs, key=lambda x: (x[1], x[0]))
        r = count_reversals(pairs_sorted)
        assert r.paper_count == n
        assert r.reversal_pairs == brute_force(pairs_sorted)
        if r.reversal_pairs > 0:
            # 样例本身必须是真实反转对
            a, b = r.example
            assert a.old_score < b.old_score
            assert a.new_score > b.new_score
        else:
            assert r.example is None


def test_dense_bucket_case():
    # 大量同分桶，验证同桶先查后写、不把同旧评答卷算成对
    pairs = []
    for old in (60, 70, 80):
        for new in (60, 70, 80):
            pairs.append((f"P{old}_{new}", old, new))
    pairs.sort(key=lambda x: (x[1], x[0]))
    r = count_reversals(pairs)
    assert r.reversal_pairs == brute_force(pairs)
    # 手算：old=60 组对 old=80 组，new 反向的组合：
    # (60,80)-(80,60), (60,80)-(80,70), (60,70)-(80,60) = 3
    # old=60 对 old=70：(60,80)-(70,60),(60,70)-(70,60),(60,80)-(70,70 等)
    # 直接以暴力值为准
    assert r.reversal_pairs == brute_force(pairs)
