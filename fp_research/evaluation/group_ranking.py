"""RQ3：只在评价层读取真实缺陷，计算同一语句组空间上的定位指标。"""
from pathlib import Path
from fractions import Fraction
import numpy as np

METHODS = ("JBI-FPPD", "Ochiai", "Tarantula", "Op2", "Barinel", "Dstar2", "Jaccard")
BUDGETS = (1, 3, 5, 10)


def fault_keys(case):
    case = Path(case)
    result = set()
    for line in (case / (case.name + ".mutant.log")).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        location, number, _ = line.split(":", 2)
        result.add(location.rsplit(".", 1)[0] + ":" + str(int(number)))
    if not result:
        raise ValueError("缺少真实缺陷位置")
    return result


def spectrum_scores(execution, passed, failed):
    a = np.asarray(execution, dtype=float)
    p, f = a.T @ passed, a.T @ failed
    total_p, total_f = float(np.sum(passed)), float(np.sum(failed))
    if total_f <= 0 or np.any(f <= 0):
        raise ValueError("候选组必须被失败测试执行")
    if not np.array_equal(f, f.astype(np.int64)) or not np.array_equal(p, p.astype(np.int64)):
        raise ValueError("覆盖次数必须是整数")
    # 先按整数计算精确分数，再转为浮点；避免同一数学分数因运算次序不同被拆成两个名次。
    scores = {m: [] for m in METHODS if m != "JBI-FPPD"}
    total_f, total_p = int(total_f), int(total_p)
    for ef, ep in zip(f.astype(np.int64), p.astype(np.int64)):
        ef, ep = int(ef), int(ep)
        scores["Ochiai"].append(np.sqrt(float(Fraction(ef * ef, total_f * (ef + ep)))))
        scores["Tarantula"].append(
            float(Fraction(ef * total_p, ef * total_p + ep * total_f)) if total_p else 1.0
        )
        scores["Op2"].append(float(Fraction(ef * (total_p + 1) - ep, total_p + 1)))
        scores["Barinel"].append(float(Fraction(ef, ef + ep)))
        scores["Dstar2"].append(
            float(Fraction(ef * ef, ep + total_f - ef)) if ep + total_f - ef else np.inf
        )
        scores["Jaccard"].append(float(Fraction(ef, total_f + ep)))
    return {m: np.asarray(values) for m, values in scores.items()}


def positions(scores):
    """分数严格并列时返回最优及最坏名次；不使用真值打破并列。"""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.isnan(scores).any():
        raise ValueError("分数必须是非空且不含缺失值的一维数组")
    best = np.array([1 + np.sum(scores > s) for s in scores], dtype=int)
    worst = np.array([np.sum(scores >= s) for s in scores], dtype=int)
    return best, worst


def metrics(scores, faulty):
    """主表用最坏并列名次；另给随机并列顺序下的期望值供核查。"""
    best, worst = positions(scores)
    faulty = np.asarray(faulty, dtype=bool)
    k, bugs = len(best), int(faulty.sum())
    if len(faulty) != k:
        raise ValueError("真值与语句组数量不符")
    rank = int(worst[faulty].min()) if bugs else None
    first_expected = None
    if bugs:
        top = np.max(np.asarray(scores)[faulty])
        tie = np.asarray(scores) == top
        first_expected = float(
            np.sum(np.asarray(scores) > top) + (tie.sum() + 1) / (np.sum(tie & faulty) + 1)
        )
    result = dict(
        groups=k,
        faulty_groups=bugs,
        rank=rank,
        exam_pct=100 * rank / k if rank else None,
        rank_expected_ties=first_expected,
    )
    for b in BUDGETS:
        result[f"pbl{b}_pct"] = 100 * np.sum(faulty & (worst <= b)) / bugs if bugs else None
        fraction = np.clip((b - best + 1) / (worst - best + 1), 0, 1)
        result[f"pbl{b}_expected_pct"] = 100 * np.sum(fraction[faulty]) / bugs if bugs else None
    for pct in (1, 5, 10):
        b = max(1, int(np.ceil(k * pct / 100)))
        result[f"pbl_at_{pct}pct_pct"] = (
            100 * np.sum(faulty & (worst <= b)) / bugs if bugs else None
        )
    return result, best, worst
