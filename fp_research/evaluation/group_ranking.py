"""RQ3：只在评价层读取真实缺陷，计算同一语句组空间上的定位指标。"""
from pathlib import Path
import numpy as np

METHODS = ('JBI-FPPD', 'Ochiai', 'Tarantula', 'Op2', 'Barinel', 'Dstar2', 'Jaccard')
BUDGETS = (1, 3, 5, 10)


def fault_keys(case):
    case = Path(case)
    result = set()
    for line in (case / (case.name + '.mutant.log')).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        location, number, _ = line.split(':', 2)
        result.add(location.rsplit('.', 1)[0] + ':' + str(int(number)))
    if not result:
        raise ValueError('缺少真实缺陷位置')
    return result


def spectrum_scores(execution, passed, failed):
    a = np.asarray(execution, dtype=float)
    p, f = a.T @ passed, a.T @ failed
    total_p, total_f = float(np.sum(passed)), float(np.sum(failed))
    if total_f <= 0 or np.any(f <= 0):
        raise ValueError('候选组必须被失败测试执行')
    tarantula = (f / total_f) / (f / total_f + p / total_p) if total_p else np.ones_like(f)
    denominator = p + total_f - f
    dstar = np.full_like(f, np.inf)
    np.divide(f * f, denominator, out=dstar, where=denominator > 0)
    return dict(Ochiai=f / np.sqrt(total_f * (f + p)), Tarantula=tarantula,
                Op2=f - p / (total_p + 1), Barinel=f / (f + p), Dstar2=dstar,
                Jaccard=f / (total_f + p))


def positions(scores):
    """分数严格并列时返回最优及最坏名次；不使用真值打破并列。"""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.isnan(scores).any():
        raise ValueError('分数必须是非空且不含缺失值的一维数组')
    best = np.array([1 + np.sum(scores > s) for s in scores], dtype=int)
    worst = np.array([np.sum(scores >= s) for s in scores], dtype=int)
    return best, worst


def metrics(scores, faulty):
    """主表用最坏并列名次；另给随机并列顺序下的期望值供核查。"""
    best, worst = positions(scores)
    faulty = np.asarray(faulty, dtype=bool)
    k, bugs = len(best), int(faulty.sum())
    if len(faulty) != k:
        raise ValueError('真值与语句组数量不符')
    rank = int(worst[faulty].min()) if bugs else None
    first_expected = None
    if bugs:
        top = np.max(np.asarray(scores)[faulty])
        tie = np.asarray(scores) == top
        first_expected = float(np.sum(np.asarray(scores) > top) + (tie.sum() + 1) / (np.sum(tie & faulty) + 1))
    result = dict(groups=k, faulty_groups=bugs, rank=rank,
                  exam_pct=100 * rank / k if rank else None,
                  rank_expected_ties=first_expected)
    for b in BUDGETS:
        result[f'pbl{b}_pct'] = 100 * np.sum(faulty & (worst <= b)) / bugs if bugs else None
        fraction = np.clip((b - best + 1) / (worst - best + 1), 0, 1)
        result[f'pbl{b}_expected_pct'] = 100 * np.sum(fraction[faulty]) / bugs if bugs else None
    for pct in (1, 5, 10):
        b = max(1, int(np.ceil(k * pct / 100)))
        result[f'pbl_at_{pct}pct_pct'] = 100 * np.sum(faulty & (worst <= b)) / bugs if bugs else None
    return result, best, worst
