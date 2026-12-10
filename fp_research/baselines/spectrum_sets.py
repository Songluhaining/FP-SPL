"""固定组数的频谱故障组合；边界并列均匀选组，不读取真实缺陷数。"""
import math
import numpy as np

from .spectrum_projection import project_top_groups


def selection(scores, budget):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.isnan(scores).any():
        raise ValueError("需要非空且不含缺失值的组得分")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or budget < 1:
        raise ValueError("取组数必须为正整数")
    eligible = scores > 0
    count = min(int(budget), int(eligible.sum()))
    if not count:
        return np.zeros(len(scores), dtype=bool), np.zeros(len(scores), dtype=bool), 0
    cutoff = np.sort(scores[eligible])[-count]
    strict, tied = eligible & (scores > cutoff), eligible & (scores == cutoff)
    return strict, tied, count - int(strict.sum())


def project_group_sets(scores, membership, budget):
    """固定高分组同时激活；跨边界的并列组选取所有等可能组合并精确求期望。"""
    membership = np.asarray(membership, dtype=float)
    strict, tied, take = selection(scores, budget)
    if (
        membership.ndim != 2
        or membership.shape[1] != len(strict)
        or not np.isfinite(membership).all()
        or np.any(membership < 0)
        or np.any(membership > 1)
    ):
        raise ValueError("产品与组的成员关系无效")
    if budget == 1:
        return project_top_groups(scores, membership)
    if not take:
        return np.zeros(len(membership))
    fixed_survival = np.prod(np.sort(1 - membership[:, strict], axis=1), axis=1)
    # 第j项为所有j元组的未含错概率乘积之和；除以组合数即均匀选组的期望。
    factors = np.sort(1 - membership[:, tied], axis=1)
    coefficients = np.zeros((len(membership), take + 1))
    coefficients[:, 0] = 1.0
    for i in range(factors.shape[1]):
        for j in range(min(i + 1, take), 0, -1):
            coefficients[:, j] += factors[:, i] * coefficients[:, j - 1]
    tied_survival = coefficients[:, take] / math.comb(factors.shape[1], take)
    return np.clip(1 - fixed_survival * tied_survival, 0.0, 1.0)


def inclusion_weights(scores, budget):
    strict, tied, take = selection(scores, budget)
    weights = strict.astype(float)
    if take:
        weights[tied] = take / int(tied.sum())
    return weights
