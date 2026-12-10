"""固定最高分组作为单故障位置假设，复用产品成员映射；不接收评价标签。"""
import numpy as np


def top_group_weights(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or np.isnan(scores).any():
        raise ValueError("需要非空且不含缺失值的语句组得分")
    weights = np.zeros(len(scores), dtype=float)
    if scores.max() > 0:
        selected = scores == scores.max()
        weights[selected] = 1.0 / selected.sum()
    return weights


def project_top_groups(scores, membership):
    """对最高分并列组取成员关系均值，等价于对单组故障假设逐个汇总风险。"""
    membership = np.asarray(membership, dtype=float)
    weights = top_group_weights(scores)
    if (
        membership.ndim != 2
        or membership.shape[1] != len(weights)
        or not np.isfinite(membership).all()
        or np.any(membership < 0)
        or np.any(membership > 1)
    ):
        raise ValueError("产品与语句组的成员关系无效")
    # 使用均值保持并列组顺序置换不影响边界0.5的判定。
    selected = weights > 0
    return membership[:, selected].mean(axis=1) if selected.any() else np.zeros(len(membership))
