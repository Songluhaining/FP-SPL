"""产品分类指标；假通过为正例，缺少分母时保留为空。"""
import numpy as np


def classification(labels, predictions):
    y, p = np.asarray(labels), np.asarray(predictions)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("需要等长、非空的标签和预测")
    if not np.isin(y, (0, 1)).all() or not np.isin(p, (0, 1)).all():
        raise ValueError("标签和预测只能为0或1")
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    return dict(
        n=len(y),
        positives=tp + fn,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        acc=(tp + tn) / len(y),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        true_passing_f1=2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else None,
    )
