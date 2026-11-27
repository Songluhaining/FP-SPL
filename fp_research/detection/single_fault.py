"""历史单缺陷贝叶斯模型的忠实复现；多缺陷实验仍保持单故障假设。

来源：archive/pre-refactor-20261119:fp_research/latent_fault.py。
仅抽取infer原函数，不修改候选筛选、先验、似然或阈值。
"""
from collections import Counter
import numpy as np
from scipy.special import betaln, softmax

def infer(records, version_name):
    failed = [r for r in records if r.failed_tests]
    if not failed:
        raise ValueError(f"没有已知失败配置 {version_name}")
    candidates = sorted(set.intersection(*(r.present for r in failed)))
    if not candidates:
        raise ValueError(f"没有所有失败配置共有的候选语句 {version_name}")
    # 对特征等先验，再在特征内对语句等分，避免行数较多的特征仅凭长度获益。
    features = [k[0].split(".")[0] for k in candidates]
    sizes = Counter(features)
    log_prior = -np.log([sizes[f] for f in features])
    nf = sum(r.failed_tests for r in records)
    npass = sum(r.passed_tests for r in records)
    missed = np.array([sum(r.failed_tests - r.failed_hits.get(k, 0) for r in failed) for k in candidates])
    pf = nf - missed
    pp = np.array([sum(r.passed_hits.get(k, 0) for r in records) for k in candidates])
    # 对命中后的失效率积分；未命中的失败允许小概率背景失效。
    background = 1 / (nf + npass + 1)
    ll = (betaln(pf + 0.5, pp + 0.5) - betaln(0.5, 0.5)
          + missed * np.log(background) + (npass - pp) * np.log1p(-background))
    masks = np.array([[k in r.present for k in candidates] for r in records], dtype=float)
    likelihoods = {
        "statement": ll,
        "configuration": betaln(len(failed) + 0.5, masks.sum(axis=0) - len(failed) + 0.5),
    }
    output = []
    for method, likelihood in likelihoods.items():
        weights = softmax(likelihood + log_prior)
        scores = np.clip(masks @ weights, 0, 1)
        leader = candidates[int(np.argmax(weights))]
        for r, score in zip(records, scores):
            if r.failed_tests == 0:
                output.append(dict(version=version_name, configuration=r.configuration, method=method,
                                   score=float(score), prediction=int(score >= 0.5),
                                   candidates=len(candidates), leading=":".join(leader)))
    return output
