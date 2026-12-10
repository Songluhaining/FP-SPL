"""RQ4四个去除部件的变体；此模块不接收配置真值或缺陷位置。"""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

from .model import levels, prior_table, risks, validate


def independent_risks(inclusion, evidence):
    """保留各组边缘故障概率，仅在产品风险计算时假设组间独立。"""
    p = np.asarray(inclusion, dtype=float)
    if p.shape != evidence.class_mass.shape or not np.isfinite(p).all() or np.any((p < -1e-12) | (p > 1+1e-12)):
        raise ValueError('无效的组故障概率')
    p = np.clip(p, 0., 1.)
    return {key: 1 - np.prod(1 - membership * p[None, :], axis=1)
            for key, membership in [('score', evidence.membership),
                                    ('lower', evidence.lower_membership), ('upper', evidence.upper_membership)]}


def unbalanced_prior(evidence, group_sizes, sparsity=1.5):
    """各候选语句等占比；匹配原先验的预期故障组数，不改变产品映射。"""
    sizes = np.asarray(group_sizes, dtype=float)
    if sizes.shape != evidence.class_mass.shape or np.any(sizes <= 0):
        raise ValueError('组大小无效')
    mass = sizes / sizes.sum()
    target = float((-np.expm1(-sparsity * evidence.class_mass)).sum())
    if np.allclose(mass, evidence.class_mass, atol=1e-15, rtol=0):
        adjusted = float(sparsity)
    else:
        adjusted = float(brentq(lambda lam: (-np.expm1(-lam * mass)).sum() - target,
                               1e-12, max(2., sparsity * 4), xtol=1e-14))
    return replace(evidence, class_mass=mass), adjusted, target


def likelihood_of_states(states, e, points=9):
    epsilon = 1 / (float(e.passed.sum() + e.failed.sum()) + 1)
    log_survival = np.log1p(-epsilon) + np.log1p(-levels(points)[states]) @ e.execution.T
    return log_survival @ e.passed + np.log(-np.expm1(log_survival)) @ e.failed


def importance_only(e, particles=256, points=9, sparsity=1.5, seed=42):
    """从相同先验抽样，一次性按完整似然加权；无重采样、无取值更新。"""
    validate(e)
    rng = np.random.default_rng(seed)
    prior = prior_table(e, points, sparsity)
    states = np.column_stack([rng.choice(points + 1, size=particles, p=np.exp(row)) for row in prior]).astype(np.int16)
    likelihood = likelihood_of_states(states, e, points)
    weights = softmax(likelihood)
    return dict(**risks(states, e, weights), states=states, weights=weights,
                log_likelihood=likelihood, ess=float(1 / (weights @ weights)), seed=seed)


def mean_field_setup(e, points=9, sparsity=1.5, series_tolerance=1e-10):
    """条件期望的收敛级数；单独提取全部其他组无故障的项，避免慢收敛。"""
    validate(e)
    q = levels(points)
    survival = 1 - q
    c = 1 - 1 / (float(e.passed.sum() + e.failed.sum()) + 1)
    # 剩余项至多包含一个正触发率，其生存概率不超过vmax。
    vmax = float(survival[1:].max())
    terms = 128
    while float(e.failed.sum()) * vmax ** (terms + 1) / ((terms + 1) * (1 - vmax)) > series_tolerance:
        terms += 128
    m = np.arange(1, terms + 1)
    powers = survival[:, None] ** m
    kernel = -(c * survival[:, None]) ** m / m
    atom = np.log1p(-c * survival)
    failing = e.failed > 0
    return dict(prior=prior_table(e, points, sparsity), powers=powers, kernel=kernel, atom=atom,
                logs=np.log(survival), a=e.execution[failing], failed=e.failed[failing],
                passed_hits=e.execution.T @ e.passed, c=c, terms=terms, tail_bound=float(
                    e.failed.sum() * vmax ** (terms + 1) / ((terms + 1) * (1 - vmax))))


def mean_field_conditional(setup, probabilities, group):
    """独立核验用的直接矩阵实现，返回各候选状态的期望局部对数似然。"""
    a, f = setup['a'], setup['failed']
    selected = a[:, group] > 0
    others = np.arange(len(probabilities)) != group
    log_moment = np.log(np.maximum(probabilities @ setup['powers'], 1e-300))
    products = np.exp(a[selected][:, others] @ log_moment[others])
    zeros = np.exp(a[selected][:, others] @ np.log(np.maximum(probabilities[others, 0], 1e-300)))
    nonzero = np.maximum(products - zeros[:, None], 0)
    return (setup['logs'] * setup['passed_hits'][group]
            + setup['atom'] * (f[selected] @ zeros)
            + setup['kernel'] @ (f[selected] @ nonzero))


def mean_field(e, points=9, sparsity=1.5, seed=42, tolerance=1e-7, max_sweeps=200):
    """同一先验和完整似然，采用各组独立的离散分布及坐标上升近似后验。"""
    setup = mean_field_setup(e, points, sparsity)
    prior, a, f = setup['prior'], setup['a'], setup['failed']
    rng = np.random.default_rng(seed)
    probabilities = np.exp(prior).copy()
    log_moments = np.log(np.maximum(probabilities @ setup['powers'], 1e-300))
    log_zero = np.log(np.maximum(probabilities[:, 0], 1e-300))
    affected = [np.flatnonzero(a[:, j] > 0) for j in range(len(prior))]
    history = []
    for sweep in range(max_sweeps):
        old = probabilities.copy()
        # 每轮重建，避免长时间增量加减累积数值误差。
        total_moments = a @ log_moments
        total_zero = a @ log_zero
        for j in rng.permutation(len(prior)):
            ids = affected[j]
            other_products = np.exp(total_moments[ids] - log_moments[j])
            other_zero = np.exp(total_zero[ids] - log_zero[j])
            nonzero = np.maximum(other_products - other_zero[:, None], 0)
            local = (setup['logs'] * setup['passed_hits'][j]
                     + setup['atom'] * (f[ids] @ other_zero)
                     + setup['kernel'] @ (f[ids] @ nonzero))
            updated = np.maximum(softmax(prior[j] + local), 1e-300)
            updated /= updated.sum()
            new_moment = np.log(np.maximum(updated @ setup['powers'], 1e-300))
            new_zero = np.log(updated[0])
            total_moments[ids] += new_moment - log_moments[j]
            total_zero[ids] += new_zero - log_zero[j]
            probabilities[j] = updated
            log_moments[j], log_zero[j] = new_moment, new_zero
        # 显式计算变分目标，核验坐标更新没有逆向优化。
        zero = np.exp(total_zero)
        remaining = np.maximum(np.exp(total_moments) - zero[:, None], 0)
        expected_failed = setup['atom'][0] * (f @ zero) + setup['kernel'][0] @ (f @ remaining)
        expected_passed = (probabilities @ setup['logs']) @ setup['passed_hits'] + np.log(setup['c']) * e.passed.sum()
        elbo = float(np.sum(probabilities * (prior - np.log(probabilities))) + expected_passed + expected_failed)
        change = float(np.max(np.abs(probabilities - old)))
        history.append(dict(sweep=sweep + 1, elbo=elbo, maximum_change=change))
        if len(history) > 1 and elbo < history[-2]['elbo'] - 1e-6:
            raise ArithmeticError('独立后验坐标更新的目标函数下降')
        if change <= tolerance:
            break
    inclusion = np.clip(probabilities[:, 1:].sum(axis=1), 0., 1.)
    return dict(**independent_risks(inclusion, e), inclusion=inclusion, probabilities=probabilities,
                history=history, converged=bool(change <= tolerance), seed=seed,
                series_terms=setup['terms'], conditional_error_bound=setup['tail_bound'])
