"""四项消融的统一计算：不接收真实缺陷或产品评价标签。"""
import time
import numpy as np
from ..detection.model import risks, infer_joint
from ..detection.ablations import independent_risks, unbalanced_prior, importance_only, mean_field

METHODS = (
    "JBI-FPPD",
    "without joint inference",
    "without sequential updating",
    "without joint risk assessment",
    "without feature-informed priors",
)
SEEDS = (42, 2026)
PARAMETERS = dict(
    points=9,
    sparsity=1.5,
    threshold=0.5,
    seeds=list(SEEDS),
    mean_field_tolerance=1e-7,
    mean_field_max_sweeps=200,
    mean_field_refinement_sweeps=1000,
    prior_count_matching=True,
)


def solve(e, info, states, selected, particles, sweeps):
    """与单缺陷相同四个变体；模型参数不含真实缺陷数或评价标签。"""
    full = risks(np.concatenate([states[s] for s in SEEDS]), e)
    scores = {
        "JBI-FPPD": full["score"],
        "without joint risk assessment": independent_risks(full["inclusion"], e)["score"],
    }
    altered, sparsity, target = unbalanced_prior(e, [len(g) for g in info["classes"]])
    identical = bool(np.allclose(altered.class_mass, e.class_mass, atol=1e-15, rtol=0))
    arrays = {"original_inclusion": full["inclusion"], "unbalanced_class_mass": altered.class_mass}
    runs, diagnostics, times = {}, [], {}
    mf_runs, importance_runs, prior_runs = [], [], []
    for seed in SEEDS:
        start = time.monotonic()
        mf = mean_field(e, seed=seed)
        refined = not mf["converged"]
        if refined:
            mf = mean_field(e, seed=seed, max_sweeps=PARAMETERS["mean_field_refinement_sweeps"])
        mf_runs.append(mf)
        times[f"mean_field_seed{seed}"] = time.monotonic() - start
        arrays[f"mean_field_seed{seed}"] = mf["probabilities"]
        diagnostics.append(
            dict(
                method="without joint inference",
                seed=seed,
                converged=mf["converged"],
                refinement=refined,
                sweeps=len(mf["history"]),
                final_elbo=mf["history"][-1]["elbo"],
                final_change=mf["history"][-1]["maximum_change"],
                conditional_error_bound=mf["conditional_error_bound"],
                series_terms=mf["series_terms"],
                history=mf["history"],
            )
        )
        start = time.monotonic()
        imp = importance_only(e, particles=particles, seed=seed)
        importance_runs.append(imp)
        times[f"importance_seed{seed}"] = time.monotonic() - start
        for field in ("states", "weights", "log_likelihood"):
            arrays[f"importance_{field}_seed{seed}"] = imp[field]
        diagnostics.append(
            dict(
                method="without sequential updating",
                seed=seed,
                ess=imp["ess"],
                particles=particles,
                maximum_weight=float(imp["weights"].max()),
            )
        )
        start = time.monotonic()
        if identical:
            changed = dict(**risks(states[seed], e), states=states[seed], trace=None)
        else:
            changed = infer_joint(
                altered, particles=particles, points=9, sparsity=sparsity, seed=seed, sweeps=sweeps
            )
        prior_runs.append(changed)
        times[f"unbalanced_seed{seed}"] = time.monotonic() - start
        arrays[f"unbalanced_states_seed{seed}"] = changed["states"]
        diagnostics.append(
            dict(
                method="without feature-informed priors",
                seed=seed,
                reused_identical_prior=identical,
                trace=changed["trace"],
            )
        )
    winner = int(np.argmax([r["history"][-1]["elbo"] for r in mf_runs]))
    scores["without joint inference"] = mf_runs[winner]["score"]
    scores["without sequential updating"] = np.mean([r["score"] for r in importance_runs], axis=0)
    scores["without feature-informed priors"] = np.mean([r["score"] for r in prior_runs], axis=0)
    differences = {
        method: float(np.max(np.abs(rs[0]["score"][selected] - rs[1]["score"][selected])))
        if selected.any()
        else 0.0
        for method, rs in [
            ("without joint inference", mf_runs),
            ("without sequential updating", importance_runs),
            ("without feature-informed priors", prior_runs),
        ]
    }
    return (
        scores,
        arrays,
        dict(
            runs=diagnostics,
            seed_differences=differences,
            selected_mean_field_seed=SEEDS[winner],
            timings=times,
            original_class_mass=e.class_mass.tolist(),
            adjusted_sparsity=sparsity,
            original_sparsity=1.5,
            matched_prior_expected_count=target,
            original_particles_used=True,
            original_membership_unchanged=True,
        ),
    )
