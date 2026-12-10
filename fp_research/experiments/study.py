"""通用逐案例实验：消融、组级定位、频谱替换及参数分析。"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..config import ROOT, datasets
from ..data.catalog import select_jobs
from ..data.protocol import with_protocol
from ..detection import runner
from ..detection.model import JointEvidence, risks
from ..detection.parameter_sampler import infer
from ..baselines.spectrum_sets import project_group_sets
from ..evaluation.group_ranking import fault_keys, positions, spectrum_scores
from ..evaluation.metrics import classification
from ..io import read, digest, atomic_json
from .variants import solve, SEEDS

TASKS = ("ablation", "groups", "sbfl", "parameters")
GRIDS = dict(
    particles=(6, 12, 20, 24, 64, 128, 256, 512, 1024),
    sparsity=(0.5, 1.0, 1.5, 2.0, 3.0),
    threshold=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
)


def implementation():
    files = [
        Path(__file__),
        ROOT / "fp_research/data/protocol.py",
        ROOT / "configs/paper_cases.json",
        ROOT / "fp_research/experiments/variants.py",
        ROOT / "fp_research/detection/ablations.py",
        ROOT / "fp_research/detection/parameter_sampler.py",
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def score_case(job, output, task, parameter):
    threadpool_limits(limits=1)
    folder = Path(output) / "cases" / job["system"] / job["version"]
    marker = folder / "complete.json"
    if marker.exists():
        receipt = read(marker)
        if receipt["code"] != implementation():
            raise ValueError("缓存源码不同，请使用新结果目录")
        for name, sha in receipt["artifacts"].items():
            if digest(folder / name) != sha:
                raise ValueError("缓存结果摘要不符")
        runner.fit(job, output=folder / "detection")
        return job["version"]
    runner.fit(job, output=folder / "detection")
    source = folder / "detection"
    proof, info = read(source / "joint.json"), read(source / "evidence.json")
    with np.load(source / "evidence.npz", allow_pickle=False) as archive:
        evidence = JointEvidence(**{k: archive[k] for k in JointEvidence.__dataclass_fields__})
    with np.load(source / "posterior-states.npz", allow_pickle=False) as archive:
        states = {s: archive[f"seed{s}"] for s in SEEDS}
    selected = np.asarray(info["passing"], dtype=bool)
    names = np.asarray(info["configurations"])[selected]
    n = len(states[42])
    sweeps = proof["attempts"][-1]["sweeps"]
    full = risks(np.concatenate([states[s] for s in SEEDS]), evidence)
    scores, diagnostics, thresholds = {"JBI-FPPD": full["score"]}, {}, {}
    if task == "ablation":
        scores, arrays, diagnostics = solve(evidence, info, states, selected, n, sweeps)
        np.savez_compressed(folder / "variant_states.npz", **arrays)
    elif task == "sbfl":
        projections = spectrum_scores(evidence.execution, evidence.passed, evidence.failed)
        projections["JBI-top"] = full["inclusion"]
        for method, values in projections.items():
            if method == "Jaccard":
                continue
            method = "Dstar" if method == "Dstar2" else method
            for budget in (1, 3, 5):
                label = (
                    method
                    if budget == 1
                    else f"{method}{budget}"
                    if method == "JBI-top"
                    else f"{method}-top{budget}"
                )
                scores[label] = project_group_sets(values, evidence.membership, budget)
    elif task == "parameters":
        # 与参数实验协议一致：固定256粒子/2轮，每次只改变一个参数。
        scores = {}
        for value in GRIDS[parameter]:
            label = f"{parameter}={value}"
            settings = dict(particles=256, points=9, sparsity=1.5, sweeps=2, ess_ratio=0.8)
            if parameter != "threshold":
                settings[parameter] = value
            else:
                thresholds[label] = value
            if parameter == "threshold" and scores:
                scores[label] = next(iter(scores.values()))
                continue
            runs = [infer(evidence, seed=s, **settings) for s in SEEDS]
            scores[label] = np.mean([r["score"] for r in runs], axis=0)
    if task != "groups":
        rows = [
            dict(
                system=job["system"],
                version=job["version"],
                stratum=job["stratum"],
                configuration=name,
                method=method,
                score=float(value),
                prediction=int(value >= thresholds.get(method, 0.5)),
            )
            for method, values in scores.items()
            for name, value in zip(names, values[selected])
        ]
        pd.DataFrame(rows).to_csv(folder / "predictions.csv", index=False, encoding="utf-8-sig")
    else:
        faults = fault_keys(job["path"])
        counts = np.array([len(set(group) & faults) for group in info["classes"]])
        faulty = counts > 0
        values = spectrum_scores(evidence.execution, evidence.passed, evidence.failed)
        values["JBI-FPPD"] = full["inclusion"]
        rows, group_rows = [], []
        for method, score in values.items():
            if method == "Jaccard":
                continue
            _, worst = positions(score)
            rank = int(worst[faulty].min()) if faulty.any() else None
            row = dict(
                system=job["system"],
                version=job["version"],
                stratum=job["stratum"],
                method=method,
                groups=len(counts),
                faulty_groups=int(faulty.sum()),
                total_fault_statements=len(faults),
                rank=rank,
                exam_pct=100 * rank / len(counts) if rank else None,
            )
            for k in range(1, 11):
                row[f"pbl{k}_pct"] = (
                    100 * int((faulty & (worst <= k)).sum()) / int(faulty.sum())
                    if faulty.any()
                    else None
                )
                row[f"hit{k}"] = int(counts[worst <= k].sum())
            rows.append(row)
            group_rows.extend(
                dict(
                    method=method,
                    group=k,
                    score=float(score[k]),
                    worst_rank=int(worst[k]),
                    statements=json.dumps(group),
                    faulty_statements=int(counts[k]),
                )
                for k, group in enumerate(info["classes"])
            )
        pd.DataFrame(rows).to_csv(folder / "group_metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(group_rows).to_csv(
            folder / "group_scores.csv", index=False, encoding="utf-8-sig"
        )
    atomic_json(folder / "diagnostics.json", diagnostics)
    atomic_json(
        marker,
        dict(
            job=job,
            task=task,
            code=implementation(),
            inference_marker_sha256=digest(source / "joint.json"),
            artifacts={p.name: digest(p) for p in folder.iterdir() if p.is_file()},
        ),
    )
    return job["version"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--system", default="all")
    parser.add_argument("--stratum", choices=("1", "2", "3", "all"), default="1")
    parser.add_argument("--version")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--parameter", choices=GRIDS, default="particles")
    parser.add_argument("--evaluate", action="store_true", help="所有预测完成后读取基准标签并计算指标")
    parser.add_argument("--protocol", choices=("adaptive", "paper"), default="adaptive")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("工作进程数须为正整数")
    jobs = select_jobs(datasets(), args.system, args.stratum, args.version)
    jobs = [with_protocol(j, args.protocol) for j in jobs]
    output = args.output.resolve()
    protocol = dict(
        task=args.task,
        inference_protocol=args.protocol,
        parameter=args.parameter,
        evaluate=args.evaluate,
        jobs=jobs,
        code=implementation(),
    )
    if (output / "protocol.json").exists() and read(output / "protocol.json") != protocol:
        raise ValueError("同名输出目录对应不同设置")
    if output.exists() and not (output / "protocol.json").exists():
        raise ValueError("请使用新输出目录")
    atomic_json(output / "protocol.json", protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(score_case, j, output, args.task, args.parameter) for j in jobs]
        for i, future in enumerate(as_completed(tasks), 1):
            print(f"完成 {i}/{len(jobs)}：{future.result()}", flush=True)
    name = "group_metrics.csv" if args.task == "groups" else "predictions.csv"
    data = pd.concat(
        [
            pd.read_csv(
                output / "cases" / j["system"] / j["version"] / name, float_precision="round_trip"
            )
            for j in jobs
        ],
        ignore_index=True,
    )
    if args.evaluate and args.task != "groups":
        from ..evaluation.truth import case_truth

        labels = pd.DataFrame([r for j in jobs for r in case_truth(j["path"], j["system"])])
        data = data.merge(
            labels, on=["system", "version", "configuration"], how="left", validate="many_to_one"
        )
        if data.label.isna().any():
            raise ValueError("评价标签不完整")
        data["scenario"] = np.where(data.stratum.eq(1), "single", "multiple")
        summary = [
            dict(scenario=c, system=s, method=m, **classification(f.label, f.prediction))
            for (c, s, m), f in data.groupby(["scenario", "system", "method"])
        ]
        summary += [
            dict(scenario=c, system="Total", method=m, **classification(f.label, f.prediction))
            for (c, m), f in data.groupby(["scenario", "method"])
        ]
        pd.DataFrame(summary).to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    data.to_csv(output / name, index=False, encoding="utf-8-sig")
    artifacts = {name: digest(output / name), "protocol.json": digest(output / "protocol.json")}
    if (output / "summary.csv").exists():
        artifacts["summary.csv"] = digest(output / "summary.csv")
    atomic_json(
        output / "completion.json",
        dict(status="complete", cases=len(jobs), code=implementation(), artifacts=artifacts),
    )
    print("实验完成：", output)
    return 0
