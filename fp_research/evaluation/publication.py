"""从登记的已核验输入复算论文结果；不依赖旧批处理脚本或原始数据盘。"""
import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from ..config import ROOT, archive_root
from ..io import read, digest, atomic_json
from .metrics import classification

CATALOG = ROOT / "configs/artifacts.json"
SCENARIOS = ("single", "multiple")


def checked_sources(deep=False, archive=None):
    result, fingerprints = {}, {}
    archive = Path(archive) if archive is not None else archive_root()
    for name, entry in read(CATALOG).items():
        relative_directory = Path(entry["directory"])
        directory = archive / relative_directory.relative_to("experimental_results")
        receipt = directory / "verification.json"
        proof = read(receipt)
        if proof.get("status") != "passed":
            raise ValueError(f"来源未通过核验：{directory}")
        hashes = {p.replace("\\", "/"): h for p, h in proof["artifacts"].items()}
        files = set(hashes) if deep else set(entry["files"])
        if name == "classification":
            index = pd.read_csv(directory / "index.csv")
            files.update(index.prediction_file)
        fingerprints[(relative_directory / "verification.json").as_posix()] = digest(receipt)
        for relative in files:
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file():
                raise ValueError(f"输入缺失或超出来源目录：{path}")
            if digest(path) != hashes[relative]:
                raise ValueError(f"输入摘要不符：{path}")
            fingerprints[(relative_directory / relative).as_posix()] = hashes[relative]
        result[name] = directory
    return result, fingerprints


def summarize(frame, scenario):
    keys = ["system", "version", "configuration"]
    if frame.duplicated(keys + ["method"]).any():
        raise ValueError("逐产品结果重复")
    universe = set(map(tuple, frame[keys].to_numpy()))
    for method, part in frame.groupby("method", sort=False):
        if set(map(tuple, part[keys].to_numpy())) != universe:
            raise ValueError(f"方法评价产品不一致：{method}")
    if not frame.groupby(keys).label.nunique().eq(1).all():
        raise ValueError("方法之间的评价标签不一致")
    rows = []
    for system in (*sorted(frame.system.unique()), "Total"):
        part = frame if system == "Total" else frame[frame.system == system]
        for method, local in part.groupby("method", sort=False):
            rows.append(
                dict(
                    scenario=scenario,
                    system=system,
                    method=method,
                    cases=len(local[["system", "version"]].drop_duplicates()),
                    **classification(local.label, local.prediction),
                )
            )
    return pd.DataFrame(rows)


def classification_tables(sources, output):
    directory = sources["classification"]
    frames = [
        pd.read_csv(directory / r.prediction_file, float_precision="round_trip", low_memory=False)
        for r in pd.read_csv(directory / "index.csv").itertuples()
    ]
    data = pd.concat(frames, ignore_index=True)
    result = []
    for scenario in SCENARIOS:
        part = data[data.stratum.eq(1) if scenario == "single" else data.stratum.isin([2, 3])]
        result.append(summarize(part, scenario))
        # 主方法不训练，因此没有自己的折号；绘图统一采用同一版本的CLAP评价折。
        folds = []
        versions = part[["system", "version", "stratum"]].drop_duplicates()
        for (system, stratum), group in versions.groupby(["system", "stratum"]):
            ordered = sorted(
                group.version,
                key=lambda v: hashlib.sha256(("42/" + system + "/" + v).encode()).digest(),
            )
            folds.extend(
                dict(system=system, version=v, fold=f"{system}-{stratum}fault-fold{i%5}")
                for i, v in enumerate(ordered)
            )
        folds = pd.DataFrame(folds)
        part = part.drop(columns="fold").merge(
            folds, on=["system", "version"], how="left", validate="many_to_one"
        )
        # 独立绘图程序共享此输入；原分数缺失保持为空。
        part.to_csv(output / (scenario + "_curve_input.csv"), index=False, encoding="utf-8-sig")
    pd.concat(result, ignore_index=True).to_csv(
        output / "classification_metrics.csv", index=False, encoding="utf-8-sig"
    )


def ablation_tables(sources, output):
    directory = sources["ablation"]
    metrics = []
    for scenario in SCENARIOS:
        frame = pd.read_csv(
            directory / (scenario + "_predictions.csv"), float_precision="round_trip"
        )
        expected = 11465 if scenario == "single" else 22915
        result = summarize(frame, scenario)
        if not result[result.system == "Total"].n.eq(expected).all():
            raise ValueError("消融分母不是完整六系统范围")
        metrics.append(result)
    metrics = pd.concat(metrics, ignore_index=True)
    metrics.to_csv(output / "ablation_metrics.csv", index=False, encoding="utf-8-sig")
    table = pd.read_csv(directory / "ablation_six_systems.csv", float_precision="round_trip")
    lookup = metrics[metrics.system == "Total"].set_index(["scenario", "method"])
    for row in table.to_dict("records"):
        actual = [
            100 * lookup.loc[(scenario, row["method"]), metric]
            for scenario in SCENARIOS
            for metric in ("acc", "f1")
        ]
        expected = [row[k] for k in ("single_acc", "single_f1", "multiple_acc", "multiple_f1")]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        if not np.isclose(sum(actual) / 4, row["average"], atol=1e-10, rtol=0):
            raise ValueError("Average与四项指标不一致")
    for name in ("ablation_six_systems.csv", "ablation_six_systems.tex"):
        shutil.copyfile(directory / name, output / name)


def ranking_tables(sources, output):
    single = pd.read_csv(sources["ranking_single"] / "single_cases.csv")
    multiple = pd.read_csv(sources["ranking_multiple"] / "case_metrics.csv")
    for frame, expected in ((single, 338), (multiple, 1232)):
        if frame.duplicated(["system", "version", "method"]).any():
            raise ValueError("组级定位记录重复")
        if (
            not frame.groupby("method")
            .apply(lambda x: x[["system", "version"]].drop_duplicates().shape[0])
            .eq(expected)
            .all()
        ):
            raise ValueError("定位案例范围不完整")
    rows = []
    for scenario, frame in (("single", single), ("multiple", multiple)):
        for system in (*sorted(frame.system.unique()), "Total"):
            part = frame if system == "Total" else frame[frame.system == system]
            for method, local in part.groupby("method", sort=False):
                row = dict(scenario=scenario, system=system, method=method, cases=len(local))
                if scenario == "single":
                    row.update(
                        rank=float(local["rank"].mean()), exam_pct=float(local.exam_pct.mean())
                    )
                else:
                    for k in range(1, 11):
                        row[f"pbl{k}_pct"] = float(local[f"pbl{k}_pct"].mean())
                    for k in range(1, 6):
                        row[f"hit{k}_pct"] = (
                            100
                            * local[f"hit_fault_statements_group_budget{k}"].sum()
                            / local.total_fault_statements.sum()
                        )
                rows.append(row)
    pd.DataFrame(rows).to_csv(
        output / "group_localization_metrics.csv", index=False, encoding="utf-8-sig"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--deep", action="store_true", help="另核对来源凭据登记的全部文件，可能耗时较长")
    parser.add_argument("--archive-root", type=Path, help="仓库外的原始实验归档目录")
    args = parser.parse_args(argv)
    if args.verify_only and args.archive_root is None and not args.deep:
        from .case_results import verify

        print("逐案例工作簿核验通过：", verify())
        return 0
    sources, fingerprints = checked_sources(args.deep, args.archive_root)
    if args.verify_only:
        print(f"论文登记输入核验通过：{len(sources)}组来源，{len(fingerprints)}个文件。")
        return 0
    if args.output is None:
        parser.error("导出结果需指定--output；只核验请使用--verify-only")
    output = args.output.resolve()
    if output.exists():
        parser.error("输出目录已存在，请使用新目录，保留历史结果")
    output.mkdir(parents=True)
    classification_tables(sources, output)
    ablation_tables(sources, output)
    ranking_tables(sources, output)
    shutil.copyfile(sources["parameters"] / "parameter_curves.csv", output / "parameter_curves.csv")
    atomic_json(
        output / "provenance.json",
        dict(
            status="passed",
            operation="recompute_metrics_from_archived_predictions",
            inference_rerun=False,
            inputs=fingerprints,
            scopes=read(CATALOG),
            code_sha256=digest(Path(__file__)),
            artifacts={p.name: digest(p) for p in output.iterdir() if p.is_file()},
        ),
    )
    print("论文结果复算完成：", output)
    return 0
