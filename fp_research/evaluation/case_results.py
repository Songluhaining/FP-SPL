"""从正式逐产品预测核对逐案例指标，以及公开工作簿的结构和摘要。"""
import math
from pathlib import Path
import re

import pandas as pd

from ..config import ROOT, archive_root
from ..io import read, digest
from .metrics import classification

SYSTEMS = dict(
    bank="BankAccountTP",
    elevator="Elevator",
    email="Email",
    examdb="ExamDB",
    gpl="GPL",
    zipme="ZipMe",
)
METHODS = (
    "JBI-FPPD",
    "CLAP",
    "PULP",
    "PULP-default",
    "K-Means",
    "Hierarchical",
    "Isolation Forest",
    "One-class SVM",
    "Two-stage PU",
)
METRICS = {"acc": "acc", "pre": "precision", "recall": "recall", "f1-score": "f1"}
MANIFEST = ROOT / "configs/case_results.json"


def collect(archive=None):
    directory = Path(archive) if archive is not None else archive_root()
    directory = directory / "system_case_results/20261201"
    proof = read(directory / "verification.json")
    if proof.get("status") != "passed":
        raise ValueError("正式逐案例来源未通过核验")
    inputs = {}

    def checked(relative):
        path = (directory / relative).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or digest(path) != proof["artifacts"][relative]
        ):
            raise ValueError(f"来源缺失或摘要不符：{relative}")
        inputs[relative] = digest(path)
        return pd.read_csv(path, float_precision="round_trip")

    index = checked("index.csv")
    if (
        set(map(tuple, index[["system", "stratum"]].to_numpy()))
        != {(s, n) for s in SYSTEMS for n in (1, 2, 3)}
        or len(index) != 18
    ):
        raise ValueError("需要六系统的全部三个缺陷层")
    books, pooled, total_cases = [], [], 0
    for layer in index.itertuples():
        frame, saved = checked(layer.prediction_file), checked(layer.mutant_file)
        if set(frame.method) != set(METHODS) or set(saved.method) != set(METHODS):
            raise ValueError("方法清单不完整")
        if (
            frame.duplicated(["method", "version", "configuration"]).any()
            or saved.duplicated(["method", "version"]).any()
        ):
            raise ValueError("原始逐产品或逐案例记录重复")
        if set(frame.system) != {layer.system} or set(frame.stratum) != {layer.stratum}:
            raise ValueError("系统或缺陷层标记不一致")
        if not frame.groupby(["version", "configuration"]).label.nunique().eq(1).all():
            raise ValueError("不同方法的真值不一致")
        universe = set(map(tuple, frame[["version", "configuration"]].to_numpy()))
        versions = sorted(saved.version.unique(), key=lambda v: int(re.search(r"ID_(\d+)$", v)[1]))
        if len(versions) != layer.mutants:
            raise ValueError("案例数量不符")
        total_cases += len(versions)
        for method in METHODS:
            local = frame[frame.method.eq(method)]
            if (
                len(local) != layer.candidates_per_method
                or set(map(tuple, local[["version", "configuration"]].to_numpy())) != universe
            ):
                raise ValueError("方法之间的评价产品不一致")
            expected = saved[saved.method.eq(method)].set_index("version")
            rows = []
            for version in versions:
                part = local[local.version.eq(version)]
                values = classification(part.label.to_numpy(), part.prediction.to_numpy())
                stored = expected.loc[version]
                for key in ("tp", "fp", "tn", "fn"):
                    if values[key] != int(stored[key]):
                        raise ValueError(f"原始混淆矩阵与复算不符：{version}/{method}/{key}")
                if values["n"] != int(stored.candidates):
                    raise ValueError("逐案例评价产品数量不符")
                for current, prior in [
                    ("acc", "accuracy"),
                    ("precision", "precision"),
                    ("recall", "recall"),
                    ("f1", "f1"),
                ]:
                    if values[current] is not None and not math.isclose(
                        values[current], float(stored[prior]), abs_tol=1e-12
                    ):
                        raise ValueError("原始逐案例指标与复算不符")
                rows.append(
                    dict(mutated_project_name=version, **{k: values[v] for k, v in METRICS.items()})
                )
            books.append(
                dict(
                    system=layer.system,
                    stratum=int(layer.stratum),
                    method=method,
                    rows=rows,
                )
            )
            pooled.append(
                dict(
                    system=layer.system,
                    stratum=int(layer.stratum),
                    method=method,
                    **classification(local.label, local.prediction),
                )
            )
    if total_cases != 1570:
        raise ValueError("不是完整1570案例")
    return dict(
        method_results=books,
        pooled=pooled,
        source_inputs=inputs,
        source_receipt_sha256=digest(directory / "verification.json"),
        cases=total_cases,
    )


def verify(root=None):
    from openpyxl import load_workbook

    root = Path(root) if root is not None else ROOT / "experimental_results"
    manifest = read(MANIFEST)
    expected = {r["path"] for r in manifest["workbooks"]}
    required = {f"{n}-fault/{s}-{n}-fault.xlsx" for n in (1, 2, 3) for s in SYSTEMS.values()}
    if expected != required or len(manifest["workbooks"]) != len(required):
        raise ValueError("每个系统与缺陷层必须恰有一个工作簿")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected or {p.name for p in root.iterdir()} != {"1-fault", "2-fault", "3-fault"}:
        raise ValueError("结果目录存在遗漏或额外文件")
    roster = read(ROOT / "configs/paper_cases.json")["cases"]
    systems = set(SYSTEMS.values())
    for layer in (1, 2, 3):
        children = list((root / f"{layer}-fault").iterdir())
        if {p.name for p in children} != {f"{s}-{layer}-fault.xlsx" for s in systems} or any(
            not p.is_file() for p in children
        ):
            raise ValueError("每个缺陷层应直接包含六个系统工作簿，不能有子目录")
    for entry in manifest["workbooks"]:
        path = root / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"工作簿摘要不符：{entry['path']}")
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            if workbook.sheetnames != list(METHODS):
                raise ValueError("工作表名称不符")
            names = {
                r["version"]
                for r in roster
                if r["system"] == entry["system"] and r["stratum"] == entry["stratum"]
            }
            for method in METHODS:
                sheet = workbook[method]
                cells = list(sheet.iter_rows())
                if any(
                    cell.has_style or cell.number_format != "General"
                    for row in cells
                    for cell in row
                ):
                    raise ValueError("工作簿必须使用程序默认样式与常规数字格式")
                rows = [tuple(cell.value for cell in row) for row in cells]
                if any(len(row) != 5 for row in rows) or rows[0] != (
                    "mutated_project_name",
                    *METRICS,
                ):
                    raise ValueError("每张方法工作表必须包含案例名和四项指标")
                ordered = sorted(names, key=lambda v: int(re.search(r"ID_(\d+)$", v)[1]))
                if [r[0] for r in rows[1:]] != ordered:
                    raise ValueError("工作簿案例遗漏或重复")
                if any(
                    v != "n.a." and (not isinstance(v, (float, int)) or not 0 <= v <= 1)
                    for row in rows[1:]
                    for v in row[1:]
                ):
                    raise ValueError("指标应为0到1数值或n.a.")
        finally:
            workbook.close()
    return dict(
        files=len(expected), worksheets=len(METHODS) * len(expected), cases=1570, passed=True
    )
