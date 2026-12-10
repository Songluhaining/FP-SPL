"""用标准库从逐产品记录重算最终消融表，独立于模型和指标库。"""
import argparse
import csv
from pathlib import Path

from ..io import read, digest, atomic_json


def audit(folder):
    folder = Path(folder).resolve()
    proof = read(folder / "verification.json")
    assert (
        proof["status"] == "passed"
        and proof["single_complete_six"]
        and proof["multiple_complete_six"]
    )
    target = folder / "table_audit.json"
    assert not target.exists(), "独立核查记录不覆盖历史文件"
    inputs = {str(folder / "verification.json"): digest(folder / "verification.json")}
    statistics = {}
    for scenario, expected_n, expected_cases in [("single", 11465, 338), ("multiple", 22915, 1232)]:
        path = folder / (scenario + "_predictions.csv")
        assert digest(path) == proof["artifacts"][path.name]
        inputs[str(path)] = digest(path)
        counts, products, cases, labels = {}, {}, {}, {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                m = row["method"]
                key = (row["system"], row["version"], row["configuration"])
                y = int(row["label"])
                p = int(row["prediction"])
                assert y in (0, 1) and p == int(float(row["score"]) >= 0.5)
                if m not in counts:
                    counts[m] = dict(tp=0, fp=0, tn=0, fn=0)
                    products[m] = set()
                    cases[m] = set()
                assert key not in products[m]
                products[m].add(key)
                cases[m].add(key[:2])
                assert labels.setdefault(key, y) == y
                cell = "tp" if y == 1 and p == 1 else "fn" if y == 1 else "fp" if p == 1 else "tn"
                counts[m][cell] += 1
        assert len(counts) == 5
        base = products["JBI-FPPD"]
        assert {k[0] for k in base} == {"bank", "elevator", "email", "examdb", "gpl", "zipme"}
        for m, c in counts.items():
            assert (
                products[m] == base and len(base) == expected_n and len(cases[m]) == expected_cases
            )
            denominator = 2 * c["tp"] + c["fp"] + c["fn"]
            assert denominator > 0
            c.update(
                n=expected_n,
                cases=expected_cases,
                acc=100 * (c["tp"] + c["tn"]) / expected_n,
                f1=200 * c["tp"] / denominator,
            )
        statistics[scenario] = counts
    path = folder / "ablation_six_systems.csv"
    assert digest(path) == proof["artifacts"][path.name]
    inputs[str(path)] = digest(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 5 and len({r["method"] for r in table}) == 5
    fields = ("single_acc", "single_f1", "multiple_acc", "multiple_f1")
    baseline = {k: statistics[k.split("_")[0]]["JBI-FPPD"][k.split("_")[1]] for k in fields}
    baseline["average"] = sum(baseline.values()) / 4
    for row in table:
        method = row["method"]
        values = {k: statistics[k.split("_")[0]][method][k.split("_")[1]] for k in fields}
        values["average"] = sum(values.values()) / 4
        for k, v in values.items():
            assert abs(float(row[k]) - v) < 1e-9, (method, k, row[k], v)
            assert abs(float(row[k + "_delta_pp"]) - (v - baseline[k])) < 1e-9
    atomic_json(
        target,
        dict(
            status="passed",
            script_sha256=digest(Path(__file__)),
            inputs=inputs,
            statistics=statistics,
            all_five_methods_same_product_sets=True,
            no_omitted_duplicate_cases_or_products=True,
            table_cells_and_deltas_checked=True,
            average="Arithmetic mean of single ACC/F1 and multiple ACC/F1; calculated before rounding.",
        ),
    )
    print("标准库独立统计通过：六系统、五方法、全部表格数值和差值一致。", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    audit(p.parse_args().output)
