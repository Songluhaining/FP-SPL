"""定位实验的案例选择及明确的预测来源；默认读取六系统正式主表。"""
from pathlib import Path
import pandas as pd
from ..config import ROOT, datasets, archived
from ..data.catalog import select_jobs, read_report
from ..io import read, digest

HISTORY = archived("experimental_results/statement_localization")
UPSTREAM = "62b413b52bbfba1f86a244ddb9f1daed232e329e"
METRICS = ["Tarantula", "Ochiai", "Op2", "Barinel", "Dstar", "Jaccard"]
METHODS = ["original", "joint", "CLAP", "PULP", "PULP-default"]
SYSTEMS = dict(bank="银行账户", elevator="电梯", email="邮件", examdb="考试数据库", gpl="图处理", zipme="压缩")
NAMES = dict(
    original="未修正",
    joint="联合贝叶斯修正",
    CLAP="CLAP修正",
    PULP="PULP等量抽样修正",
    **{"PULP-default": "PULP默认5%修正"},
)


CANONICAL = archived("experimental_results/system_case_results/20261201")


def jobs(system="all", stratum="all", version=None):
    return select_jobs(datasets(), system, stratum, version)


def historical_work_folder(job):
    return Path(job["path"]) / ".fp_research/statement_localization"


def inference_folder(job):
    if job.get("detection_dir"):
        return Path(job["detection_dir"]) / job["system"] / job["version"]
    return Path(job["path"]) / ".fp_research/manual_joint_detection" / job["detection_run"]


def canonical_predictions(job, method):
    relative = f"{job['system']}/{job['stratum']}fault/predictions.csv"
    path = CANONICAL / relative
    proof = read(CANONICAL / "verification.json")
    if proof["status"] != "passed" or digest(path) != proof["artifacts"][relative]:
        raise ValueError("主表预测缺失或摘要不符")
    data = pd.read_csv(path, float_precision="round_trip")
    name = "JBI-FPPD" if method == "joint" else method
    return path, data[(data.version == job["version"]) & (data.method == name)]


def supplied_predictions(job, method):
    if method == "joint":
        path = inference_folder(job) / "joint.csv"
        proof = read(path.parent / "joint.json")
        for name, sha in proof["artifacts"].items():
            if digest(path.parent / name) != sha:
                raise ValueError("指定识别结果摘要改变")
        from ..detection.evidence import verify_unchanged
        from ..detection.runner import code_hash

        verify_unchanged(Path(job["path"]), read(path.parent / "evidence.json"))
        if proof["code"] != code_hash():
            raise ValueError("指定识别结果与当前实现不同")
        return path, pd.read_csv(path, float_precision="round_trip")
    directory = Path(job["predictions_dir"])
    matches = []
    for marker in directory.glob(f"{method}-*.json"):
        proof = read(marker)
        if (job["system"], job["version"]) in set(map(tuple, proof["protocol"]["testing"])):
            path = marker.with_suffix(".csv")
            if digest(path) != proof["sha256"]:
                raise ValueError("指定折外预测摘要改变")
            matches.append(path)
    if len(matches) != 1:
        raise ValueError("每个案例必须提供唯一折外预测")
    path = matches[0]
    data = pd.read_csv(path, float_precision="round_trip")
    return path, data[(data.system == job["system"]) & (data.version == job["version"])]


def correction_sets(job):
    rows = read_report(Path(job["path"]) / "config.report.csv.done")
    passed = {r[0].strip() for r in rows[1:] if r[-1].strip() == "__PASSED__"}
    choices, references, unavailable = {"original": set()}, {}, {}
    for method in METHODS[1:]:
        supplied = (
            bool(job.get("detection_run") or job.get("detection_dir"))
            if method == "joint"
            else bool(job.get("predictions_dir"))
        )
        path, data = (
            supplied_predictions(job, method) if supplied else canonical_predictions(job, method)
        )
        if data.configuration.duplicated().any() or set(data.configuration) != passed:
            raise ValueError(f"{method}预测的产品集合与原报告不一致")
        choices[method] = set(data.loc[data.prediction == 1, "configuration"])
        references[method] = dict(path=str(path), sha256=digest(path))
        unavailable[method] = int(data.score.isna().sum())
    return rows[0], rows[1:], choices, references, unavailable
