"""选择新案例自适应计算或论文记录的实际计算预算。"""
from functools import lru_cache
from ..config import ROOT
from ..io import read


@lru_cache(maxsize=1)
def paper_cases():
    rows = read(ROOT / "configs/paper_cases.json")["cases"]
    return {(r["system"], r["version"]): r for r in rows}


def with_protocol(job, protocol):
    if protocol == "adaptive":
        return dict(job)
    if protocol != "paper":
        raise ValueError("未知计算协议")
    row = paper_cases().get((job["system"], job["version"]))
    if row is None or int(row["stratum"]) != int(job["stratum"]):
        raise ValueError("此案例未登记论文计算设置，请改用自适应计算")
    return dict(job, inference_budget={k: row[k] for k in ("particles", "sweeps", "fingerprint")})
