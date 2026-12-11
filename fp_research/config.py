"""统一解析仓库路径、数据和外部工具。"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCATIONS = (
    Path(os.environ.get("FP_SPL_DATASETS", str(ROOT / "configs/datasets.json")))
    .expanduser()
    .resolve()
)


def datasets():
    return json.loads(LOCATIONS.read_text(encoding="utf-8"))


def archive_root():
    return (
        Path(os.environ.get("JBI_FPPD_ARCHIVE", str(ROOT.parent / "实验结果"))).expanduser().resolve()
    )


def archived(relative):
    relative = Path(str(relative).replace("\\", "/"))
    if ".." in relative.parts:
        raise ValueError("归档路径不能越过归档目录")
    return archive_root() / relative.relative_to("experimental_results")


def tool(name):
    configuration = Path(
        os.environ.get("FP_SPL_TOOLS", str(ROOT / "configs/tools.json"))
    ).expanduser()
    value = Path(json.loads(configuration.read_text(encoding="utf-8"))[name])
    return value if value.is_absolute() else (ROOT / value).resolve()
