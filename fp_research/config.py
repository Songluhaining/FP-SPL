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


def tool(name):
    configuration = Path(
        os.environ.get("FP_SPL_TOOLS", str(ROOT / "configs/tools.json"))
    ).expanduser()
    value = Path(json.loads(configuration.read_text(encoding="utf-8"))[name])
    return value if value.is_absolute() else (ROOT / value).resolve()
