"""测试临时文件统一放在仓库内，兼容受限Windows环境。"""
from pathlib import Path
import tempfile

_temporary = Path(__file__).resolve().parents[1] / ".test-tmp"
_temporary.mkdir(exist_ok=True)
tempfile.tempdir = str(_temporary)
