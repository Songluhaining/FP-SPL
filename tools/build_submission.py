"""打包活动源码和已登记论文输入；不包含原始数据集、缓存或旧脚本。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fp_research.evaluation.case_results import verify
from fp_research.io import read
from fp_research.io import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("输出文件已存在，请使用新名称")
    verify()
    registered = {
        "experimental_results/" + r["path"]: r["sha256"]
        for r in read(ROOT / "configs/case_results.json")["workbooks"]
    }
    files = {ROOT / p for p in registered}
    for name in ("fp_research", "configs", "docs", "tests", "tools"):
        files.update(
            p
            for p in (ROOT / name).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and (p.suffix in {".py", ".java", ".json", ".md"} or p.name == "SOURCE.json")
            and not p.is_relative_to(ROOT / "tools/experimental_results")
        )
    files.update(
        p
        for p in (ROOT / "fp_research/vendor").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    files.update(
        ROOT / p
        for p in (
            "README.md",
            "Framework.png",
            "pyproject.toml",
            "requirements.txt",
            "requirements-experiments.txt",
            ".gitattributes",
            ".gitignore",
        )
    )
    entries = {}
    for path in sorted(files):
        resolved = path.resolve()
        if not resolved.is_relative_to(ROOT):
            raise ValueError("提交文件超出仓库")
        entries[path.relative_to(ROOT).as_posix()] = dict(
            sha256=digest(path), bytes=path.stat().st_size
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in entries:
            archive.write(ROOT / name, name)
        archive.writestr(
            "SUBMISSION_MANIFEST.json",
            json.dumps(
                dict(
                    version="1.0.0",
                    files=entries,
                    raw_datasets_included=False,
                    published_results_sha256=registered,
                ),
                ensure_ascii=False,
                indent=2,
            ),
        )
    with zipfile.ZipFile(output) as archive:
        for name, item in entries.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != item["sha256"]:
                raise ValueError("提交压缩包摘要不符")
    print("提交包已生成并核验：", output, "文件", len(entries), "字节", output.stat().st_size)


if __name__ == "__main__":
    main()
