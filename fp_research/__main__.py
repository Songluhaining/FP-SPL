"""统一入口：识别、比较、实验、定位和论文结果复算。"""
import argparse
import importlib
import sys

COMMANDS = {
    "detect": "detection.cli",
    "baseline": "baselines.cli",
    "experiment": "experiments.study",
    "localize": "experiments.cli",
    "reproduce": "evaluation.publication",
    "verify": "evaluation.publication",
    "archive-check": "evaluation.archive",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="FP-SPL 1.0.0")
    parser.add_argument("command", choices=COMMANDS)
    parsed = parser.parse_args(sys.argv[1:2])
    arguments = sys.argv[2:]
    if parsed.command == "verify":
        arguments = ["--verify-only", *arguments]
    return importlib.import_module("fp_research." + COMMANDS[parsed.command]).main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
