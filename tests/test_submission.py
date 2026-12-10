"""提交版入口和统计边界：模型不变、独立输出、来源完整。"""
import ast
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from fp_research.config import ROOT
from fp_research.io import digest
from fp_research.evaluation.metrics import classification
from fp_research.evaluation.publication import summarize


class SubmissionChecks(unittest.TestCase):
    def test_frozen_mathematical_implementations_are_unchanged(self):
        proof = json.loads((ROOT / "configs/frozen_model.json").read_text(encoding="utf-8"))
        self.assertEqual(len(proof["files"]), 4)
        for path, sha in proof["files"].items():
            self.assertEqual(digest(ROOT / path), sha, path)

    def test_entrypoint_exposes_current_commands(self):
        p = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "fp_research", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(p.returncode, 0)
        for command in ("detect", "baseline", "experiment", "localize", "reproduce", "verify"):
            self.assertIn(command, p.stdout)

    def test_metrics_use_false_passing_as_positive_and_reject_fractional_labels(self):
        actual = classification([1, 0, 1, 0], [1, 1, 0, 0])
        self.assertEqual([actual[k] for k in ("tp", "fp", "tn", "fn")], [1, 1, 1, 1])
        self.assertEqual(actual["f1"], 0.5)
        with self.assertRaises(ValueError):
            classification([0.2], [0])

    def test_summary_rejects_unequal_denominators(self):
        rows = [
            dict(system="bank", version="v", configuration=str(i), method=m, label=i, prediction=i)
            for m in ("A", "B")
            for i in (0, 1)
        ]
        frame = pd.DataFrame(rows)
        table = summarize(frame, "single")
        self.assertTrue(table[table.system == "Total"].n.eq(2).all())
        self.assertTrue(table[table.system == "Total"].f1.eq(1).all())
        with self.assertRaises(ValueError):
            summarize(frame.iloc[:-1], "single")

    def test_central_detection_output_does_not_create_case_cache(self):
        from fp_research.detection import runner
        from fp_research.detection.cli import run_job

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "case"
            case.mkdir()
            report = case / "config.report.csv.done"
            raw = b"Product,Base,__TEST_OUTPUT__\na,T,__PASSED__\nb,T,__FAILED__\n"
            report.write_bytes(raw)
            job = dict(
                system="bank",
                stratum=1,
                version="v",
                path=str(case),
                candidates=1,
                configurations=2,
            )

            def fake_fit(received, output):
                self.assertEqual(received, job)
                output.mkdir(parents=True)
                (output / "joint.csv").write_text("configuration,prediction\na,1\n")
                (output / "joint.json").write_text('{"stable":true}')
                return "mock"

            with patch.object(runner, "fit", side_effect=fake_fit):
                self.assertTrue(run_job(job, "submission", root / "new"))
            self.assertEqual(report.read_bytes(), raw)
            self.assertFalse((case / ".fp_research").exists())
            self.assertTrue((root / "new/bank/v/config.report.joint.csv").is_file())

    def test_localization_uses_canonical_multiple_fault_predictions(self):
        from fp_research.experiments import catalog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "case"
            case.mkdir()
            (case / "config.report.csv.done").write_text(
                "Product,Base,__TEST_OUTPUT__\na,T,__PASSED__\nb,T,__PASSED__\nf,T,__FAILED__\n"
            )
            canonical = root / "canonical"
            folder = canonical / "gpl/3fault"
            folder.mkdir(parents=True)
            rows = [
                dict(system="gpl", version="v", configuration=c, method=m, score=v, prediction=v)
                for m in ("JBI-FPPD", "CLAP", "PULP", "PULP-default")
                for c, v in (("a", 1), ("b", 0))
            ]
            path = folder / "predictions.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            (canonical / "verification.json").write_text(
                json.dumps(
                    dict(status="passed", artifacts={"gpl/3fault/predictions.csv": digest(path)})
                )
            )
            job = dict(system="gpl", version="v", stratum=3, path=str(case))
            with patch.object(catalog, "CANONICAL", canonical):
                _, original, choices, _, _ = catalog.correction_sets(job)
            self.assertEqual(len(original), 3)
            self.assertEqual(choices["joint"], {"a"})
            self.assertEqual(choices["original"], set())

    def test_ablation_solver_matches_frozen_historical_function(self):
        command = [
            "git",
            "-c",
            "safe.directory=" + ROOT.as_posix(),
            "show",
            "archive/pre-submission-20261209:fp_research/experiments/multiple_ablations.py",
        ]
        p = subprocess.run(command, cwd=ROOT, capture_output=True)
        if p.returncode:
            self.skipTest("历史标签不在此源码分发包内")
        old = ast.parse(p.stdout)
        new = ast.parse((ROOT / "fp_research/experiments/variants.py").read_text(encoding="utf-8"))
        get = lambda tree: next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"
        )
        self.assertEqual(
            ast.dump(get(old), include_attributes=False),
            ast.dump(get(new), include_attributes=False),
        )

    def test_default_pulp_sampling_is_not_silently_changed_by_prepare(self):
        from fp_research.baselines import cli

        job = dict(system="bank", version="v", stratum=1, path="unused")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cli, "select_jobs", return_value=[job]
        ), patch.object(cli, "prepare") as prepare, patch.object(
            cli, "classify"
        ) as classify, patch.object(
            cli, "evaluate"
        ):
            cli.main(
                [
                    "all",
                    "--system",
                    "bank",
                    "--method",
                    "PULP-default",
                    "--run-name",
                    "check",
                    "--output",
                    tmp,
                ]
            )
        self.assertEqual(prepare.call_args.args[2], "PULP")
        self.assertEqual(classify.call_args.args[2], "PULP-default")

    def test_spectrum_replacement_respects_ties_and_partial_membership(self):
        import numpy as np
        from fp_research.baselines.spectrum_sets import project_group_sets

        membership = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.5, 0.5, 0.0]]
        )
        np.testing.assert_allclose(
            project_group_sets([4.0, 4.0, 1.0], membership, 1), [0.5, 0.5, 0.0, 1.0, 0.5]
        )
        np.testing.assert_allclose(
            project_group_sets([4.0, 4.0, 1.0], membership, 2), [1.0, 1.0, 0.0, 1.0, 0.75]
        )

    def test_classic_runner_holds_out_complete_versions(self):
        from fp_research.baselines import classic_runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = []
            folders = {}
            labels = []
            for i in range(3):
                version = f"v{i}"
                directory = root / "features" / version / "PULP"
                directory.mkdir(parents=True)
                rows = []
                for name, status, value in [("f", "F", 0.0), ("p", "TP", 0.1), ("q", "TP", 10.0)]:
                    rows.append(
                        dict(model=name, LABEL=status, **{f"x{k}": value for k in range(50)})
                    )
                pd.DataFrame(rows).to_csv(directory / "features.csv", index=False)
                folders["bank", version] = directory.parent
                jobs.append(
                    dict(
                        system="bank", stratum=1, version=version, path=str(root / "data" / version)
                    )
                )
                labels.extend(
                    [
                        dict(system="bank", version=version, configuration="p", label=1),
                        dict(system="bank", version=version, configuration="q", label=0),
                    ]
                )
            with patch.object(classic_runner, "METHODS", ["K-Means"]), patch.object(
                classic_runner, "ground_truth", return_value=labels
            ):
                classic_runner.run(jobs, folders, root / "result")
            data = pd.read_csv(root / "result/predictions.csv")
            self.assertEqual(len(data), 6)
            self.assertFalse(data.duplicated(["version", "configuration", "method"]).any())
            for marker in (root / "result").glob("bank-*.json"):
                proof = json.loads(marker.read_text(encoding="utf-8"))
                training = set(map(tuple, proof["training"]))
                testing = set(map(tuple, proof["testing"]))
                self.assertFalse(training & testing)
                self.assertTrue(set(map(tuple, proof["validation"])) <= training)


class PaperBudgetChecks(unittest.TestCase):
    def test_paper_budget_covers_exactly_all_registered_cases(self):
        from collections import Counter
        from fp_research.data.protocol import paper_cases, with_protocol

        rows = list(paper_cases().values())
        self.assertEqual(len(rows), 1570)
        self.assertEqual(sum(r["stratum"] == 1 for r in rows), 338)
        self.assertEqual(Counter(r["system"] for r in rows)["gpl"], 372)
        job = dict(system="bank", stratum=1, version="_MultipleBugs_.NOB_1.ID_1")
        self.assertEqual(with_protocol(job, "paper")["inference_budget"]["particles"], 1024)
        self.assertNotIn("inference_budget", with_protocol(job, "adaptive"))
        with self.assertRaises(ValueError):
            with_protocol(dict(job, version="unknown"), "paper")
        with self.assertRaises(ValueError):
            with_protocol(dict(job, stratum=2), "paper")

    def test_paper_run_rejects_changed_evidence_and_adaptive_cache(self):
        from fp_research.detection import runner

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = dict(
                path=str(root),
                inference_budget=dict(particles=1024, sweeps=3, fingerprint="expected"),
            )
            (root / "joint.json").write_text(
                json.dumps(
                    dict(code=runner.code_hash(), parameters=runner.PARAMETERS, numerical_threads=1)
                )
            )
            with patch.object(
                runner, "load_evidence", return_value=(None, {"fingerprint": "changed"})
            ) as load:
                with self.assertRaisesRegex(ValueError, "原始测试证据"):
                    runner.fit(job, output=root)
                load.assert_called_once()
