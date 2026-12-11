# JBI-FPPD

## Joint Bayesian Inference for False-Passing Product Detection in Software Product Lines

### Overview

Coincidental correctness remains a challenge in software testing, as faults may go undetected even when all associated tests pass.
In software product lines (SPLs), it can result in false-passing products, whose detection is further complicated by fault variability.
Existing approaches rely on manually designed product-level classification features derived from implementations and testing information.
However, these features may fail to capture diverse fault scenarios, while classification results provide limited insight into underlying faults.
To address these limitations, we reformulate false-passing product detection as probabilistic inference over statement-group-level fault hypotheses and propose JBI-FPPD, a joint Bayesian inference approach.
Each particle represents a joint fault hypothesis by specifying the failure-triggering probability of each statement group.
An adaptive evidence-driven particle sampling and updating mechanism is then designed to approximate the joint posterior distribution of fault hypotheses using observed test evidence.
The inferred hypotheses support product-level fault risk assessment and group-level fault analysis.
We evaluate JBI-FPPD on six publicly available SPL systems against five learning-based methods and two state-of-the-art detection approaches.
The results show that JBI-FPPD improves the F1-score by 20.20%–24.64% in single-fault cases and 18.36%–51.25% in multiple-fault cases.
These results demonstrate the effectiveness of joint probabilistic inference as an alternative to feature-based classification.

![Overview of JBI-FPPD: statement grouping and fault prior specification, sequential Monte Carlo-based fault hypothesis inference, and product-level joint fault risk assessment.](./Framework.png)

### How to Run JBI-FPPD

## Requirements

The implementation has been verified with Python 3.11.4. Install the package and its experimental dependencies from the repository root:

```sh
git clone https://github.com/Songluhaining/JBI-FPPD.git
cd JBI-FPPD
python -m pip install -e ".[experiments]"
```

For detection only, use `python -m pip install -e .`. Dependency versions are listed in [requirements.txt](requirements.txt) and [requirements-experiments.txt](requirements-experiments.txt).
Java-based baseline preparation and VARCOP localization additionally require the external tools specified in [configs/tools.json](configs/tools.json).

## Subject Systems

We evaluate JBI-FPPD on BankAccountTP, Elevator, Email, ExamDB, GPL, and ZipMe, including single-, two-, and three-fault cases.
The final detection comparison includes **338 single-fault cases with 11,465 originally passing products** and **1,232 multiple-fault cases with 22,915 originally passing products**.

Original source code, test results, and coverage files are external inputs and are not bundled with this repository.
Before running detection, update the system directories and fault-layer overrides in [configs/datasets.json](configs/datasets.json).
You may instead set `FP_SPL_DATASETS` to your own configuration file and `FP_SPL_TOOLS` to your external-tool configuration file.
The checked-in paths describe the original experimental environment and must be adapted to your machine.
See [data and evaluation conventions](docs/DATA.md) for the authoritative result sources and the scope of each experiment, including the smaller historical parameter-analysis cohort.

## Run Detection

The unified entry point is [fp_research/__main__.py](fp_research/__main__.py).
Each case is inferred independently, without cross-case training or access to fault locations or evaluation labels.
For example, run a GPL two-fault case using the recorded paper settings:

```sh
python -m fp_research detect --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --protocol paper --output outputs/demo
```

Remove `--version` to run all cases in the selected fault layer.
Use `--system all --stratum all` to select all configured systems and layers; missing input directories produce an error rather than being silently skipped.
The `--stratum` option selects dataset directories and does not supply the fault count to the inference model.

`--protocol paper` uses the recorded per-case particle counts and update rounds in [configs/paper_cases.json](configs/paper_cases.json), and checks that the input evidence matches the original fingerprint.
Omit this option for new cases to use adaptive particle budgets of 256, 1,024, and 4,096.

Results are written under `outputs/demo/<system>/<case>/`:

| File | Contents |
| --- | --- |
| `joint.csv` | Per-product risk scores and detection results |
| `posterior-states.npz` | Final particles for the two recorded random seeds |
| `evidence.json` | Statement groups and input provenance |
| `joint.json` | Sampling settings, diagnostics, and output checksums |
| `config.report.joint.csv` | Separate configuration report with detected false-passing products relabeled as failed |

Original source files, tests, coverage, and configuration reports remain unchanged.

## Experimental Results

Only organized per-case detection results are distributed under `experimental_results/`:

```text
experimental_results/
  1-fault/
  2-fault/
  3-fault/
```

Each fault layer directly contains the six system workbooks for BankAccountTP, Elevator, Email, ExamDB, GPL, and ZipMe, with no system subdirectories.
Each system and fault layer has exactly one `.xlsx` workbook, for example `1-fault/BankAccountTP-1-fault.xlsx`.
Each workbook contains one worksheet per method setting, including the explicitly separated `PULP` and `PULP-default` sampling settings.
Every worksheet contains all mutant cases and exactly five columns: `mutated_project_name`, `acc`, `pre`, `recall`, and `f1-score`.
Case names retain the original mutant directory names and are sorted by mutant identifier.

Metrics are recomputed from the saved predictions for originally passing products, with false-passing products as the positive class.
Numeric values are stored as fractions and use the program-default General format.
The workbooks use default spreadsheet styling, without custom fonts, header fills, bold text, borders, column widths, or frozen panes.
`n.a.` denotes an undefined metric caused by a zero denominator; it is not a zero score.
For example, recall cannot be computed for a case with no false-passing products.
Per-case metrics should not be averaged to recover the pooled system-level metrics reported in the paper.

To verify workbook checksums, the directory layout, and complete case coverage:

```sh
python -m fp_research verify
```

The complete historical predictions and other research records are kept outside this repository.
If you have that archive, configure `JBI_FPPD_ARCHIVE` or supply its root explicitly to recompute the original paper statistics:

```sh
python -m fp_research reproduce --archive-root "path/to/experimental-archive" --output outputs/paper
```

This command reads archived predictions; it does not rerun inference or retrain the baseline classifiers.
The `baseline`, `experiment`, and `localize` commands remain available for new experiments.
New runs write to `outputs/` and do not add files to the published results directory.
See [complete commands and output descriptions](docs/RUNNING.md) for details.

## Code Structure

| Directory | Purpose |
| --- | --- |
| `fp_research/data/` | Case selection and test-coverage input |
| `fp_research/detection/` | Joint Bayesian inference and product-risk assessment |
| `fp_research/baselines/` | Feature extraction and comparison methods |
| `fp_research/experiments/` | Ablation, localization, replacement, and parameter experiments |
| `fp_research/evaluation/` | Evaluation labels, metrics, and archived-result verification |
| `fp_research/localization/` | Integration with the fixed VARCOP source snapshot |
| `configs/` | Dataset paths, external tools, and recorded experimental settings |
| `experimental_results/` | Per-case detection workbooks grouped by fault count and system |
| `tools/` | Paper plotting and submission-package generation |

See [architecture](docs/ARCHITECTURE.md) for module relationships.

## Verification

```sh
python -m fp_research verify
python -m unittest discover -s tests -t . -v
```

The published workbooks have been independently checked against all 56,520 per-case metric values reconstructed from the archived predictions. The test suite also checks model behavior, source integrity, independent output, and workbook structure.
The four mathematical implementation files and the vendored VARCOP snapshot retain their verified contents.
Published workbook checksums and case counts are registered in [configs/case_results.json](configs/case_results.json). Historical input specifications remain in [configs/artifacts.json](configs/artifacts.json); those inputs are stored in an external archive.

Checks requiring the original CLAP source tree or local historical tags are explicitly skipped when these optional inputs are unavailable.
