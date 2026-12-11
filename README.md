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

We evaluate JBI-FPPD on six software product lines, which can be download at [here](https://tuanngokien.github.io/splc2021/).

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


## Verification

```sh
python -m fp_research verify
python -m unittest discover -s tests -t . -v
```
