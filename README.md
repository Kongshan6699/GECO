# GECO: Goal-Conditioned Cohort Discovery for Heterogeneous Tabular Data

Reference implementation of the paper:

> **From natural-language goals to cohort decisions: A goal-conditioned framework for heterogeneous tabular data**

GECO turns one natural-language goal into an interpretable target cohort from a heterogeneous table. This release is a readability-refactored version of the research code; its computational behavior is unchanged. The pipeline has four modules:

| Module | File | Role |
|---|---|---|
| 1 | geco/preprocessor.py | Encode numeric, categorical and text fields; standardize once |
| 2 | geco/weights.py | Estimate signed field importances with repeated LLM calls |
| 3 | geco/cluster.py | Discover cohorts by editing the mutual-nearest-neighbor graph |
| 4 | geco/explainer.py | Judge and explain cohorts from computed profiles |

Module 3 is the core graph procedure. Module 4 uses an LLM only after the cohort statistics have been computed by code.

## Repository layout

    geco/                Python package
      __init__.py        Package metadata
      preprocessor.py    Module 1: heterogeneous encoding and standardization
      weights.py         Module 2: goal-conditioned signed field weights
      cluster.py         Module 3: evidence-guided graph discovery
      explainer.py       Module 4: profile-grounded cohort decision
    pipeline.py          End-to-end command-line entry point
    requirements.txt     Python dependencies
    .env.example         API-key template
    LICENSE              PolyForm Noncommercial License 1.0.0

## Python API

    from geco.preprocessor import UnifiedPreprocessor
    from geco.weights import GoalWeightGenerator
    from geco.cluster import GoalGuidedTNNEngine
    from geco.explainer import ResultExplainer

The command-line entry point imports the same classes from the package.

## Requirements

- Python 3.11 (the paper used Python 3.11.6)
- A DeepSeek API key for Modules 1, 2 and 4 when categorical/text fields are present

    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/macOS
    # source .venv/bin/activate

    pip install -r requirements.txt

Set the key as an environment variable; do **not** hard-code it in a file:

    # Windows PowerShell
    $env:DEEPSEEK_API_KEY="sk-..."

    # Linux/macOS
    export DEEPSEEK_API_KEY="sk-..."

The default model alias is deepseek-flash for all LLM stages.

On Windows, run chcp 65001 or use Windows Terminal if Chinese console output appears garbled.

## Input data

A CSV file with one row per record. Feature columns may be numeric, categorical or text. Identifier and reference-label columns are excluded automatically when their names match the common patterns in pipeline.py; otherwise pass --features explicitly.

    age,income,contract,review_text,churn
    42,58000,two-year,"fast delivery, good quality",0
    35,41000,monthly,"late delivery",1

- Reference labels are used only for evaluation; the pipeline itself never needs them.
- The number of cohorts is derived by the algorithm, not supplied by the user.
- Datasets are not bundled; provide your own CSV.

## Quick start

    python pipeline.py \
      --csv path/to/your_data.csv \
      --goal "Find high-value customers who complain frequently" \
      --dataset-description "Customer records with billing, contract and review fields." \
      --features "age,income,contract,review_text" \
      --out runs/demo

PowerShell one-liner:

    python pipeline.py --csv path/to/your_data.csv --goal "Find high-value customers who complain frequently" --dataset-description "Customer records with billing, contract and review fields." --features "age,income,contract,review_text" --out runs/demo

The pipeline still asks interactively for confirmation of detected field types and, if omitted, for the goal and dataset description. Press Enter to accept the inferred types. To run fully non-interactively, pass --goal, --dataset-description and --features, and press Enter at the type-confirmation prompt.

## Command-line options

| Option | Meaning |
|---|---|
| --csv PATH | Input CSV; overrides CSV_PATH in pipeline.py |
| --goal TEXT | Natural-language cohort goal |
| --dataset-description TEXT | Dataset context shown to the LLM |
| --features a,b,c | Feature columns to use |
| --goal-id ID | Goal identifier used in cache/output files (default G1) |
| --weights-cache PATH | Reuse Module 2 scores; skips LLM weight calls |
| --no-explain | Skip Module 4 (no cohort names/target decision) |
| --out DIR | Output directory; default is <csv>_result/ |

## Outputs

When --out is given, the run writes:

| File | Content |
|---|---|
| encoded.csv | Encoded matrix before standardization |
| standardized.csv | Standardized analysis matrix |
| weights.json | Module 2 weights in cache format |
| weight_medians.csv | Per-field median score and rationale |
| clustered_original.csv | Original rows plus a cluster label column; target cohorts are marked |
| terminal_output.txt | Full console log |

weights.json can be passed back with --weights-cache to reproduce a run without repeated Module 2 calls.

## Reproducibility notes

- Module 3 is deterministic given the evidence matrix and fixed seeds; its candidate scale grid is k = 4..20.
- Module 2 uses ten scoring rounds and the median; Module 4 uses one judgment call plus an add-only boundary review.
- LLM outputs can vary across provider versions; the model alias is recorded in the code and the paper.
- The paper lists the public datasets used in the evaluation.

## Data and code availability

The benchmark datasets are public and are not bundled with this repository. The implementation and the exact prompt templates are publicly available at https://github.com/Kongshan6699/GECO.

## Citation

If you use this code, please cite:

    @article{geco2026,
      title   = {From natural-language goals to cohort decisions: A goal-conditioned framework for heterogeneous tabular data},
      author  = {{GECO authors}},
      journal = {Knowledge-Based Systems},
      year    = {2026},
      note    = {Manuscript under review; see the paper for the full author list}
    }

## License

This project is released under the PolyForm Noncommercial License 1.0.0.
Academic research, teaching and non-commercial benchmarking are permitted.
Commercial use requires prior written permission from the copyright holder.
See LICENSE for the full terms.

## Contact

See the paper for corresponding author information.
