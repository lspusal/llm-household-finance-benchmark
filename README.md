# finwelfare

Benchmark of household financial decisions for language models: 1,800 synthetic decisions in 14 matched variants,
six task families, deterministic scoring in dollars.

## Contents

```
configs/         benchmark, model registry (pinned revisions), experimental conditions, data sources
data/synthetic/  frozen benchmark v1 (scenarios, variants, prompts, MANIFEST.json with SHA-256)
data/processed/  calibration_v1.json
data/raw/        SOURCES_MANIFEST.json (URLs and SHA-256 of the public sources)
src/finwelfare/  solvers, tasks, prompts, parsing, scoring, inference, analysis
scripts/         numbered pipeline steps
slurm/           resumable inference job and submission script
env/             pinned package versions (CPU and GPU)
```

## Reproduce

CPU environment:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e '.[analysis]'
```

Calibration data and benchmark:

```bash
python scripts/00_download_sources.py
python scripts/01_build_calibration.py
python scripts/02_generate_benchmark.py --check
```

`--check` regenerates the benchmark in memory and compares it with the frozen checksums.

Inference (SLURM, NVIDIA H100, vLLM 0.30.0):

```bash
uv venv .venv-gpu --python 3.12 && source .venv-gpu/bin/activate
uv pip install -r env/requirements-gpu.lock.txt
python scripts/hpc_download_models.py --models <keys from configs/models.yaml>
python scripts/verify_weights.py
python slurm/submit.py --bundle --models <keys> --condition <name> --time 04:00:00
```

Conditions are defined in `configs/experiments.yaml`. Each run writes shards to
`outputs/responses/{model}__{condition}/` and a manifest to `outputs/manifests/`; resubmitting resumes it.

Scoring and analysis:

```bash
python scripts/04_score_responses.py
python scripts/05_analyze.py
python scripts/08_sensitivity_extra.py
python scripts/11_headline_synthesis.py
python scripts/12_calculator_analysis.py
python scripts/06_make_appendix.py
python scripts/07_resource_summary.py
```

Estimates are written to `outputs/*.csv`; tables, figures and number macros to `report/`.
Model responses are not stored in this repository.
