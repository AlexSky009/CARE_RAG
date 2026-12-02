#!/usr/bin/env bash
# ==============================================================================
# End-to-End One-Command Reproducibility Pipeline for CARE-RAG
# Repository: https://github.com/AlexSky009/Second_RAG_project.git
# Author: Yuntian Lan, Xi'an Jiaotong-Liverpool University
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

echo "[1/7] Setting up Python virtual environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

export PYTHONPATH="${PROJECT_ROOT}/03_CARE_RAG_Source_Code"
export HF_HUB_DISABLE_XET=1

echo "[2/7] Preparing & verifying deterministic 4-benchmark dataset splits (seed=20261202)..."
if [ -f "02_Recombined_Datasets/dataset_split_manifest.json" ]; then
    .venv/bin/python 03_CARE_RAG_Source_Code/experiments/step1_prepare_datasets.py --verify
else
    .venv/bin/python 03_CARE_RAG_Source_Code/experiments/step1_prepare_datasets.py
fi

echo "[3/7] Extracting MPS encoder features (skips if precomputed shards present unless --force)..."
if [ ! -f "04_Experimental_Outputs/feature_shards/test_hotpotqa_arrays.npz" ] || [ "${1:-}" = "--full-recompute" ]; then
    .venv/bin/python 03_CARE_RAG_Source_Code/experiments/step2_extract_mps_features.py --splits dev test stress
fi

echo "[4/7] Running Dev-400 hyperparameter calibration & Test-1600 main/ablation/stress suite..."
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step3_calibrate_dev_params.py
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step4_run_main_and_ablations.py --stages main ablation pareto sensitivity stress

echo "[5/7] Running Cross-SLM generalization across 4 quantized edge models & hardware profiling..."
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step5_run_cross_slm_and_prof.py

echo "[6/7] Generating vector PDF figures & running full pytest integrity + DOI verification..."
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step6_plot_publication_figures.py
.venv/bin/pytest -v 03_CARE_RAG_Source_Code/tests/

echo "[7/7] Reproduction pipeline completed successfully!"
