#!/usr/bin/env bash
# ==============================================================================
# End-to-End One-Command Reproducibility Pipeline for CARE-RAG
# Repository: https://github.com/AlexSky009/Second_RAG_project.git
# Author: Yuntian Lan, Xi'an Jiaotong-Liverpool University
#
# Modes:
#   bash reproduce_pipeline.sh                  # Fast verify from cached shards/checkpoints
#   bash reproduce_pipeline.sh --rerun-slm      # Re-execute all live MLX SLM inferences
#   bash reproduce_pipeline.sh --full-recompute # Recompute MPS encoder shards + all SLM runs
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

MODE="${1:-}"
FORCE_SLM_FLAG=""
if [ "${MODE}" = "--rerun-slm" ] || [ "${MODE}" = "--full-recompute" ]; then
    FORCE_SLM_FLAG="--force"
fi

echo "[1/7] Setting up Python 3.12+ virtual environment..."
if [ ! -d ".venv" ]; then
    PY_BIN=""
    for cand in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
                PY_BIN="${cand}"
                break
            fi
        fi
    done
    if [ -z "${PY_BIN}" ]; then
        echo "ERROR: Python >= 3.11 (recommended Python 3.12 on Apple Silicon macOS) is required." >&2
        exit 1
    fi
    echo "Creating virtual environment using ${PY_BIN}..."
    "${PY_BIN}" -m venv .venv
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

echo "[3/7] Extracting MPS encoder features (skips if precomputed shards present unless --full-recompute)..."
if [ ! -f "04_Experimental_Outputs/feature_shards/test_hotpotqa_arrays.npz" ] || [ "${MODE}" = "--full-recompute" ]; then
    .venv/bin/python 03_CARE_RAG_Source_Code/experiments/step2_extract_mps_features.py --splits dev test stress
fi

echo "[4/7] Running Dev-400 hyperparameter calibration & Test-1600 main/ablation/stress/optimality suite..."
if [ ! -f "04_Experimental_Outputs/logs/dev_400_calibrated_config.json" ] || [ -n "${FORCE_SLM_FLAG}" ]; then
    .venv/bin/python 03_CARE_RAG_Source_Code/experiments/step3_calibrate_dev_params.py
fi
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step4_run_main_and_ablations.py --stages main ablation pareto sensitivity stress optimality ${FORCE_SLM_FLAG}

echo "[5/7] Running Cross-SLM generalization across 4 quantized edge models & hardware profiling..."
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step5_run_cross_slm_and_prof.py ${FORCE_SLM_FLAG}

echo "[6/7] Generating vector PDF figures, LaTeX tables & running full pytest integrity suite..."
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step6_plot_publication_figures.py
.venv/bin/python 03_CARE_RAG_Source_Code/experiments/step7_render_latex_tables_and_case_study.py
.venv/bin/pytest -v 03_CARE_RAG_Source_Code/tests/

echo "[7/7] Reproduction pipeline completed successfully!"
