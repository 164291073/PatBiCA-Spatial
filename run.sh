#!/usr/bin/env bash
# Run from the repository root. Everything under BICA_WORK is private.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
runner=${BICA_PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BICA_DATA=${BICA_DATA:-"$PWD/data"}
export BICA_WORK=${BICA_WORK:-"$PWD/runs"}
if [[ "${1:-help}" != "help" && -n "${PYTHONOPTIMIZE:-}" ]]; then
    echo "Unset PYTHONOPTIMIZE to enable audit assertions." >&2
    exit 2
fi
export BICA_SPLIT="$BICA_WORK/split_seed_42.json"
export BICA_PRED="$BICA_WORK/predictions"
export BASELINE_OUT="$BICA_WORK/paper"
common=(--csv "$BICA_DATA/Traning_Dataset.csv" --images "$BICA_DATA/Training_Dataset" --split "$BICA_SPLIT")
action=${1:-help}
if [[ $# -gt 1 ]]; then echo "Provide a single stage." >&2; exit 2; fi

run_bica() {
    local step=$1 tag model dest train
    local -a seeds
    for tag in 42 43_44; do
        IFS=_ read -r -a seeds <<< "$tag"
        for model in max_no_text patient_no_text spatial_no_text; do
            train="$BICA_WORK/training/screen_$tag/$model"
            case "$step" in
                train) dest="$train" ;;
                infer) dest="$BICA_PRED/screen_$tag/$model" ;;
                robust) dest="$BICA_WORK/robust/screen_$tag/$model" ;;
            esac
            if [[ -s "$dest/ensemble/thresholds.json" ]]; then
                echo "Keeping completed $dest"
                continue
            fi
            case "$step" in
                train) "$runner" bica/run.py "${common[@]}" --out "$dest" --variant "$model" --seeds "${seeds[@]}" ;;
                infer) "$runner" bica/run.py "${common[@]}" --source "$train" --out "$dest" --test --seeds "${seeds[@]}" ;;
                robust) "$runner" bica/run.py "${common[@]}" --source "$train" --out "$dest" --robust --seeds "${seeds[@]}" ;;
            esac
        done
    done
}

train_v6() {
    run_bica train
    run_bica infer
    if [[ ! -f "$BICA_WORK/internal/protocol.json" ]]; then
        "$runner" analysis/compare_fixed.py "$BICA_PRED" --mode test --out "$BICA_WORK/internal"
    fi
}

compare_all() {
    if [[ ! -s "$BICA_PRED/screen_43_44/spatial_no_text/seed_44/test_predictions.csv" ]]; then
        echo "Complete the bica stage before the eight-model comparison." >&2
        exit 1
    fi
    "$runner" baselines/experiment.py check
    "$runner" baselines/experiment.py all
}

paired_analysis() {
    local primary="$BASELINE_OUT/baseline_8models_tables.zip"
    local secondary="$BASELINE_OUT/secondary_8models.zip"
    if [[ ! -s "$secondary" ]]; then
        "$runner" analysis/paired_secondary.py --root "$BASELINE_OUT" --previous "$BICA_PRED"
    fi
    "$runner" analysis/review8.py "$primary" --out "$BICA_WORK/reports/primary"
    "$runner" analysis/audit.py "$primary" "$secondary" --out "$BICA_WORK/reports/paired"
}

perturb() {
    run_bica robust
    "$runner" analysis/robustness.py "$BICA_WORK/robust" --out "$BICA_WORK/reports/validation"
}

case "$action" in
    tables) "$runner" scripts/rebuild_results.py --out "$BICA_WORK/replication"; exit ;;
    verify)
        "$runner" bica/verify.py
        "$runner" baselines/test_recovery.py
        "$runner" scripts/smoke.py
        exit ;;
    prepare|all) "$runner" scripts/prepare_data.py ;;
    smoke|bica|baselines|robust) "$runner" scripts/prepare_data.py --skip-pixels ;;
    paired) paired_analysis; exit ;;
    *) echo "Usage: bash run.sh tables|verify|prepare|smoke|bica|baselines|paired|robust|all"
       [[ "$action" == help ]] && exit 0
       exit 2 ;;
esac

case "$action" in
    prepare) exit 0 ;;
    smoke)
        "$runner" baselines/experiment.py smoke --models resnet50
        "$runner" bica/run.py "${common[@]}" --out "$BICA_WORK/smoke" --variant spatial_no_text \
            --backbone swin_tiny_patch4_window7_224 --size 224 --epochs 1 --freeze 0 --workers 2 --seeds 42 ;;
    bica) train_v6 ;;
    baselines) compare_all ;;
    robust) perturb ;;
    all) train_v6; compare_all; paired_analysis; perturb ;;
esac
