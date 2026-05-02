#!/usr/bin/env bash
# Evaluate every M1 / M2 / M2-LR final_adapter on both CMI-Bench
# instrument tasks (NSynth-Instrument multi-class + MTG-Instrument
# multi-label). One model load per adapter (uses --task both).
#
# Usage:
#   bash scripts/evaluate_cmi_all.sh                 # all 18 cells, GPU 0
#   bash scripts/evaluate_cmi_all.sh --device cuda:1
#   bash scripts/evaluate_cmi_all.sh --limit 200     # smoke run
#   bash scripts/evaluate_cmi_all.sh --filter m1_    # only M1 cells
#   bash scripts/evaluate_cmi_all.sh --filter beats  # only BEATs
#
# To parallelize across the 4 GPUs:
#   bash scripts/evaluate_cmi_all.sh --device cuda:0 --filter m1_   &
#   bash scripts/evaluate_cmi_all.sh --device cuda:1 --filter m2_   &
#   bash scripts/evaluate_cmi_all.sh --device cuda:2 --filter m2lr_ &
#   wait

set -euo pipefail

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

# This project uses the `mumt621` micromamba env (peft 0.19, torch 2.11+cu128).
# Override with $PY if you want a different interpreter.
PY="${PY:-/datapool/data2/home/ruihan/micromamba/envs/mumt621/bin/python}"

DEVICE="cuda:0"
BATCH=4
LIMIT=""
FILTER=""
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        --batch)  BATCH="$2";  shift 2 ;;
        --limit)  LIMIT="--limit $2"; shift 2 ;;
        --filter) FILTER="$2"; shift 2 ;;
        --force)  FORCE=1; shift ;;     # re-run even if metrics.json exists
        -h|--help)
            grep "^#" "$0" | head -25
            exit 0 ;;
        *) echo "unknown arg: $1"; exit 2 ;;
    esac
done

# 18 cells: {m1, m2, m2lr} x {beats, clap, panns} x {seed42, seed43}
# adapter dir names follow these patterns:
#   m1_<enc>            (seed 42)
#   m1_<enc>_seed43
#   m2_<enc>_unfrozen   (seed 42)
#   m2_<enc>_unfrozen_seed43
#   m2lr_<enc>_unfrozen (seed 42)
#   m2lr_<enc>_unfrozen_seed43
ADAPTERS=()
for run in m1_beats m1_clap m1_panns \
           m2_beats_unfrozen m2_clap_unfrozen m2_panns_unfrozen \
           m2lr_beats_unfrozen m2lr_clap_unfrozen m2lr_panns_unfrozen; do
    for suffix in "" "_seed43"; do
        cell="${run}${suffix}"
        [[ -d "outputs/${cell}/final_adapter" ]] && ADAPTERS+=("${cell}")
    done
done

if [[ -n "$FILTER" ]]; then
    KEPT=()
    for c in "${ADAPTERS[@]}"; do
        [[ "$c" == *"$FILTER"* ]] && KEPT+=("$c")
    done
    ADAPTERS=("${KEPT[@]}")
fi

if [[ ${#ADAPTERS[@]} -eq 0 ]]; then
    echo "no adapters found (filter=$FILTER)"
    exit 1
fi

echo "==> $(date)  device=$DEVICE  batch=$BATCH  $LIMIT"
echo "==> ${#ADAPTERS[@]} adapter(s) to evaluate:"
printf '       %s\n' "${ADAPTERS[@]}"

mkdir -p logs/cmi_eval

derive_config() {
    # m1_beats             -> configs/exp/m1_beats.yaml
    # m1_beats_seed43      -> configs/exp/m1_beats.yaml
    # m2_beats_unfrozen    -> configs/exp/m2_beats_unfrozen.yaml
    # m2_beats_unfrozen_seed43 -> configs/exp/m2_beats_unfrozen.yaml
    local cell="$1"
    local cfg
    cfg="${cell%_seed[0-9]*}"
    echo "configs/exp/${cfg}.yaml"
}

for cell in "${ADAPTERS[@]}"; do
    adapter="outputs/${cell}/final_adapter"
    config="$(derive_config "$cell")"
    if [[ ! -f "$config" ]]; then
        echo "[SKIP] $cell: missing config $config" | tee -a logs/cmi_eval/_summary.log
        continue
    fi
    nsynth_done="${adapter}/eval_cmi_nsynth/metrics.json"
    mtg_done="${adapter}/eval_cmi_mtg/metrics.json"
    if [[ $FORCE -eq 0 && -f "$nsynth_done" && -f "$mtg_done" && -z "$LIMIT" ]]; then
        echo "[SKIP] $cell: already evaluated (use --force to re-run)" \
             | tee -a logs/cmi_eval/_summary.log
        continue
    fi
    log="logs/cmi_eval/${cell}.log"
    echo "==> $(date)  $cell  →  $log"
    if "$PY" scripts/evaluate_cmi.py \
            --config "$config" \
            --adapter "$adapter" \
            --task both \
            --device "$DEVICE" \
            --batch "$BATCH" \
            $LIMIT \
            > "$log" 2>&1; then
        # Append a one-line summary
        nsy_acc=$("$PY" -c "import json; m=json.load(open('${nsynth_done}')); print(f\"{m['accuracy']:.4f}\")" 2>/dev/null || echo "?")
        mtg_mic=$("$PY" -c "import json; m=json.load(open('${mtg_done}'));    print(f\"{m['micro_f1']:.4f}\")" 2>/dev/null || echo "?")
        mtg_mac=$("$PY" -c "import json; m=json.load(open('${mtg_done}'));    print(f\"{m['macro_f1']:.4f}\")" 2>/dev/null || echo "?")
        echo "[OK]   $cell  nsynth_acc=$nsy_acc  mtg_micro=$mtg_mic  mtg_macro=$mtg_mac" \
             | tee -a logs/cmi_eval/_summary.log
    else
        echo "[FAIL] $cell  (see $log)" | tee -a logs/cmi_eval/_summary.log
    fi
done

echo "==> done. summary: logs/cmi_eval/_summary.log"
