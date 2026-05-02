#!/usr/bin/env bash
# Redistribute the 18-cell CMI eval across N GPUs (default: 0..7).
#
# Each GPU gets a queue of cells assigned round-robin. Within a queue, cells
# run sequentially (one model at a time per GPU). Across GPUs, queues run
# in parallel. Cells whose metrics already exist with the full sample count
# (NSynth=4096, MTG=5115) are skipped; partial / smoke results (e.g. n=8)
# are wiped and re-queued.
#
# IMPORTANT: kill any in-flight evaluate_cmi_all.sh wrappers FIRST, otherwise
# you race them and waste GPU time. See README at the bottom of this file.
#
# Usage:
#   bash scripts/evaluate_cmi_redistribute.sh                # use cuda:0..7
#   bash scripts/evaluate_cmi_redistribute.sh 1,2,3,4,5,6,7  # exclude cuda:0
#   bash scripts/evaluate_cmi_redistribute.sh --dry-run      # show plan only

set -euo pipefail

PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJ_ROOT"

PY="${PY:-/datapool/data2/home/ruihan/micromamba/envs/mumt621/bin/python}"
BATCH="${BATCH:-4}"
DRY_RUN=0

ARGS=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY_RUN=1 ;;
        *) ARGS+=("$a") ;;
    esac
done

GPUS="${ARGS[0]:-0,1,2,3,4,5,6,7}"
IFS=',' read -ra GPU_LIST <<< "$GPUS"

ALL_CELLS=(
    m1_beats m1_beats_seed43
    m1_clap  m1_clap_seed43
    m1_panns m1_panns_seed43
    m2_beats_unfrozen  m2_beats_unfrozen_seed43
    m2_clap_unfrozen   m2_clap_unfrozen_seed43
    m2_panns_unfrozen  m2_panns_unfrozen_seed43
    m2lr_beats_unfrozen  m2lr_beats_unfrozen_seed43
    m2lr_clap_unfrozen   m2lr_clap_unfrozen_seed43
    m2lr_panns_unfrozen  m2lr_panns_unfrozen_seed43
)

NSY_FULL=4096
MTG_FULL=5115

is_full_done() {
    local cell="$1"
    local nsy="outputs/${cell}/final_adapter/eval_cmi_nsynth/metrics.json"
    local mtg="outputs/${cell}/final_adapter/eval_cmi_mtg/metrics.json"
    [ -f "$nsy" ] || return 1
    [ -f "$mtg" ] || return 1
    local n
    n=$("$PY" -c "import json; print(json.load(open('$nsy'))['n_predictions'])" 2>/dev/null) || return 1
    [ "$n" = "$NSY_FULL" ] || return 1
    n=$("$PY" -c "import json; print(json.load(open('$mtg'))['n_predictions'])" 2>/dev/null) || return 1
    [ "$n" = "$MTG_FULL" ]
}

derive_config() {
    local cell="$1"
    local cfg="${cell%_seed[0-9]*}"
    echo "configs/exp/${cfg}.yaml"
}

# --------- partition ---------
REMAINING=()
for cell in "${ALL_CELLS[@]}"; do
    [ -d "outputs/${cell}/final_adapter" ] || { echo "[MISSING] $cell — no final_adapter dir"; continue; }
    if is_full_done "$cell"; then
        echo "[DONE]    $cell"
    else
        # wipe stale partial (e.g. smoke run) so wrapper writes fresh
        if [ -d "outputs/${cell}/final_adapter/eval_cmi_nsynth" ] || [ -d "outputs/${cell}/final_adapter/eval_cmi_mtg" ]; then
            echo "[REQUEUE] $cell  (will clear stale partial)"
            if [ "$DRY_RUN" != "1" ]; then
                rm -rf "outputs/${cell}/final_adapter/eval_cmi_nsynth"
                rm -rf "outputs/${cell}/final_adapter/eval_cmi_mtg"
            fi
        else
            echo "[QUEUE]   $cell"
        fi
        REMAINING+=("$cell")
    fi
done

if [ ${#REMAINING[@]} -eq 0 ]; then
    echo "==> nothing to do"
    exit 0
fi

# --------- assign cells to GPU lanes round-robin ---------
declare -A QUEUE
for i in "${!REMAINING[@]}"; do
    gpu="${GPU_LIST[$(( i % ${#GPU_LIST[@]} ))]}"
    QUEUE[$gpu]+="${REMAINING[$i]} "
done

echo ""
echo "==> plan: ${#REMAINING[@]} cells across ${#GPU_LIST[@]} GPUs"
for gpu in "${GPU_LIST[@]}"; do
    q="${QUEUE[$gpu]:-}"
    [ -z "$q" ] && continue
    n=$(echo "$q" | wc -w)
    printf "  cuda:%s  (%d cells)  " "$gpu" "$n"
    echo "$q"
done

if [ "$DRY_RUN" = "1" ]; then
    echo "==> dry-run, exiting"
    exit 0
fi

mkdir -p logs/cmi_eval

# --------- launch one bg lane per GPU ---------
# Stagger lane spawns so we don't have N processes hammering NFS for the same
# 7B-model weights simultaneously. STAGGER_SECONDS overridable via env var.
STAGGER_SECONDS="${STAGGER_SECONDS:-30}"

PIDS=()
spawn_idx=0
for gpu in "${GPU_LIST[@]}"; do
    q="${QUEUE[$gpu]:-}"
    [ -z "$q" ] && continue
    lane_log="logs/cmi_eval/_lane_cuda${gpu}.log"
    [ "$spawn_idx" -gt 0 ] && sleep "$STAGGER_SECONDS"
    spawn_idx=$((spawn_idx+1))
    (
        echo "[lane cuda:${gpu}] start  $(date)" >> "$lane_log"
        for cell in $q; do
            config=$(derive_config "$cell")
            cell_log="logs/cmi_eval/${cell}.log"
            echo "[lane cuda:${gpu}] -> $cell  ($(date))" >> "$lane_log"
            if PYTHONUNBUFFERED=1 "$PY" -u scripts/evaluate_cmi.py \
                    --config "$config" \
                    --adapter "outputs/${cell}/final_adapter" \
                    --task both \
                    --device "cuda:${gpu}" \
                    --batch "$BATCH" \
                    > "$cell_log" 2>&1; then
                nsy="outputs/${cell}/final_adapter/eval_cmi_nsynth/metrics.json"
                mtg="outputs/${cell}/final_adapter/eval_cmi_mtg/metrics.json"
                nsy_acc=$("$PY" -c "import json; m=json.load(open('$nsy')); print(f\"{m['accuracy']:.4f}\")" 2>/dev/null || echo "?")
                mtg_mic=$("$PY" -c "import json; m=json.load(open('$mtg')); print(f\"{m['micro_f1']:.4f}\")" 2>/dev/null || echo "?")
                mtg_mac=$("$PY" -c "import json; m=json.load(open('$mtg')); print(f\"{m['macro_f1']:.4f}\")" 2>/dev/null || echo "?")
                echo "[OK]   $cell  nsynth_acc=$nsy_acc  mtg_micro=$mtg_mic  mtg_macro=$mtg_mac" \
                    | tee -a logs/cmi_eval/_summary.log >> "$lane_log"
            else
                echo "[FAIL] $cell  (see $cell_log)" \
                    | tee -a logs/cmi_eval/_summary.log >> "$lane_log"
            fi
        done
        echo "[lane cuda:${gpu}] done   $(date)" >> "$lane_log"
    ) &
    PIDS+=($!)
done

echo ""
echo "==> spawned ${#PIDS[@]} GPU lanes (PIDs: ${PIDS[*]})"
echo "==> tail -f logs/cmi_eval/_summary.log     # to watch completions"
echo "==> waiting (script will exit when all lanes finish)..."
wait
echo ""
echo "==> all lanes done. summary:"
cat logs/cmi_eval/_summary.log
