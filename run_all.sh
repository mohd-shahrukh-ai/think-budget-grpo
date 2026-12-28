#!/usr/bin/env bash
# run_all.sh — one command per job of the "Think Fast, Think Slow" project.
#
# Usage:   GPU=<id> [VLLM=1] bash run_all.sh <job> [arg]
# Jobs:
#   test       unit tests for common.py
#   smoke      train preset smoke (λ 0.5) + eval on 20 questions, budgets 50,100
#   baseline   eval the base model                          -> results/base
#   lam0       train lite λ=0   (control) then eval          -> runs/lam0, results/lam0
#   lamA       train lite λ=0.5 then eval                    -> runs/lamA, results/lamA
#   lamB       train lite λ=1.0 then eval                    -> runs/lamB, results/lamB
#              (NOT run: cancelled — with a ceiling, higher λ only shortens uniformly)
#   lamA_exact train lite λ=0.5, --mode exact (budget as a TARGET) then eval
#                                                             -> runs/lamA_exact, results/lamA_exact
#   lamA_exact_nocap  as lamA_exact but WITHOUT the penalty cap (--penalty_cap 0): ablation testing
#              whether the capped penalty (= 1.0 for every answer >= 2B) removes the signal at tight budgets
#   base15     eval the 1.5B base model (Qwen2.5-1.5B-Instruct)   -> results/base15
#   q15_exact_nocap  capacity test: lamA_exact_nocap settings on the 1.5B model
#              (PD15 x ACC15 completions per step, default 16 x 2 as lite) -> runs/q15_exact_nocap, results/q15_exact_nocap
#   q15_lam0   1.5B lambda=0 control (as q15_exact_nocap but --lam 0)  -> runs/q15_lam0, results/q15_lam0
#   full L     train full preset with λ=L then eval          -> runs/full_lamL, results/full_lamL
#   plots      figures + results/analysis/* + figures/examples.md for base,lam0,lamA,lamA_exact
#              (+ lamA_exact_nocap, lamB, results/full_lam* if present; + base15, q15_lam0, q15_exact_nocap
#              in figure 8 / results_table.md / the analyses if present)
#
# Env vars:
#   GPU   physical GPU id, exported as CUDA_VISIBLE_DEVICES (default 0)
#   VLLM  1 = vLLM colocate generation in training and vLLM for eval;
#         otherwise eval uses --engine auto (vLLM if installed, else HF) and training uses HF.
#   EVAL_BS  HF eval batch size (default 128)
#   PY    python executable (default: python of ./.venv if present)
#
# Long jobs: run in the background so they survive a disconnect, e.g.
#   GPU=0 nohup bash run_all.sh lamA > logs/lamA.log 2>&1 &
# Training/eval jobs restart safely: training is called with --resume.

set -euo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-0}"
VLLM="${VLLM:-0}"
EVAL_BS="${EVAL_BS:-128}"   # HF eval batch size; the same for every run so results stay comparable
MODEL15="Qwen/Qwen2.5-1.5B-Instruct"   # capacity test (base15, q15_exact_nocap)
# PCI_BUS_ID ordering makes GPU=<id> mean the same physical card as nvidia-smi's index.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [[ -z "${VIRTUAL_ENV:-}" && -f .venv/bin/activate ]]; then
  set +u; source .venv/bin/activate; set -u
fi
PY="${PY:-python}"

mkdir -p logs runs results figures

TRAIN_EXTRA=()
EVAL_ENGINE="auto"
if [[ "$VLLM" == "1" ]]; then
  TRAIN_EXTRA+=(--use_vllm)
  EVAL_ENGINE="vllm"
fi

log() { echo "[$(date '+%F %T')] $*"; }

# train <name> <train_grpo.py args...>   (output appended to logs/<name>_train.log)
train() {
  local name="$1"; shift
  log "TRAIN $name (GPU=$GPU VLLM=$VLLM): $*"
  "$PY" train_grpo.py --name "$name" "$@" ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"} 2>&1 \
    | tee -a "logs/${name}_train.log"
  log "TRAIN $name finished"
}

# evaluate <name> <eval_budget.py args...>   (output appended to logs/<name>_eval.log)
evaluate() {
  local name="$1"; shift
  log "EVAL $name (engine=$EVAL_ENGINE): $*"
  "$PY" eval_budget.py --name "$name" --engine "$EVAL_ENGINE" --batch_size "$EVAL_BS" "$@" 2>&1 \
    | tee -a "logs/${name}_eval.log"
  log "EVAL $name finished"
}

# train + eval one lite run
lite_run() {
  local name="$1" lam="$2"; shift 2
  train "$name" --preset lite --lam "$lam" --resume "$@"
  evaluate "$name" --adapter "runs/$name/final"
}

JOB="${1:-}"
case "$JOB" in
  test)
    "$PY" tests/test_common.py
    ;;

  smoke)
    # The smoke run is disposable: always start it from scratch.
    rm -rf runs/smoke results/smoke
    rm -f logs/smoke_train.log logs/smoke_eval.log
    train smoke --preset smoke --lam 0.5
    evaluate smoke --adapter runs/smoke/final --n 20 --budgets 50,100
    for f in runs/smoke/final/adapter_config.json runs/smoke/train_log.jsonl results/smoke/summary.csv; do
      if [[ ! -f "$f" ]]; then echo "SMOKE TEST FAILED: missing $f"; exit 1; fi
    done
    echo "SMOKE TEST PASSED"
    ;;

  baseline)
    evaluate base
    ;;

  lam0) lite_run lam0 0 ;;
  lamA) lite_run lamA 0.5 ;;
  lamB) lite_run lamB 1.0 ;;
  lamA_exact) lite_run lamA_exact 0.5 --mode exact ;;
  lamA_exact_nocap) lite_run lamA_exact_nocap 0.5 --mode exact --penalty_cap 0 ;;

  base15)
    evaluate base15 --model "$MODEL15"
    ;;
  q15_exact_nocap)
    # same settings as lamA_exact_nocap; only the model changes. PD15/ACC15 override the batch split
    # (product must stay 32 = lite's 16 x 2) if the 1.5B model runs out of memory.
    train q15_exact_nocap --preset lite --lam 0.5 --mode exact --penalty_cap 0 --model "$MODEL15" \
      --per_device "${PD15:-16}" --accum "${ACC15:-2}" --resume
    evaluate q15_exact_nocap --model "$MODEL15" --adapter runs/q15_exact_nocap/final
    ;;

  q15_lam0)
    # 1.5B lambda = 0 CONTROL: identical to q15_exact_nocap except --lam 0 (budget in the prompt, never rewarded;
    # --mode/--penalty_cap are then unused but kept identical)
    train q15_lam0 --preset lite --lam 0 --mode exact --penalty_cap 0 --model "$MODEL15" \
      --per_device "${PD15:-16}" --accum "${ACC15:-2}" --resume
    evaluate q15_lam0 --model "$MODEL15" --adapter runs/q15_lam0/final
    ;;

  full)
    L="${2:?usage: bash run_all.sh full <lambda>}"
    name="full_lam${L}"
    train "$name" --preset full --lam "$L" --resume
    evaluate "$name" --adapter "runs/$name/final"
    ;;

  plots)
    runs="base,lam0,lamA,lamA_exact"
    for d in results/lamA_exact_nocap/ results/lamB/ results/full_lam*/; do
      if [[ -d "$d" ]]; then runs+=",$(basename "$d")"; fi
    done
    # Model-size runs (1.5B): only in figure 8, results_table.md and the analyses (Figs. 1-7 stay 0.5B).
    size_runs=""
    all_runs="$runs"
    if [[ -d results/base15 && -d results/q15_exact_nocap && -d results/q15_lam0 ]]; then
      size_runs="base,lam0,lamA_exact_nocap,base15,q15_lam0,q15_exact_nocap"   # with the λ=0 controls
      all_runs+=",base15,q15_lam0,q15_exact_nocap"
    elif [[ -d results/base15 && -d results/q15_exact_nocap ]]; then
      size_runs="base,lamA_exact_nocap,base15,q15_exact_nocap"
      all_runs+=",base15,q15_exact_nocap"
    fi
    log "PLOTS for $runs (model size: ${size_runs:-none})"
    "$PY" plot_results.py --runs "$runs" --size_runs "$size_runs" 2>&1 | tee -a logs/plots.log
    log "Analyses for $all_runs (results/analysis/)"
    "$PY" analyze_sensitivity.py --runs "$all_runs" --ref lam0 \
      --pairs q15_exact_nocap:lamA_exact_nocap,base15:base,q15_exact_nocap:base15,q15_exact_nocap:q15_lam0,q15_lam0:base15,q15_lam0:lam0 \
      2>&1 | tee -a logs/plots.log                                                        # RQ4 slopes, clipping, saturation
    "$PY" analyze_accuracy.py --runs "$all_runs" \
      --pairs q15_exact_nocap:bud:base15:nob,q15_exact_nocap:bud:base15:bud,q15_exact_nocap:bud:lamA_exact_nocap:bud,base15:nob:base:nob,base15:bud:base:bud,q15_exact_nocap:bud:q15_lam0:bud,q15_exact_nocap:nob:q15_lam0:nob,q15_lam0:bud:base15:nob,q15_lam0:bud:base15:bud \
      2>&1 | tee -a logs/plots.log                                                        # accuracy CIs
    "$PY" analyze_difficulty.py --runs "$all_runs" 2>&1 | tee -a logs/plots.log           # RQ5
    "$PY" analyze_leakage.py --runs "$all_runs" 2>&1 | tee -a logs/plots.log              # budget leakage
    "$PY" make_examples.py --run lamA 2>&1 | tee -a logs/plots.log                        # figures/examples.md
    ;;

  *)
    sed -n '2,35p' "$0"
    exit 1
    ;;
esac
