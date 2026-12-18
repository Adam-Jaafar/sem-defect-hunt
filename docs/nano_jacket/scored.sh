#!/bin/bash
# 2026-12-17: launcher for ONE scored hunt. Run only after the user's message says "批准开始 <hunt id>".
# usage: scored.sh <env file name in ~/nano_jacket, e.g. .env.candA> <hunt id> [--resume]
# Same environment as the practice lanes (full_round.sh): venv, PYTHONPATH, CPU only, the named operator's key file,
# no size probe, quiet window 30 s. The env file must exist: without NJ_ENV_FILE the client would silently use
# ~/nano_jacket/.env (another operator).
set -u
env_name=${1:?env file name}; cid=${2:?hunt id}; extra=${3:-}
case "$cid" in hunt-*) ;; *) echo "refused: $cid is not a scored hunt id"; exit 3;; esac
case "$env_name" in .env.candA|.env.candB|.env.bak_mengkun) ;; *) echo "refused: $env_name is not ours to use (.env is Olivia, the team runs her exam with it)"; exit 3;; esac
case "$extra" in ""|--resume) ;; *) echo "refused: unknown option $extra"; exit 3;; esac
envf=~/nano_jacket/$env_name
[ -f "$envf" ] || { echo "refused: $envf does not exist"; exit 3; }
cd ~/nano_jacket/sem-defect-hunt || exit 3
if [ -n "${NJ_LIVE_PARAMS:-}" ]; then [ -f "$NJ_LIVE_PARAMS" ] || { echo "refused: $NJ_LIVE_PARAMS does not exist"; exit 3; }; export NJ_LIVE_PARAMS; fi
source ../.venv/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD NJ_ENV_FILE=$envf NJ_APPROVED=$cid
unset NJ_SIZE_PROBE
log=~/nano_jacket/logs/scored_${cid}_$(date +%H%M).log
echo "$(date +%H:%M:%S) scored $cid operator $env_name ${extra:-start} (commit $(git rev-parse --short HEAD), params ${NJ_LIVE_PARAMS:-lab/data/live_params.json})" | tee "$log"
python -m lab.live.score_run --challenge "$cid" --approved "$cid" --quiet-s 30 $extra 2>&1 | tee -a "$log"
echo "$(date +%H:%M:%S) exit ${PIPESTATUS[0]}" | tee -a "$log"
