#!/usr/bin/env bash
# Follow-up queue (after scripts/night.sh): clean steady-state evaluation from
# incoherent starts with i.i.d. Lorentzian frequencies (H2 theory exact there,
# see scripts/noise_check.py), at beta = 0, pi/2, pi/4, 3pi/4: trained networks,
# fixed baselines and the H2-optimal linear controllers of every family.
#
#   PY=/path/to/python nohup setsid bash scripts/night2.sh > logs/night2.log 2>&1 &
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
log() { echo "[$(date +%T)] $*"; }

until grep -q "night queue done" logs/night.log 2>/dev/null; do sleep 60; done
log "night.sh done"

ss_eval() {  # $1 = beta (units of pi), rest = extra args
  local beta=$1 out=runs/ss_rf_beta$1.json; shift
  if [ ! -s "$out" ]; then
    log "steady-state eval beta=$beta -> $out"
    $PY scripts/eval_long.py --incoherent --random-freq --T 600 --t-skip 100 --n-states 64 \
        --beta "$beta" --linear-json runs/h2_beta.json "$@" \
        > "$out.tmp" 2> "logs/ss_rf_beta$beta.log" && mv "$out.tmp" "$out"
    log "done beta=$beta"
  fi
}
ss_eval 0 --neural runs/kur_n2000 runs/ss_lam0.03 runs/ss_lam0.1 runs/ss_lam0.3 runs/ss_lam1.0 \
    --proportional 1 2 3 4 6 --pyragas 1.5:3.14159 1.75:1.5708 1.0:9.42478
ss_eval 0.5 --neural runs/kur_n2000_beta0.5 runs/kur_n2000 --pyragas 1.5:3.14159 1.75:1.5708
ss_eval 0.75 --neural runs/kur_n2000
ss_eval 0.25 --neural runs/kur_n2000
log "night2 queue done"
