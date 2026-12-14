#!/usr/bin/env bash
# Overnight queue (resumable; finished steps are skipped on re-run):
#  1. wait for scripts/ss_sweep.sh and for runs/h2_beta.json (H2 optima, made elsewhere)
#  2. long-horizon evaluation at beta = 0 of all trained networks, proportional,
#     fixed Pyragas points and the H2-optimal linear controllers
#  3. train a network at actuation phase beta = pi/2 (same objective as kur_n2000)
#  4. long-horizon evaluation at beta = pi/2
#
#   PY=/path/to/python nohup setsid bash scripts/night.sh > logs/night.log 2>&1 &
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
log() { echo "[$(date +%T)] $*"; }

until grep -q "sweep done" logs/ss_sweep.log 2>/dev/null; do sleep 60; done
log "lambda sweep done"
until [ -s runs/h2_beta.json ]; do sleep 60; done
log "h2_beta.json present"

long_eval() {  # $1 = beta (units of pi), $2 = output, rest = extra args
  local beta=$1 out=$2; shift 2
  if [ ! -s "$out" ]; then
    log "eval_long beta=$beta -> $out"
    $PY scripts/eval_long.py --beta "$beta" --linear-json runs/h2_beta.json "$@" \
        > "$out.tmp" 2> "logs/$(basename "$out" .json).log" && mv "$out.tmp" "$out"
    log "eval_long beta=$beta done (exit $?)"
  fi
}

long_eval 0 runs/eval_long_beta0.json \
    --neural runs/kur_n2000 runs/ss_lam0.03 runs/ss_lam0.1 runs/ss_lam0.3 runs/ss_lam1.0 \
    --proportional 1 2 3 4 6 --pyragas 1.5:3.14159 1.75:1.5708 1.0:9.42478

OUT=runs/kur_n2000_beta0.5
tries=0
while [ ! -f "$OUT/DONE" ] && [ $tries -lt 20 ]; do
  tries=$((tries + 1))
  $PY scripts/train.py --system kuramoto --N 2000 --bank-size 256 --batch 32 --iters 600 \
      --T 100 --tbptt 250 --lam 0.1 --lr 3e-3 --lr-tau 1e-2 --m 4 --hidden 64 64 --u-max 2 \
      --device cuda --graph --log-every 5 --eval-T 400 --beta 0.5 \
      --resume --max-minutes 25 --out "$OUT" >> logs/train_kur_n2000_beta0.5.log 2>&1 || sleep 10
  $PY -c "import torch,sys; s=torch.load('$OUT/ckpt.pt',weights_only=False); sys.exit(s['it']<600)" \
      2>/dev/null && touch "$OUT/DONE"
done
log "beta=0.5 training finished (tries=$tries)"

long_eval 0.5 runs/eval_long_beta0.5.json --neural "$OUT" --pyragas 1.5:3.14159 1.75:1.5708
log "night queue done"
