#!/usr/bin/env bash
# Steady-state lambda sweep for the N = 2000 Kuramoto population (resumable).
#
#   PY=/path/to/python nohup setsid bash scripts/ss_sweep.sh > logs/ss_sweep.log 2>&1 &
#
# 1. bank of desynchronized states (Pyragas k=1.5, tau=T0/2 run for 200 from the
#    run kur_n2000's synchronized bank)
# 2. fine Pyragas (k, tau) grid on the original synchronized evaluation states
# 3. for each lambda: train from the Pyragas initialization on the steady-state
#    objective (T=60 from desync states, t_skip=10), in chunks of <= 25 min with
#    --resume, then score with eval_compare.py on the original sync states.
# Re-running skips finished steps. (tbptt 500 segfaults in HIP graph capture/replay
# on ROCm 6.4 / RX 7800 XT; 250 works.)
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
BANK=${BANK:-data/full/bank_kuramoto_n2000_desync.pt}
LAMS=${LAMS:-"0.03 0.1 0.3 1.0"}
ITERS=${ITERS:-500}
BATCH=${BATCH:-64}
PAR=${PAR:-2}
mkdir -p logs
echo "[$(date +%T)] sweep start: lams=$LAMS iters=$ITERS par=$PAR"

[ -f "$BANK" ] || $PY scripts/make_desync_bank.py --like runs/kur_n2000 --k 1.5 --tau-periods 0.5 \
    --T-run 200 --out "$BANK" > logs/ss_bank.log 2>&1 || { echo "bank failed"; exit 1; }
echo "[$(date +%T)] bank ready"

G=runs/kur_n2000/pyragas_grid.json
if [ ! -s "$G" ]; then
  $PY scripts/eval_compare.py runs/kur_n2000 --no-neural \
      --gains 0.5 0.75 1 1.25 1.5 1.75 2 2.5 3 \
      --taus 1.885 2.513 2.827 3.142 3.456 3.770 4.398 \
      > "$G.tmp" 2> logs/ss_pyragas_grid.log && mv "$G.tmp" "$G"
  echo "[$(date +%T)] pyragas grid done"
fi

train_one() {
  local lam=$1 out=runs/ss_lam$1 tries=0
  while [ ! -f "$out/DONE" ] && [ $tries -lt 20 ]; do
    tries=$((tries + 1))
    $PY scripts/train.py --system kuramoto --bank "$BANK" --N 2000 --batch "$BATCH" --iters "$ITERS" \
        --T 60 --t-skip 10 --tbptt 250 --lam "$lam" --lr 1e-3 --lr-tau 3e-3 \
        --device cuda --graph --log-every 5 --eval-T 400 --init-pyragas 1.5 0.5 \
        --resume --max-minutes 25 --out "$out" >> "logs/ss_lam$lam.log" 2>&1 || sleep 10
    $PY -c "import torch,sys; s=torch.load('$out/ckpt.pt',weights_only=False); sys.exit(s['it']<$ITERS)" \
        2>/dev/null && touch "$out/DONE"
  done
  if [ -f "$out/DONE" ] && [ ! -s "$out/compare.json" ]; then
    $PY scripts/eval_compare.py "$out" --bank-run runs/kur_n2000 --no-pyragas \
        > "$out/compare.json.tmp" 2>> "logs/ss_lam$lam.log" && mv "$out/compare.json.tmp" "$out/compare.json"
  fi
  echo "[$(date +%T)] lam=$lam finished (tries=$tries, done=$([ -f "$out/DONE" ] && echo y || echo n))"
}

n=0
for lam in $LAMS; do
  train_one "$lam" &
  n=$((n + 1))
  if [ $((n % PAR)) -eq 0 ]; then wait; fi
done
wait
echo "[$(date +%T)] sweep done"
