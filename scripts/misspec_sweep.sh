#!/usr/bin/env bash
# Model-uncertainty test: the true plant differs from the nominal model (w0 = 1, Delta = 0.05,
# K = 0.2, Lorentzian g) that the designed controllers assume and the networks were trained on.
# One parameter at a time, beta = 0, N = 2000 Kuramoto, 32 sync starts, T = 300.
# Controllers: CE (nominal model, beta unknown), CE oracle (nominal model, beta known),
# CE matched (true model, beta unknown), transient-trained network, H2-optimal 4-delay linear.
#
#   bash scripts/misspec_sweep.sh            # 4 parallel jobs; finished conditions are skipped
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
mkdir -p runs/misspec logs
run() {  # $1 = tag, rest = plant args
  local tag=$1; shift
  local out=runs/misspec/$tag.json
  [ -s "$out" ] && return 0
  OMP_NUM_THREADS=1 $PY scripts/eval_transient.py --beta 0 --ce --ce-q 1 --ce-matched \
      --stat runs/trans_s1_beta0 --h2-json runs/h2_beta.json --h2-kinds linear4 "$@" \
      --out "$out.tmp" 2> "logs/misspec_$tag.log" && mv "$out.tmp" "$out"
}
export -f run; export PY
cat <<LIST | xargs -P ${JOBS:-4} -L 1 bash -c 'run "$@"' _
nominal
w0_0.8 --w0 0.8
w0_0.9 --w0 0.9
w0_1.1 --w0 1.1
w0_1.25 --w0 1.25
Delta_0.035 --Delta 0.035
Delta_0.065 --Delta 0.065
K_0.16 --K 0.16
K_0.25 --K 0.25
gauss --freq gaussian
LIST
echo "misspec sweep done"
