#!/usr/bin/env bash
# Model-uncertainty test, part 2: designed adaptive controllers only, at an on-grid (beta = 0) and an
# off-grid (beta = 0.1 pi) actuation phase. Controllers: CE oracle (nominal model, beta known),
# CE M64 (nominal model, beta bank), CE joint M64 x 13 (bank over beta and w0 in [0.7, 1.3]),
# CE matched M64 (true model, beta bank).
#
#   bash scripts/misspec_sweep2.sh            # 4 parallel jobs; finished runs are skipped
set -u
PY=${PY:-python}
cd "$(dirname "$0")/.."
mkdir -p runs/misspec2 logs
run() {  # $1 = beta, $2 = tag, rest = plant args
  local b=$1 tag=$2; shift 2
  local out=runs/misspec2/${tag}_b$b.json
  [ -s "$out" ] && return 0
  OMP_NUM_THREADS=1 $PY scripts/eval_transient.py --beta "$b" --ce --ce-q 1 --ce-M 64 --ce-matched \
      --ce-joint 0.7 1.3 13 "$@" --out "$out.tmp" 2> "logs/misspec2_${tag}_b$b.log" && mv "$out.tmp" "$out"
}
export -f run; export PY
for b in 0 0.1; do
  cat <<LIST
$b nominal
$b w0_0.8 --w0 0.8
$b w0_0.9 --w0 0.9
$b w0_1.1 --w0 1.1
$b w0_1.25 --w0 1.25
$b Delta_0.035 --Delta 0.035
$b Delta_0.065 --Delta 0.065
$b K_0.16 --K 0.16
$b K_0.25 --K 0.25
$b gauss --freq gaussian
LIST
done | xargs -P ${JOBS:-4} -L 1 bash -c 'run "$@"' _
echo "misspec2 sweep done"
