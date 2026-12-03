#!/bin/bash
# Cada prueba en su propio proceso: un cuelgue o un fallo de GPU no contamina a las demás.
# SUITES=tests,micro,compile ./run_isolated.sh [opciones de MetalTest]
set -u
cd "$(dirname "$0")"
[[ -x build/MetalTest ]] || ./build.sh --cli-only || exit 2
suites=${SUITES:-tests}
stamp=$(date +%Y%m%d-%H%M%S)
folder="$PWD/results/isolated-$stamp"
mkdir -p "$folder"
failed=0
while IFS=$'\t' read -r suite t; do
  [[ ",$suites," == *",$suite,"* ]] || continue
  echo "=== $t ==="
  ./build/MetalTest --libs "$PWD/build" --output "$folder/$t.json" --suites "$suite" --only "$t" --driver-log "$@" >"$folder/$t.log" 2>&1
  rc=$?
  tail -n 3 "$folder/$t.log"
  printf '%s %s\n' "$t" "$rc" >>"$folder/exit-status.txt"
  [[ $rc == 0 ]] || failed=1
done < <(./build/MetalTest --list-tests)
python3 compare.py --summary "$folder"/*.json >"$folder/summary.txt" 2>&1 || true
printf 'Informes: %s\n' "$folder"
exit "$failed"
