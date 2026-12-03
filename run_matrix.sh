#!/bin/bash
# Comparación A/B honesta: ejecuciones alternadas (A, B, A, B...) con pausa entre ellas, y compare.py con intervalos.
# Por defecto A = --air-nir off (SPIR-V) y B = --air-nir on. Se puede cambiar con A="..." B="...":
#   ./run_matrix.sh -n 4 -c 30 -- --suites micro,scene --seconds 15
#   A="--driver-env NVMTL_FETCH_DIRECT=0" B="" ./run_matrix.sh -n 3
set -u
cd "$(dirname "$0")"
n=3; cool=20
while getopts "n:c:" o; do case $o in n) n=$OPTARG ;; c) cool=$OPTARG ;; *) exit 2 ;; esac; done
shift $((OPTIND - 1)); [[ ${1:-} == -- ]] && shift
A=${A---air-nir off}
B=${B---air-nir on}
[[ -x build/MetalTest ]] || ./build.sh --cli-only || exit 2
stamp=$(date +%Y%m%d-%H%M%S)
folder="$PWD/results/matrix-$stamp"
mkdir -p "$folder"
printf 'A: %s\nB: %s\nrepeticiones: %s, pausa: %s s\nopciones: %s\n' "$A" "$B" "$n" "$cool" "$*" >"$folder/matrix.txt"
for ((i = 1; i <= n; i++)); do
  for g in A B; do
    if [[ $g == A ]]; then extra=$A; else extra=$B; fi
    echo "=== $g $i/$n: $extra ==="
    # shellcheck disable=SC2086
    ./build/MetalTest --libs "$PWD/build" --output "$folder/$g-$i.json" --driver-log $extra "$@" >"$folder/$g-$i.log" 2>&1
    tail -n 2 "$folder/$g-$i.log"
    ((i == n)) && [[ $g == B ]] || sleep "$cool"
  done
done
python3 compare.py --group A "$folder"/A-*.json --group B "$folder"/B-*.json --markdown "$folder/compare.md" | tee "$folder/compare.txt"
printf 'Resultados: %s\n' "$folder"
