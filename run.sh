#!/bin/bash
# Una ejecución completa con el log del driver; el informe queda en results/<fecha>.json (+ .log, .png, .driver.log)
set -euo pipefail
cd "$(dirname "$0")"
[[ -x build/MetalTest ]] || ./build.sh --cli-only
mkdir -p results
stamp=$(date +%Y%m%d-%H%M%S)
./build/MetalTest --libs "$PWD/build" --output "$PWD/results/$stamp.json" --driver-log "$@" 2>&1 | tee "results/$stamp.log"
exit "${PIPESTATUS[0]}"
