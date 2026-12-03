#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="$PWD/build/MetalTest.app"
if [[ ! -x "$app/Contents/MacOS/MetalTestGUI" ]]; then
  bash ./build.sh
fi
open "$app"
