#!/bin/bash
# MetalTest 0.3: compila cada .metal por separado (un error de shader solo tumba sus pruebas) y la app.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -s) != Darwin ]]; then echo 'Hace falta macOS con la cadena de Metal de Xcode' >&2; exit 2; fi
mkdir -p build
xcrun --find metal >/dev/null || { echo 'Instala Xcode y ejecuta: xcodebuild -downloadComponent MetalToolchain' >&2; exit 2; }
failed=()
# extra_dylib: una biblioteca dinámica de Metal; extra.metal la enlaza (extra_dynamic_library)
echo "Shader dylib extra_dylib (macos-metal2.4, -dynamiclib)"
rm -f build/libextra_dylib.metallib
xcrun -sdk macosx metal -std=macos-metal2.4 -fno-fast-math -dynamiclib -install_name @executable_path/libextra_dylib.metallib \
  shaders/dylib/extra_dylib.metal -o build/libextra_dylib.metallib >build/extra_dylib.log 2>&1 || { cat build/extra_dylib.log >&2; failed+=(extra_dylib); }
for f in shaders/*.metal; do
  name=$(basename "$f" .metal)
  rm -f "build/$name.air" "build/$name.metallib"
  std=macos-metal2.4
  [[ $name == mesh ]] && std=metal3.0
  echo "Shader $name ($std)"
  if [[ $name == extra ]]; then
    # enlazada contra la biblioteca dinámica: un solo paso (air-lld resuelve extraScale en libextra_dylib.metallib)
    if xcrun -sdk macosx metal -std="$std" -fno-fast-math "$f" -L build -lextra_dylib -o "build/$name.metallib" >"build/$name.log" 2>&1; then :; else
      cat "build/$name.log" >&2; echo "  FALLÓ $name: sus pruebas saldrán como FAIL (Missing library)" >&2; failed+=("$name"); fi
    continue
  fi
  if xcrun -sdk macosx metal -std="$std" -fno-fast-math -c "$f" -o "build/$name.air" >"build/$name.log" 2>&1 &&
     xcrun -sdk macosx metallib "build/$name.air" -o "build/$name.metallib" >>"build/$name.log" 2>&1; then :; else
    cat "build/$name.log" >&2
    echo "  FALLÓ $name: sus pruebas saldrán como FAIL (Missing library)" >&2
    failed+=("$name")
    [[ $name == scene || $name == core ]] && exit 1
  fi
done
echo "App"
xcrun -sdk macosx clang++ -std=c++17 -O2 -fobjc-arc -mmacosx-version-min=13.0 -Wall -Wno-unused-function -Wno-deprecated-declarations \
  src/main.mm -framework Foundation -framework AppKit -framework IOKit -framework Metal -framework MetalFX \
  -framework MetalPerformanceShaders -framework QuartzCore -o build/MetalTest
shasum -a 256 build/*.metallib build/*.air build/MetalTest > build/shaders.sha256
if ((${#failed[@]})); then printf '\nCompilado, pero fallaron estos shaders: %s\n' "${failed[*]}"; else printf '\nCompilado. ./run.sh  (o ./run.sh --help)\n'; fi

if [[ ${1:-} != --cli-only ]]; then
  ./build_gui.sh --reuse-engine
fi
