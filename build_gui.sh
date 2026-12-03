#!/bin/bash
# Package the native SwiftUI desktop and the exact CLI worker / metallibs.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -s) != Darwin ]]; then echo 'Se requiere macOS con Xcode y Metal Toolchain.' >&2; exit 2; fi
if [[ ${1:-} != --reuse-engine ]]; then ./build.sh --cli-only; fi
[[ -x build/MetalTest ]] || { echo 'Falta el motor. Ejecuta ./build.sh primero.' >&2; exit 2; }
app="$PWD/build/MetalTest.app"
staging="$PWD/build/.MetalTest staging.app"
rm -rf "$staging"
mkdir -p "$staging/Contents/MacOS" "$staging/Contents/Resources"
cat > "$staging/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>MetalTest</string>
<key>CFBundleDisplayName</key><string>MetalTest</string>
<key>CFBundleIdentifier</key><string>org.metaltest.benchmark</string>
<key>CFBundleExecutable</key><string>MetalTestGUI</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.3</string>
<key>CFBundleVersion</key><string>3</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PLIST
arch=$(uname -m)
sdk=$(xcrun --sdk macosx --show-sdk-path)
xcrun --sdk macosx swiftc -swift-version 5 -parse-as-library -O -target "$arch-apple-macosx13.0" -sdk "$sdk" gui/MetalTestApp.swift -o "$staging/Contents/MacOS/MetalTestGUI"
cp build/MetalTest "$staging/Contents/MacOS/MetalTestEngine"
cp build/*.metallib build/shaders.sha256 "$staging/Contents/Resources/"
cp README.md "$staging/Contents/Resources/"
# Sign locally without enabling hardened runtime (the benchmark uses the installed Metal driver).
codesign --force --sign - "$staging/Contents/MacOS/MetalTestEngine"
codesign --force --sign - "$staging"
codesign --verify --strict --deep "$staging"
rm -rf "$app"
mv "$staging" "$app"
printf '\nAplicación creada: %s\nAbrir con: open "%s"\n' "$app" "$app"
