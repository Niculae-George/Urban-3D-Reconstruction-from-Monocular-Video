#!/bin/sh
set -eu

app_source=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project=$(CDPATH= cd -- "$app_source/../.." && pwd)
output="$project/outputs/desktop"
build="$output/target"
bundle="$output/DA3.app"

cargo build --locked --manifest-path "$app_source/Cargo.toml" --target-dir "$build"
mkdir -p "$bundle/Contents/MacOS"
install -m 755 "$build/debug/da3-desktop" "$bundle/Contents/MacOS/da3-desktop"
cat > "$bundle/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDisplayName</key>
    <string>DA3</string>
    <key>CFBundleName</key>
    <string>DA3</string>
    <key>CFBundleIdentifier</key>
    <string>org.licenta.da3-desktop</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>da3-desktop</string>
    <key>CFBundleVersion</key>
    <string>1</string>
</dict>
</plist>
PLIST
codesign --force --sign - "$bundle"
printf '%s\n' "$bundle"
