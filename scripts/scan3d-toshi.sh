#!/usr/bin/env bash
set -euo pipefail

TS_URL="http://100.69.155.110:8100"
LAN_URL="http://192.168.1.100:8100"
PAGES_URL="https://meucak.github.io/scan3d/"

TARGET_URL="$PAGES_URL"
if curl -sf --max-time 1.5 "$TS_URL/api/health" >/dev/null 2>&1; then
  TARGET_URL="$TS_URL"
elif curl -sf --max-time 1.5 "$LAN_URL/api/health" >/dev/null 2>&1; then
  TARGET_URL="$LAN_URL"
fi

echo "Scan3D açılıyor: $TARGET_URL"
for browser in chromium chromium-browser google-chrome brave-browser firefox xdg-open; do
  if command -v "$browser" >/dev/null 2>&1; then
    if [ "$browser" = "firefox" ] || [ "$browser" = "xdg-open" ]; then
      nohup "$browser" "$TARGET_URL" >/dev/null 2>&1 </dev/null &
    else
      nohup "$browser" --app="$TARGET_URL" >/dev/null 2>&1 </dev/null &
    fi
    exit 0
  fi
done
