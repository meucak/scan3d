#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/kasa/apps/scan3d"
COMPOSE_FILE="$APP_DIR/docker-compose.yml"
STATUS_JSON="$APP_DIR/data/logs/tunnel-status.json"
LOCAL_URL="http://127.0.0.1:8100"
LAN_URL="http://192.168.1.100:8100"
TS_URL="http://100.69.155.110:8100"
PAGES_URL="https://meucak.github.io/scan3d/"
HEALTH_URL="http://127.0.0.1:8100/api/health"

ensure_running() {
  if curl -sf --max-time 1.5 "$HEALTH_URL" >/dev/null 2>&1; then
    return 0
  fi
  echo "Scan3D konteyneri başlatılıyor..."
  docker compose -f "$COMPOSE_FILE" up -d >/dev/null
  for _ in $(seq 1 25); do
    if curl -sf --max-time 1.5 "$HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Uyarı: Scan3D henüz sağlık kontrolüne yanıt vermedi." >&2
  return 1
}

print_urls() {
  local tunnel=""
  if [ -f "$STATUS_JSON" ]; then
    tunnel="$(python3 -c "import json; d=json.load(open('$STATUS_JSON')); print(d.get('url','') if d.get('ready') else '')" 2>/dev/null || true)"
  fi
  echo "Scan3D Stüdyosu hazır (Cihaz Yetkilendirme Aktif):"
  if [ -n "$tunnel" ]; then
    echo "  Telefon (HTTPS): $tunnel"
  fi
  echo "  Yerel (LAN)    : $LAN_URL"
  echo "  Tailscale      : $TS_URL"
  echo "  7/24 PWA       : $PAGES_URL"
  echo "  Yeni Anahtar   : scan3d key [etiket]"
}

case "${1:-open}" in
  key)
    shift
    ensure_running
    REUSABLE=""
    LABEL=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --reusable|-r) REUSABLE="--reusable" ;;
        new) ;;
        *) LABEL="${LABEL:+${LABEL} }$1" ;;
      esac
      shift
    done
    # shellcheck disable=SC2086
    docker exec scan3d /opt/venv/bin/python -m backend.auth create-key ${REUSABLE} --label "${LABEL:-Cihaz}"
    ;;
  keys)
    ensure_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth list-keys
    ;;
  devices)
    ensure_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth list-devices
    ;;
  revoke)
    shift
    if [ $# -lt 1 ]; then
      echo "Kullanım: scan3d revoke <dev_...|key_...|all>" >&2
      exit 1
    fi
    ensure_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth revoke "$1"
    ;;
  status|url|urls)
    ensure_running
    print_urls
    ;;
  restart)
    docker compose -f "$COMPOSE_FILE" restart
    ensure_running
    print_urls
    ;;
  logs)
    docker compose -f "$COMPOSE_FILE" logs -f --tail=80
    ;;
  stop)
    docker compose -f "$COMPOSE_FILE" stop
    ;;
  *)
    ensure_running
    print_urls
    if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
      for browser in chromium chromium-browser google-chrome brave-browser firefox xdg-open; do
        if command -v "$browser" >/dev/null 2>&1; then
          nohup "$browser" "$LOCAL_URL" >/dev/null 2>&1 </dev/null &
          exit 0
        fi
      done
    elif ssh -o ConnectTimeout=2 -o BatchMode=yes toshi@100.79.246.19 "true" 2>/dev/null; then
      ssh -o ConnectTimeout=3 toshi@100.79.246.19 "DISPLAY=:0 nohup xdg-open '$TS_URL' >/dev/null 2>&1 </dev/null &" 2>/dev/null || true
    fi
    ;;
esac
