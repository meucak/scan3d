#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/home/kasa/apps/scan3d"
COMPOSE_FILE="$APP_DIR/docker-compose.yml"
STATUS_JSON="$APP_DIR/data/logs/tunnel-status.json"
LOCAL_URL="http://127.0.0.1:8100"
LAN_URL="http://192.168.1.100:8100"
TS_URL="http://100.69.155.110:8100"
PAGES_URL="https://meucak.github.io/scan3d/"
GATE_HEALTH_URL="http://127.0.0.1:8100/_gate/health"
WAKE_URL="http://127.0.0.1:8100/api/health?wake=1"

ensure_gate_running() {
  if ! docker inspect scan3d >/dev/null 2>&1; then
    docker compose -f "$COMPOSE_FILE" --profile worker create scan3d >/dev/null
  fi
  if curl -sf --max-time 1.5 "$GATE_HEALTH_URL" >/dev/null 2>&1; then
    return 0
  fi
  echo "Scan3D uyandırma kapısı (on-demand gate) başlatılıyor..."
  docker compose -f "$COMPOSE_FILE" up -d scan3d-gate scan3d-tunnel >/dev/null
  for _ in $(seq 1 15); do
    if curl -sf --max-time 1.5 "$GATE_HEALTH_URL" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Uyarı: Scan3D kapısı henüz yanıt vermedi." >&2
  return 1
}

ensure_backend_running() {
  ensure_gate_running
  if [ "$(docker inspect -f '{{.State.Running}}' scan3d 2>/dev/null || echo false)" = "true" ]; then
    return 0
  fi
  echo "Scan3D motoru talep üzerine uyandırılıyor..."
  if curl -sf --max-time 30 "$WAKE_URL" >/dev/null 2>&1; then
    return 0
  fi
  docker compose -f "$COMPOSE_FILE" --profile worker up -d scan3d >/dev/null
  for _ in $(seq 1 25); do
    if [ "$(docker inspect -f '{{.State.Running}}' scan3d 2>/dev/null || echo false)" = "true" ] && \
       docker exec scan3d curl -sf --max-time 2 http://127.0.0.1:8100/api/health >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Uyarı: Scan3D motoru henüz sağlık kontrolüne yanıt vermedi." >&2
  return 1
}

print_urls() {
  local tunnel=""
  if [ -f "$STATUS_JSON" ]; then
    tunnel="$(python3 -c "import json; d=json.load(open('$STATUS_JSON')); print(d.get('url','') if d.get('ready') else '')" 2>/dev/null || true)"
  fi
  local backend_state="UYKUDA (0 MB RAM — istek gelince otomatik açılır)"
  if [ "$(docker inspect -f '{{.State.Running}}' scan3d 2>/dev/null || echo false)" = "true" ]; then
    backend_state="AKTİF (10 dk boşta kalınca otomatik uykuya geçer)"
  fi
  echo "Scan3D Stüdyosu hazır (On-Demand + Cihaz Yetkilendirme Aktif):"
  echo "  Motor Durumu   : $backend_state"
  if [ -n "$tunnel" ]; then
    echo "  Telefon (HTTPS): $tunnel"
  fi
  echo "  Yerel (LAN)    : $LAN_URL"
  echo "  Tailscale      : $TS_URL"
  echo "  7/24 PWA       : $PAGES_URL"
  echo "  Yeni Anahtar   : scan3d key [etiket]"
  echo "  Hemen Uyut     : scan3d sleep"
}

case "${1:-open}" in
  key)
    shift
    ensure_backend_running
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
    ensure_backend_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth list-keys
    ;;
  devices)
    ensure_backend_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth list-devices
    ;;
  revoke)
    shift
    if [ $# -lt 1 ]; then
      echo "Kullanım: scan3d revoke <dev_...|key_...|all>" >&2
      exit 1
    fi
    ensure_backend_running
    docker exec scan3d /opt/venv/bin/python -m backend.auth revoke "$1"
    ;;
  status|url|urls)
    ensure_gate_running
    print_urls
    ;;
  wake|start)
    ensure_backend_running
    print_urls
    ;;
  sleep)
    docker stop scan3d >/dev/null 2>&1 || true
    echo "Scan3D motoru uykuya alındı (0 MB RAM). İlk istekte otomatik açılacak."
    ;;
  restart)
    docker compose -f "$COMPOSE_FILE" --profile worker restart
    ensure_gate_running
    print_urls
    ;;
  logs)
    docker compose -f "$COMPOSE_FILE" --profile worker logs -f --tail=80
    ;;
  stop)
    if [ "${2:-}" = "--all" ]; then
      docker compose -f "$COMPOSE_FILE" --profile worker stop
    else
      docker stop scan3d >/dev/null 2>&1 || true
      echo "Scan3D motoru durduruldu (0 MB RAM). Tünel + uyandırma kapısı (~32 MB) aktif; hepsini kapatmak için: scan3d stop --all"
    fi
    ;;
  *)
    ensure_backend_running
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
