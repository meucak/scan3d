#!/bin/sh
set -eu

LOG_FILE="/var/log/cloudflared.log"
LHR_LOG="/var/log/lhr.log"
STATUS_FILE="${TUNNEL_STATUS_PATH:-/var/log/tunnel-status.json}"
TARGET_URL="${TUNNEL_TARGET_URL:-http://scan3d:8100}"
METRICS_ADDR="${TUNNEL_METRICS_ADDR:-0.0.0.0:20241}"
METRICS_LOCAL="127.0.0.1:${METRICS_ADDR##*:}"
TARGET_HOST_PORT="$(printf '%s' "$TARGET_URL" | sed -E 's#^https?://##; s#/.*$##')"

CHILD_PID=""

write_status() {
  provider="$1"
  url="$2"
  ready="$3"
  now="$(date +%s)"
  tmp="${STATUS_FILE}.tmp"
  printf '{"provider":"%s","url":"%s","ready":%s,"updated_at":%s}\n' \
    "$provider" "$url" "$ready" "$now" > "$tmp"
  mv -f "$tmp" "$STATUS_FILE"
}

cleanup() {
  if [ -n "$CHILD_PID" ]; then
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  write_status "none" "" "false" 2>/dev/null || true
  exit 0
}
trap cleanup TERM INT

wait_local_backend() {
  while true; do
    if curl -sf --max-time 3 "${TARGET_URL}/api/health" 2>/dev/null | grep -q '"scan3d"'; then
      return 0
    fi
    sleep 2
  done
}

verify_public_url() {
  pub_url="$1"
  curl -4 -sf --max-time 7 "${pub_url}/api/health" 2>/dev/null | grep -q '"scan3d"'
}

run_cloudflared() {
  : > "$LOG_FILE"
  write_status "cloudflared" "" "false"
  echo "[scan3d-tunnel] Starting primary Cloudflare HTTP/2 quick tunnel..." >&2

  cloudflared tunnel \
    --no-autoupdate \
    --protocol http2 \
    --edge-ip-version 4 \
    --metrics "$METRICS_ADDR" \
    --url "$TARGET_URL" \
    --logfile "$LOG_FILE" &
  CHILD_PID=$!

  # Phase 1: Wait up to 40s for quicktunnel hostname & at least 1 edge connection
  HOST=""
  READY=0
  i=0
  while [ "$i" -lt 20 ]; do
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      echo "[scan3d-tunnel] cloudflared exited during startup." >&2
      CHILD_PID=""
      return 1
    fi
    if [ -z "$HOST" ]; then
      QT_JSON="$(curl -sf --max-time 2 "http://${METRICS_LOCAL}/quicktunnel" 2>/dev/null || true)"
      HOST="$(printf '%s' "$QT_JSON" | sed -nE 's/.*"hostname"[[:space:]]*:[[:space:]]*"([a-zA-Z0-9.-]+)".*/\1/p')"
    fi
    if [ -n "$HOST" ]; then
      RD_JSON="$(curl -sf --max-time 2 "http://${METRICS_LOCAL}/ready" 2>/dev/null || true)"
      if printf '%s' "$RD_JSON" | grep -qE '"readyConnections"[[:space:]]*:[[:space:]]*[1-9]'; then
        READY=1
        break
      fi
    fi
    sleep 2
    i=$((i + 1))
  done

  if [ -z "$HOST" ] || [ "$READY" -ne 1 ]; then
    echo "[scan3d-tunnel] cloudflared did not become ready in time." >&2
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=""
    return 1
  fi

  PUB_URL="https://${HOST}"

  # Phase 2: Wait up to 36s for Cloudflare DNS propagation & end-to-end TLS routing
  E2E_OK=0
  j=0
  while [ "$j" -lt 12 ]; do
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      CHILD_PID=""
      return 1
    fi
    if verify_public_url "$PUB_URL"; then
      E2E_OK=1
      break
    fi
    sleep 3
    j=$((j + 1))
  done

  if [ "$E2E_OK" -ne 1 ]; then
    echo "[scan3d-tunnel] cloudflared URL ${PUB_URL} failed end-to-end probe." >&2
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=""
    return 1
  fi

  echo "[scan3d-tunnel] Primary HTTPS tunnel LIVE: ${PUB_URL}" >&2
  write_status "cloudflared" "$PUB_URL" "true"

  # Phase 3: Steady-state low-overhead health watchdog (every 30s, E2E check every 60s)
  UNHEALTHY=0
  CYCLE=0
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    sleep 30
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      break
    fi
    if grep -q "Unauthorized: Tunnel not found" "$LOG_FILE" 2>/dev/null; then
      echo "[scan3d-tunnel] Quick tunnel revoked by Cloudflare — rotating..." >&2
      break
    fi

    RD_JSON="$(curl -sf --max-time 4 "http://${METRICS_LOCAL}/ready" 2>/dev/null || true)"
    LOCAL_OK=0
    if printf '%s' "$RD_JSON" | grep -qE '"readyConnections"[[:space:]]*:[[:space:]]*[1-9]'; then
      LOCAL_OK=1
    fi

    CYCLE=$((CYCLE + 1))
    PROBE_OK="$LOCAL_OK"
    if [ "$LOCAL_OK" -eq 1 ] && [ $((CYCLE % 2)) -eq 0 ]; then
      if ! verify_public_url "$PUB_URL"; then
        PROBE_OK=0
      fi
    fi

    if [ "$PROBE_OK" -eq 1 ]; then
      UNHEALTHY=0
      write_status "cloudflared" "$PUB_URL" "true"
    else
      UNHEALTHY=$((UNHEALTHY + 1))
      echo "[scan3d-tunnel] Health check miss (${UNHEALTHY}/3) for ${PUB_URL}" >&2
      if [ "$UNHEALTHY" -ge 3 ]; then
        echo "[scan3d-tunnel] Cloudflare tunnel unhealthy for 90s — restarting..." >&2
        break
      fi
    fi
  done

  kill "$CHILD_PID" 2>/dev/null || true
  wait "$CHILD_PID" 2>/dev/null || true
  CHILD_PID=""
  write_status "cloudflared" "" "false"
  return 0
}

run_localhost_run() {
  : > "$LHR_LOG"
  write_status "localhost.run" "" "false"
  echo "[scan3d-tunnel] Starting fallback localhost.run HTTPS SSH tunnel..." >&2

  ssh -T \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o BatchMode=yes \
    -o ConnectTimeout=10 \
    -o ServerAliveInterval=20 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -R "80:${TARGET_HOST_PORT}" \
    nokey@localhost.run > "$LHR_LOG" 2>&1 &
  CHILD_PID=$!

  PUB_URL=""
  i=0
  while [ "$i" -lt 25 ]; do
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      echo "[scan3d-tunnel] localhost.run SSH exited during startup." >&2
      CHILD_PID=""
      return 1
    fi
    PUB_URL="$(grep -Eo 'https://[a-zA-Z0-9.-]+\.lhr\.life' "$LHR_LOG" 2>/dev/null | tail -n 1 || true)"
    if [ -n "$PUB_URL" ]; then
      break
    fi
    sleep 1
    i=$((i + 1))
  done

  if [ -z "$PUB_URL" ]; then
    echo "[scan3d-tunnel] localhost.run did not emit a public URL." >&2
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=""
    return 1
  fi

  E2E_OK=0
  j=0
  while [ "$j" -lt 8 ]; do
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      CHILD_PID=""
      return 1
    fi
    if verify_public_url "$PUB_URL"; then
      E2E_OK=1
      break
    fi
    sleep 2
    j=$((j + 1))
  done

  if [ "$E2E_OK" -ne 1 ]; then
    echo "[scan3d-tunnel] localhost.run URL ${PUB_URL} failed end-to-end probe." >&2
    kill "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
    CHILD_PID=""
    return 1
  fi

  echo "[scan3d-tunnel] Fallback HTTPS tunnel LIVE: ${PUB_URL}" >&2
  write_status "localhost.run" "$PUB_URL" "true"

  UNHEALTHY=0
  CYCLE=0
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    sleep 30
    if ! kill -0 "$CHILD_PID" 2>/dev/null; then
      break
    fi
    CYCLE=$((CYCLE + 1))
    if [ $((CYCLE % 2)) -eq 0 ]; then
      if verify_public_url "$PUB_URL"; then
        UNHEALTHY=0
        write_status "localhost.run" "$PUB_URL" "true"
      else
        UNHEALTHY=$((UNHEALTHY + 1))
        echo "[scan3d-tunnel] localhost.run E2E miss (${UNHEALTHY}/3)" >&2
        if [ "$UNHEALTHY" -ge 3 ]; then
          break
        fi
      fi
    else
      write_status "localhost.run" "$PUB_URL" "true"
    fi
  done

  kill "$CHILD_PID" 2>/dev/null || true
  wait "$CHILD_PID" 2>/dev/null || true
  CHILD_PID=""
  write_status "localhost.run" "" "false"
  return 0
}

# Main supervisor loop with exponential backoff (prevents 429 rate-limit loops!)
CF_BACKOFF=180
CF_NEXT_RETRY=0

wait_local_backend

while true; do
  NOW="$(date +%s)"
  if [ "$NOW" -ge "$CF_NEXT_RETRY" ]; then
    START_TS="$NOW"
    if run_cloudflared; then
      ELAPSED=$(( $(date +%s) - START_TS ))
      if [ "$ELAPSED" -ge 120 ]; then
        # Ran cleanly for >=2 min before needing rotation -> reset backoff
        CF_BACKOFF=180
        CF_NEXT_RETRY=$(( $(date +%s) + 10 ))
      else
        CF_NEXT_RETRY=$(( $(date +%s) + CF_BACKOFF ))
        CF_BACKOFF=$(( CF_BACKOFF * 2 ))
        [ "$CF_BACKOFF" -gt 1800 ] && CF_BACKOFF=1800
      fi
      sleep 5
      continue
    else
      echo "[scan3d-tunnel] Cloudflare failed; backing off ${CF_BACKOFF}s and switching to localhost.run fallback." >&2
      CF_NEXT_RETRY=$(( $(date +%s) + CF_BACKOFF ))
      CF_BACKOFF=$(( CF_BACKOFF * 2 ))
      [ "$CF_BACKOFF" -gt 1800 ] && CF_BACKOFF=1800
    fi
  fi

  # Fallback provider while Cloudflare is in cooldown
  run_localhost_run || true
  sleep 15
done
