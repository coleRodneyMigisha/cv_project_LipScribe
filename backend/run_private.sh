#!/usr/bin/env bash
# Keep the private Parakeet demo up on the Alienware: 127.0.0.1:8801 only, no tunnel. The public
# demo (backend/run_local.sh, port 8800) is a separate copy and this script never touches it.
#
#   bash backend/run_private.sh          watchdog: start or restart only if needed (cron, every 2 min)
#   bash backend/run_private.sh status   what is running and what /health says
#   bash backend/run_private.sh stop     stop it and keep it stopped (until "start")
#   bash backend/run_private.sh start    allow it again and start it now
#
# It restarts the server when the process is gone (crash or reboot), when /health stops answering
# (3 checks in a row), when /health reports a failure, or when loading takes over 10 minutes.
# It waits, instead of starting, while the shared GPU has too little free memory, and backs off
# after 4 starts in an hour so a broken install is not restarted forever.
#
# From a laptop:  ssh -L 8801:127.0.0.1:8801 alienware   then open http://localhost:8801/?mode=parakeet
cd "$(dirname "$0")/.." || exit 1
PORT="${PRIVATE_PORT:-8801}"
MIN_FREE_MB="${MIN_FREE_MB:-7000}"          # 0 skips the GPU check (tests)
MAX_STARTS="${MAX_STARTS:-4}"
LOAD_LIMIT_S="${LOAD_LIMIT_S:-600}"
S=logs/private
mkdir -p "$S"

say() { echo "$(date '+%F %T') $*" >> "$S/watchdog.log"; [ -t 1 ] && echo "$*"; return 0; }

# the pid file is trusted only if that process is really our server (pids are reused after a reboot)
alive() { [ -s "$S/pid" ] && grep -qa -- "--port.$PORT" "/proc/$(cat "$S/pid")/cmdline" 2>/dev/null; }

health() {  # prints: ok | loading | failed | silent
  curl -s -m 10 "http://127.0.0.1:$PORT/health" | python3 -c '
import json, sys
try:
    h = json.load(sys.stdin)
except Exception:
    print("silent"); sys.exit()
print("ok" if h.get("ok") else "loading" if h.get("loading") else "failed")'
}

stop_server() {
  if alive; then
    p=$(cat "$S/pid"); kill "$p" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$p" 2>/dev/null
  fi
  rm -f "$S/pid" "$S/silent"
}

start_server() {
  now=$(date +%s)
  touch "$S/starts"
  recent=$(awk -v t=$((now - 3600)) '$1 > t' "$S/starts")
  if [ "$(printf '%s' "$recent" | grep -c .)" -ge "$MAX_STARTS" ]; then
    say "not starting: $MAX_STARTS starts in the last hour (see $S/server.log)"; return 1
  fi
  if [ "$MIN_FREE_MB" -gt 0 ]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -z "$free" ] || [ "$free" -lt "$MIN_FREE_MB" ]; then
      say "waiting: GPU free memory ${free:-unreadable} MiB, need $MIN_FREE_MB"; return 1
    fi
  fi
  { [ -n "$recent" ] && echo "$recent"; echo "$now"; } > "$S/starts"
  if [ -f "$S/server.log" ] && [ "$(stat -c %s "$S/server.log")" -gt 20000000 ]; then
    mv "$S/server.log" "$S/server.log.1"
  fi
  if [ -n "${PRIVATE_CMD:-}" ]; then          # tests
    setsid nohup $PRIVATE_CMD --port "$PORT" >> "$S/server.log" 2>&1 < /dev/null 9>&- &
  else
    DEMO_MODELS=parakeet PYTHONPATH=.:asr_pkgs HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 setsid nohup \
      .venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port "$PORT" --ws-max-size 16777216 \
      >> "$S/server.log" 2>&1 < /dev/null 9>&- &
  fi
  echo $! > "$S/pid"
  rm -f "$S/silent"
  say "started (pid $!)"
}

watch() {
  [ -f "$S/disabled" ] && return 0
  if ! alive; then
    start_server; return
  fi
  case "$(health)" in
    ok) rm -f "$S/silent" ;;
    loading)
      age=$(( $(date +%s) - $(stat -c %Y "$S/pid") ))
      if [ "$age" -gt "$LOAD_LIMIT_S" ]; then say "restart: still loading after ${age}s"; stop_server; start_server; fi ;;
    failed) say "restart: /health reports a failure"; stop_server; start_server ;;
    *)
      n=$(( $(cat "$S/silent" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$S/silent"
      if [ "$n" -ge 3 ]; then say "restart: no answer $n checks in a row"; stop_server; start_server; fi ;;
  esac
}

exec 9> "$S/lock"
flock -n 9 || exit 0

case "${1:-watch}" in
  watch)  watch ;;
  start)  rm -f "$S/disabled" "$S/starts"; watch ;;
  stop)   touch "$S/disabled"; stop_server; say "stopped by hand" ;;
  status) if alive; then echo "running (pid $(cat "$S/pid")), health: $(health)"; else echo "not running"; fi
          [ -f "$S/disabled" ] && echo "disabled by hand"; tail -n 5 "$S/watchdog.log" 2>/dev/null ;;
  *) echo "usage: $0 [watch|start|stop|status]"; exit 2 ;;
esac
