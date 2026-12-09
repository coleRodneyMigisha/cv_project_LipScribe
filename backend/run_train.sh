#!/usr/bin/env bash
# Run the Parakeet training on the Alienware unattended (experiments/SPEC.md).
#
#   bash backend/run_train.sh          watchdog: start or restart only if needed (cron, every 5 min)
#   bash backend/run_train.sh status   stage, last lines of the log, validation so far
#   bash backend/run_train.sh stop     stop and stay stopped (until "start")
#   bash backend/run_train.sh start    allow it again (also clears the restart limit)
#
# The job runs data -> audio -> av -> test. Every step resumes where it stopped, so a restart after
# a crash, a reboot or a hang loses little. It restarts a job that has made no progress for 30
# minutes, waits while the GPU has too little free memory, and gives up after 5 starts in 2 hours.
cd "$(dirname "$0")/.." || exit 1
S=logs/train
mkdir -p "$S"
MIN_FREE_MB="${MIN_FREE_MB:-5500}"
MAX_STARTS=5
STALE_S=1800

say() { echo "$(date '+%F %T') $*" >> "$S/watchdog.log"; [ -t 1 ] && echo "$*"; return 0; }
alive() { [ -s "$S/pid" ] && grep -qa "run_train.sh.job" "/proc/$(cat "$S/pid")/cmdline" 2>/dev/null; }

job() {
  export PYTHONPATH=.:asr_pkgs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
         OMP_NUM_THREADS=1
  step() {
    echo "$(date '+%F %T') stage: $*"; echo "$*" > "$S/stage"
    .venv/bin/python -u "$@" || { echo "$(date '+%F %T') failed: $*"; exit 1; }
  }
  [ -f data_pk/DONE ]      || step scripts/pk_data.py
  [ -f runs_pk/audio/DONE ] || step scripts/pk_train.py audio
  [ -f runs_pk/av/DONE ]    || step scripts/pk_train.py av
  [ -f runs_pk/TEST_DONE ]  || step scripts/pk_train.py test
  echo "all done" > "$S/stage"; echo "$(date '+%F %T') all done"
}

stop_job() {   # the job is a session of its own: this takes its python and workers with it
  if alive; then
    p=$(cat "$S/pid"); pkill -TERM -s "$p" 2>/dev/null; sleep 10; pkill -KILL -s "$p" 2>/dev/null
  fi
  rm -f "$S/pid"
}

start_job() {
  now=$(date +%s); touch "$S/starts"
  recent=$(awk -v t=$((now - 7200)) '$1 > t' "$S/starts")
  if [ "$(printf '%s' "$recent" | grep -c .)" -ge "$MAX_STARTS" ]; then
    say "not starting: $MAX_STARTS starts in 2 hours (see $S/train.log)"; return 1
  fi
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -z "$free" ] || [ "$free" -lt "$MIN_FREE_MB" ]; then
    say "waiting: GPU free memory ${free:-unreadable} MiB, need $MIN_FREE_MB"; return 1
  fi
  { [ -n "$recent" ] && echo "$recent"; echo "$now"; } > "$S/starts"
  touch "$S/heartbeat"
  setsid nohup nice -n 5 bash backend/run_train.sh job >> "$S/train.log" 2>&1 < /dev/null 9>&- &
  echo $! > "$S/pid"
  say "started (pid $!)"
}

if [ "${1:-}" = "job" ]; then job; exit; fi
exec 9> "$S/lock"
flock -n 9 || exit 0
case "${1:-watch}" in
  watch)
    [ -f "$S/disabled" ] || [ -f runs_pk/TEST_DONE ] && exit 0
    if ! alive; then start_job
    elif [ $(( $(date +%s) - $(stat -c %Y "$S/heartbeat") )) -gt $STALE_S ]; then
      say "restart: no progress for $((STALE_S / 60)) minutes"; stop_job; start_job
    fi ;;
  start)  rm -f "$S/disabled" "$S/starts"; alive || start_job ;;
  stop)   touch "$S/disabled"; stop_job; say "stopped by hand" ;;
  status)
    if alive; then echo "running (pid $(cat "$S/pid")): $(cat "$S/stage" 2>/dev/null)"; else echo "not running: $(cat "$S/stage" 2>/dev/null)"; fi
    [ -f "$S/disabled" ] && echo "disabled by hand"
    tail -n 3 "$S/watchdog.log" 2>/dev/null
    grep -E "^20[0-9-]+ [0-9:]+ " "$S/train.log" 2>/dev/null | tail -n 6 | cut -c1-220 ;;
  *) echo "usage: $0 [watch|start|stop|status]"; exit 2 ;;
esac
