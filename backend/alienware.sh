#!/usr/bin/env bash
# The one command for the Alienware, run on the laptop from anywhere in this checkout:
#
#   bash backend/alienware.sh            wait for the machine, send the code, start everything
#   bash backend/alienware.sh status     how far it is
#   bash backend/alienware.sh report     copy the report here
#   bash backend/alienware.sh stop       stop it (progress is kept; run it again to go on)
#
# Once it says "started" the laptop can be switched off. backend/run_all.py does the work there, in
# its own folder, ~/Desktop/lipscribe_return; the demos' folders are not changed. It borrows the
# Python environment, models and data of ~/Desktop/lipscribe_parakeet through links.
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
HOST="${ALIENWARE_HOST:-alienware}"
DIR="Desktop/lipscribe_return"
SSH=(ssh -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes)
far() { "${SSH[@]}" "$HOST" "$@"; }

await() {
  local said=0 out
  until out=$(far true 2>&1); do
    # these two do not mend by waiting; a name that does not resolve does, when a network is back
    case "$out" in *"Permission denied"*|*"Host key verification failed"*) echo "$out"; exit 1 ;; esac
    [ "${1:-}" = once ] && { echo "$out"; echo "The Alienware does not answer."; exit 1; }
    [ $said = 0 ] && echo "The Alienware does not answer yet ($out). Trying every 30 seconds (Ctrl+C to give up)." && said=1
    sleep 30
  done
}

halt() {
  far "if test -d $DIR/backend; then cd $DIR && python3 backend/run_all.py stop; fi"
}

send() {
  if [ -n "$(git status --porcelain -- backend lipscribe scripts experiments)" ]; then
    echo "note: sending the last commit; uncommitted changes are left out"
  fi
  # unpacked beside the old copy and swapped in at the end: a cut connection leaves the old one whole
  git archive --format=tar HEAD backend lipscribe scripts experiments | gzip | far '
    set -e
    mkdir -p "$HOME/'"$DIR"'"; cd "$HOME/'"$DIR"'"
    rm -rf .new; mkdir .new; tar xzf - -C .new
    test -f .new/backend/run_all.py
    for x in backend lipscribe scripts experiments; do
      rm -rf ".old_$x"; if [ -e "$x" ]; then mv "$x" ".old_$x"; fi
      mv ".new/$x" "$x"; rm -rf ".old_$x"
    done
    rm -rf .new'
}

links() {
  far '
    set -e
    o="$HOME/Desktop/lipscribe_parakeet"; cd "$HOME/'"$DIR"'"
    test -d "$o" || { echo "$o is missing"; exit 1; }
    mkdir -p logs weights_inbox pretrained "$o/data_pk" "$o/runs_pk"
    for x in .venv asr_pkgs models Data data data_pk runs_pk; do
      if [ -e "$o/$x" ] && [ ! -e "$x" ]; then ln -sfn "$(readlink -f "$o/$x")" "$x"; fi
    done
    for f in "$o"/pretrained/*; do
      [ -e "$f" ] || continue
      n=$(basename "$f"); if [ ! -e "pretrained/$n" ]; then ln -sfn "$(readlink -f "$f")" "pretrained/$n"; fi
    done'
}

case "${1:-start}" in
  start)
    await
    for try in 1 2 3; do
      if halt && send && links && far "cd $DIR && python3 backend/run_all.py start"; then break; fi
      [ $try = 3 ] && { echo "Could not start it. What was running there may be stopped now; run this again."; exit 1; }
      echo "That did not work (a dropped connection?); again."; sleep 10; await
    done
    echo "Checking that the first steps work (up to 20 minutes; closing this window does no harm)."
    s=""
    for _ in $(seq 120); do
      sleep 10
      s=$(far "cd $DIR && python3 backend/run_all.py status" 2>/dev/null) || continue
      if grep -qE '^  check +failed' <<< "$s"; then head -4 <<< "$s"; echo "It cannot run as things are: see the line above."; exit 1; fi
      if grep -qE '^  selftest +(done|failed|skipped)|^finished' <<< "$s"; then break; fi
    done
    echo "$s"
    echo
    if grep -q '^finished' <<< "$s"; then echo "Nothing is left to run. The result: bash backend/alienware.sh report"
    elif ! grep -qE '^  selftest +done' <<< "$s"; then echo "Started, but the self-test has not passed. It goes on; look at: $DIR/logs/all/selftest.log"
    elif grep -qE '^  [a-z_]+ +(failed|out of time)' <<< "$s"; then echo "Started, but a step has failed (above). The rest goes on; its log is in $DIR/logs/all/"
    elif ! grep -q '^running' <<< "$s"; then echo "Started, but it is not running just now. Look again in 10 minutes: bash backend/alienware.sh status"
    else echo "All good. It now runs by itself; the laptop can be switched off."; fi ;;
  status) await once; far "cd $DIR && python3 backend/run_all.py status" ;;
  stop)   await once; far "cd $DIR && python3 backend/run_all.py stop" ;;
  report)
    await once
    far "cd $DIR && .venv/bin/python -u scripts/pk_lips.py report >/dev/null 2>&1; test -f runs_pk/REPORT.md" || { echo "No report yet."; exit 1; }
    mkdir -p reports/alienware_return
    far "cd $DIR"' && files=runs_pk/REPORT.md
         for x in compare combine test; do if test -f runs_pk/lips/$x.json; then files="$files runs_pk/lips/$x.json"; fi; done
         tar cf - $files' | tar xf - -C reports/alienware_return --strip-components=1 ||
      { echo "The copy was cut short; run this again."; exit 1; }
    echo "reports/alienware_return/REPORT.md" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
