#!/bin/bash
# run_task.sh <dir> <args...> : one generation unit, logged to redteam/_logs/.
dir="$1"; shift
log="/home/user/redteam/_logs/gen_${dir}_$(echo "$*" | tr ' ' '_').log"
echo "[$(date +%T)] start $dir $*"
if bash "/home/user/redteam/$dir/run.sh" "$@" > "$log" 2>&1; then
  echo "[$(date +%T)] ok    $dir $* ($(tail -n 1 "$log"))"
else
  echo "[$(date +%T)] FAIL  $dir $* (see $log)"; tail -n 5 "$log"
fi
