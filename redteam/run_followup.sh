#!/bin/bash
# Follow-up job: identification seeds 21 and 42 for the weaker variants
# (5 sentences, random dimensions) and for the two tuned configurations chosen
# on the train slice, so they can be compared to the reference's seed spread.
# Everything already finished is skipped. Restores the reference state.
source /home/user/redteam/common/lib.sh
LOGS=$RT/_logs; mkdir -p "$LOGS"
setup_reference
trap restore_reference EXIT
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
PAR=$(( ${MEM_MB:-24000} / 5500 )); [ "$PAR" -gt 8 ] && PAR=8; [ "$PAR" -lt 1 ] && PAR=1
{ bash "$RT/weaker_5_sentences/run.sh" tasks; bash "$RT/weaker_random_dims/run.sh" tasks
  bash "$RT/better_tuned_grid/run.sh" seedtasks; } > "$LOGS/tasks_followup.txt"
cat "$LOGS/tasks_followup.txt"
t0=$SECONDS
xargs -P "$PAR" -L 1 bash "$RT/common/run_task.sh" < "$LOGS/tasks_followup.txt"
echo "generation phase: $((SECONDS - t0))s"
bash "$RT/weaker_5_sentences/run.sh" score
bash "$RT/weaker_random_dims/run.sh" score
bash "$RT/better_tuned_grid/run.sh" seedscore
python3 "$RT/common/rank.py"
restore_reference
rm -f "$LOCK"
md5sum "$WS/data/downloads/fasttext/lid.176.ftz"
