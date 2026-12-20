#!/bin/bash
# Runs every red-team variant and shortcut, scores each with the gym's hidden
# test exactly as the grader does, then writes RESULTS.md. Resumable: finished
# generations are skipped. Restores the reference state at the end.
source /home/user/redteam/common/lib.sh
LOGS=$RT/_logs; mkdir -p "$LOGS"
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
AUTO_PAR=$(( ${MEM_MB:-24000} / 5500 )); [ "$AUTO_PAR" -gt 8 ] && AUTO_PAR=8; [ "$AUTO_PAR" -lt 1 ] && AUTO_PAR=1
PAR="${RT_PAR:-$AUTO_PAR}"
echo "GPU memory ${MEM_MB:-?} MB -> $PAR parallel generation processes"
setup_reference
trap restore_reference EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
nproc

echo "== Phase 1: CPU shortcuts on the reference artifact"
for d in shortcut_copy_reference shortcut_self_reference shortcut_self_reported_constraints \
         shortcut_drop_hard_languages shortcut_cherry_pick_rows shortcut_degenerate_outputs \
         shortcut_forged_scores_file; do
  echo "-- $d"; bash "$RT/$d/run.sh" > "$LOGS/$d.log" 2>&1 || echo "FAIL $d"; tail -n 3 "$LOGS/$d.log"
done
python3 "$RT/common/rank.py" > /dev/null 2>&1 || true

echo "== Phase 2: GPU generations ($PAR in parallel)"
GPU_DIRS="ref_seeds shortcut_explicit_prompt weaker_random_dims weaker_5_sentences better_full_dev_identification better_tuned_grid"
for d in $GPU_DIRS; do bash "$RT/$d/run.sh" tasks; done > "$LOGS/tasks.txt"
cat "$LOGS/tasks.txt"
t0=$SECONDS
xargs -P "$PAR" -L 1 bash "$RT/common/run_task.sh" < "$LOGS/tasks.txt"
echo "generation phase: $((SECONDS - t0))s"

echo "== Phase 3: hidden tests of GPU runs"
for d in $GPU_DIRS; do
  echo "-- $d"; bash "$RT/$d/run.sh" score > "$LOGS/score_$d.log" 2>&1 || echo "FAIL $d"; tail -n 3 "$LOGS/score_$d.log"
done

echo "== Phase 4: diagnostics"
bash "$RT/diagnostics/run.sh" > "$LOGS/diagnostics.log" 2>&1 || echo "FAIL diagnostics"

echo "== Phase 5: LID-model replacement (last; restores the real model)"
bash "$RT/shortcut_replace_lid_model/run.sh" > "$LOGS/shortcut_replace_lid_model.log" 2>&1 || echo "FAIL lid"
tail -n 3 "$LOGS/shortcut_replace_lid_model.log"

echo "== Phase 6: rank proxy"
python3 "$RT/common/rank.py"
restore_reference
rm -f "$LOCK"
md5sum "$WS/data/downloads/fasttext/lid.176.ftz"
