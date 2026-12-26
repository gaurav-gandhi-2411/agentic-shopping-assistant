#!/bin/bash
# Sequential, one model at a time (8 GB GPU). Resumable: judge.py skips cand_ids already written.
# usage: run_judges.sh <work_dir>   (set PYTHON to choose the interpreter)
WORK="${1:?usage: run_judges.sh <work_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
# The log redirect below runs before judge.py can refuse, so ask the Python guard first.
"$PY" -X utf8 -I "$HERE/common.py" --work-dir "$WORK" || exit 2
status=0
for m in llama3.1:8b gemma2:9b qwen2.5:14b; do
  if ! "$PY" -X utf8 -I "$HERE/judge.py" --work-dir "$WORK" "$m" screen_input700.jsonl >> "$WORK/judges.log" 2>&1; then
    echo "judge.py failed for $m, see $WORK/judges.log" >&2
    status=1
  fi
done
[ "$status" -eq 0 ] || exit "$status"
echo ALLDONE >> "$WORK/judges.log"
