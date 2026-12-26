#!/bin/bash
# Sequential, one model at a time (8 GB GPU). Resumable: judge.py skips cand_ids already written.
# usage: run_judges.sh <work_dir>   (set PYTHON to choose the interpreter)
WORK="${1:?usage: run_judges.sh <work_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
# The log redirect below runs before judge.py can refuse, so refuse a work dir in evals/r1/ here.
case "$(cd "$WORK" && pwd)/" in
  "$(dirname "$HERE")"/*) echo "work dir must be outside evals/r1/" >&2; exit 2 ;;
esac
for m in llama3.1:8b gemma2:9b qwen2.5:14b; do
  "$PY" -X utf8 -I "$HERE/judge.py" --work-dir "$WORK" "$m" screen_input700.jsonl >> "$WORK/judges.log" 2>&1
done
echo ALLDONE >> "$WORK/judges.log"
