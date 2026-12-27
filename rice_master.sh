#!/usr/bin/env bash
# =====================================================================================================
# rice_master.sh - the whole analysis in one command, from the master data to every figure and table:
#
#   1 pipeline       python rice_pipeline.py all        (every step; GPU steps reuse their caches)
#   2 contribution   python rice_contribution.py        (how much each data type adds)
#   3 ensemble       python rice_ensemble.py            (first layer: trees, formula, network, GNN + their mix)
#   4 layer2         python rice_layer2.py              (second layer: your combo rules, data/layer2_rules.tsv;
#                                                        since 2026-11-25 used only to break near-ties)
#   5 final          python rice_final.py               (THE FINAL PREDICTIONS: every gene, best guess, evidence,
#                                                        abstract; first layer decides, layer 2 breaks ties)
#   6 omicscheck     python rice_omics_check.py         (known genes re-examined: omics vs sequence witnesses)
#   7 figures        Rscript rice_figures.R             (every figure, PDF + TIFF, and its numbers; then
#                    Rscript rice_paper_figures.R        the paper's figure set with full legends, if present)
#   8 examples       python rice_examples_excel.py      (example genes, explained, in Excel)
#   9 sourcedata     python rice_source_data.py         (one Excel sheet of numbers per figure)
#
#   cd ~/rice_pipeline
#   nohup bash rice_master.sh > master.log 2>&1 &     # start; you can close the terminal
#   bash rice_master.sh status                        # where it is, any time, from any terminal
#   tail -f logs/3_ensemble.log                       # follow one stage
#   bash rice_master.sh --from layer2                 # e.g. after editing data/layer2_rules.tsv (minutes)
#   bash rice_master.sh --from final                  # the final predictions, figures and tables again
#   bash rice_master.sh --from ensemble               # start again from a stage (after a stop or a fix)
#   bash rice_master.sh --pipeline-from function      # stage 1 starts at that pipeline step (all --from ...)
#   bash rice_master.sh stop                          # stop the run (finished work is kept)
#
# Function categories: data/function_categories.tsv (or --categories in master_pipeline_args.txt). The
# 2026-11-20 catalog has 77 categories in 9 groups with a 'parent' column: the ensemble then counts a gene
# known for a category as known for the general category above it, and the figures are paged by group.
# Rules of the second layer: data/layer2_rules.tsv (59 pair rules + 124 single links, 2026-11-20).
# Options of the pipeline: master_pipeline_args.txt (one line, e.g. --llm-model qwen2.5:14b --threads 8;
# rice_clean.py writes it from your last run). They go to stages 1-6.
# The omicscheck stage asks Ollama about the conflicts' papers (OMICS_EVIDENCE=0 turns that off).
# Settings (environment variables): PY_ENV=rice  R_ENV=renv  (conda environments), BOOT=1000 (bootstrap
# rounds of the confidence intervals), PYTHON / RSCRIPT (commands to use instead of "conda run").
# A failed stage is reported and the run goes on with the next stages (they skip what they cannot
# draw), except the pipeline: without it nothing else can run.
# Watchdog: the pipeline refreshes output/run_status.json every 30 s. If that stops for WATCH_MIN
# minutes (default 45) while it runs, the process is frozen: it is stopped and started again once
# from the step it froze in (all --from <step>). Other stages: a warning when their log is silent
# that long.
# =====================================================================================================
set -u
cd "$(dirname "$0")" || exit 1
VERSION="2026-11-30"
STAGES=(pipeline contribution ensemble layer2 final omicscheck figures examples sourcedata)
PY_ENV="${PY_ENV:-rice}"
R_ENV="${R_ENV:-renv}"
BOOT="${BOOT:-1000}"
OMICS_EVIDENCE="${OMICS_EVIDENCE:-1}"
EVID_ARG=()
[ "$OMICS_EVIDENCE" = 1 ] && EVID_ARG=(--evidence-types)
WATCH_MIN="${WATCH_MIN:-45}"
WATCH_S="${WATCH_S:-$((WATCH_MIN * 60))}"    # the same in seconds
GRACE_S="${GRACE_S:-300}"                   # a stage is not judged in its first 5 minutes
PIPE_STEPS=(download integrate bed embed train llm-labels labels motifs proteins blast protein-embed ppi coexp
            function cards report export)
STATUS=master_status.txt
PIDFILE=.master.pid
mkdir -p logs

# ---------------------------------------------------------------- how to run Python and R
find_conda() {
  local c
  for c in "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null)" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" \
           "$HOME/miniforge3/bin/conda" "$HOME/mambaforge/bin/conda" "/opt/conda/bin/conda"; do
    if [ -n "$c" ] && [ -x "$c" ]; then echo "$c"; return 0; fi
  done
  return 1
}
CONDA="$(find_conda || true)"
py() {
  if [ -n "${PYTHON:-}" ]; then $PYTHON "$@"
  elif [ -n "$CONDA" ]; then "$CONDA" run --no-capture-output -n "$PY_ENV" python "$@"
  else python "$@"; fi
}
rs() {
  if [ -n "${RSCRIPT:-}" ]; then $RSCRIPT "$@"
  elif [ -n "$CONDA" ]; then "$CONDA" run --no-capture-output -n "$R_ENV" Rscript "$@"
  else Rscript "$@"; fi
}

PIPE_ARGS=()
if [ -f master_pipeline_args.txt ]; then
  # shellcheck disable=SC2207
  eval "PIPE_ARGS=($(grep -v '^[[:space:]]*#' master_pipeline_args.txt | tr '\n' ' '))"
fi
OUT=output
CATS_FILE=data/function_categories.tsv
for ((i = 0; i < ${#PIPE_ARGS[@]}; i++)); do
  case "${PIPE_ARGS[$i]}" in
    --out-dir) OUT="${PIPE_ARGS[$((i + 1))]:-output}" ;;
    --out-dir=*) OUT="${PIPE_ARGS[$i]#--out-dir=}" ;;
    --categories) CATS_FILE="${PIPE_ARGS[$((i + 1))]:-$CATS_FILE}" ;;
    --categories=*) CATS_FILE="${PIPE_ARGS[$i]#--categories=}" ;;
  esac
done
export RICE_CATEGORIES="$CATS_FILE"          # rice_figures.R reads the groups from it

# ---------------------------------------------------------------- status
declare -A STATE START END NOTE
now() { date +%s; }
hms() { local s=$1; printf "%dh %02dm" $((s / 3600)) $(((s % 3600) / 60)); }
write_status() {
  {
    echo "rice_master $VERSION   pid $$   started $(date -d "@$RUN_START" '+%Y-%m-%d %H:%M')   updated $(date '+%H:%M:%S')"
    echo "pipeline options: ${PIPE_ARGS[*]:-(none)}"
    echo
    printf "  %-3s %-13s %-9s %-17s %s\n" "#" "stage" "state" "time" "log"
    local k=1 s t
    for s in "${STAGES[@]}"; do
      t=""
      if [ -n "${START[$s]:-}" ]; then
        if [ -n "${END[$s]:-}" ]; then t="$(hms $((END[$s] - START[$s])))"; else t="$(hms $(($(now) - START[$s]))) so far"; fi
      fi
      printf "  %-3s %-13s %-9s %-17s %s\n" "$k" "$s" "${STATE[$s]:-waiting}" "$t" "logs/${k}_$s.log${NOTE[$s]:+   (${NOTE[$s]})}"
      k=$((k + 1))
    done
  } > "$STATUS.tmp" && mv -f "$STATUS.tmp" "$STATUS" || echo "[$(date '+%H:%M')] could not write $STATUS" >&2
}

show_status() {
  if [ ! -f "$STATUS" ]; then echo "No run yet (no $STATUS). Start one with:  nohup bash rice_master.sh > master.log 2>&1 &"; return; fi
  cat "$STATUS"
  local pid; pid="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo; echo "running (pid $pid)"; else echo; echo "not running"; fi
  local cur; cur="$(awk '$3 == "running" {print $1 "_" $2}' "$STATUS" | head -1)"
  if [ -n "$cur" ] && [ -f "logs/$cur.log" ]; then
    echo; echo "last lines of logs/$cur.log:"; tail -n 4 "logs/$cur.log" | cut -c1-220
    if [ "$cur" = "1_pipeline" ]; then echo; py rice_pipeline.py status --out-dir "$OUT" 2>/dev/null | grep -v '^\[paths\]' | head -40; fi
  fi
  if [ -f master.log ]; then echo; echo "last lines of master.log:"; tail -n 3 master.log; fi
}

kill_tree() {   # a process and everything it started, the children first
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
  kill -TERM "$1" 2>/dev/null
}

case "${1:-}" in
  status) show_status; exit 0 ;;
  stop)
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill_tree "$pid"
      echo "stopped run $pid (finished stages and the caches are kept). Go on with:"
      echo "  nohup bash rice_master.sh --from <stage> > master.log 2>&1 &      (bash rice_master.sh status shows the stages)"
    else echo "no run is going"; fi
    exit 0 ;;
  -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
esac

FROM="pipeline"
PIPELINE_FROM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="${2:-}"; shift 2 ;;
    --from=*) FROM="${1#--from=}"; shift ;;
    --pipeline-from) PIPELINE_FROM="${2:-}"; shift 2 ;;
    --pipeline-from=*) PIPELINE_FROM="${1#--pipeline-from=}"; shift ;;
    *) echo "ERROR: unknown option $1 (see: bash rice_master.sh --help)"; exit 2 ;;
  esac
done
if [[ ! " ${STAGES[*]} " == *" $FROM "* ]]; then echo "ERROR: --from needs one of: ${STAGES[*]}"; exit 2; fi
if [ -n "$PIPELINE_FROM" ] && [[ ! " ${PIPE_STEPS[*]} " == *" $PIPELINE_FROM "* ]]; then
  echo "ERROR: --pipeline-from needs one of: ${PIPE_STEPS[*]}"; exit 2
fi

old="$(cat "$PIDFILE" 2>/dev/null || true)"
if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then echo "ERROR: a run is already going (pid $old): bash rice_master.sh status"; exit 1; fi
echo $$ > "$PIDFILE"
RUN_START=$(now)
exec 3>&1              # the run's own output (master.log), also from inside a stage's redirection
on_stop() {
  local c s
  for c in $(pgrep -P $$ 2>/dev/null); do kill_tree "$c"; done
  for s in "${STAGES[@]}"; do
    if [ "${STATE[$s]:-}" = running ]; then STATE[$s]=stopped; END[$s]=$(now); fi
  done
  write_status
  echo "[$(date '+%H:%M')] stopped" >&3
  exit 130
}
trap 'rm -f "$PIDFILE"' EXIT
trap on_stop INT TERM
for s in "${STAGES[@]}"; do
  [ "$s" = "$FROM" ] && break
  STATE[$s]="skipped"
done
write_status

# ---------------------------------------------------------------- checks before starting
echo "rice_master $VERSION  $(date '+%Y-%m-%d %H:%M')  in $(pwd)"
echo "python: ${PYTHON:-conda env $PY_ENV}   R: ${RSCRIPT:-conda env $R_ENV}   pipeline options: ${PIPE_ARGS[*]:-(none)}"
[ -n "$PIPELINE_FROM" ] && echo "stage 1 starts at the pipeline's $PIPELINE_FROM step"
missing=0
for f in rice_pipeline.py rice_contribution.py rice_ensemble.py rice_layer2.py rice_final.py rice_omics_check.py \
         rice_figures.R rice_examples_excel.py rice_source_data.py; do
  [ -f "$f" ] || { echo "MISSING: $f (copy it into $(pwd))"; missing=1; }
done
[ "$missing" = 0 ] || exit 1
if ! py -c "import pandas, numpy, scipy, sklearn, openpyxl" 2>logs/0_python_check.log; then
  echo "ERROR: Python env '$PY_ENV' lacks pandas / numpy / scipy / scikit-learn / openpyxl (see logs/0_python_check.log)"; exit 1
fi
py -c "import torch" 2>/dev/null || echo "note: no PyTorch in '$PY_ENV': the embed steps can only reuse their caches"
if ! rs -e 'for (p in c("ggplot2", "patchwork")) if (!requireNamespace(p, quietly = TRUE)) stop("missing R package ", p)' \
     >logs/0_r_check.log 2>&1; then
  echo "WARNING: R env '$R_ENV' is not ready for the figures (see logs/0_r_check.log); stages 1-3 run anyway"
fi
if [[ " ${PIPE_ARGS[*]:-} " == *" --llm-model "* ]] && ! curl -s --max-time 3 http://localhost:11434/api/tags >/dev/null; then
  echo "WARNING: master_pipeline_args.txt asks for a language model but Ollama is not answering on localhost:11434;"
  echo "         start it (ollama serve) or the llm steps reuse only what is cached"
fi
if [ -f "$CATS_FILE" ]; then
  n_cat=$(grep -v '^[[:space:]]*#' "$CATS_FILE" | grep -v '^[[:space:]]*$' | grep -vc '^category[[:space:]]*pattern')
  if head -n 50 "$CATS_FILE" | grep -q '^category[[:space:]].*[[:space:]]parent'; then
    echo "categories: $n_cat in $CATS_FILE (with groups and parents)"
  else
    echo "categories: $n_cat in $CATS_FILE (old format: no groups or parents; figures are not grouped)"
  fi
else
  echo "categories: no $CATS_FILE yet - the pipeline writes its 37 default categories there"
fi
if [ -f data/layer2_rules.tsv ]; then
  echo "second-layer rules: $(grep -v '^[[:space:]]*#' data/layer2_rules.tsv | grep -v '^target[[:space:]]' | grep -c .) in data/layer2_rules.tsv"
  py rice_layer2.py --check "${PIPE_ARGS[@]}" 2>&1 | grep -v '^\[paths\]' | sed 's/^/  /' | head -12
else
  echo "WARNING: no data/layer2_rules.tsv: the layer2 stage will fail (copy it into data/); the rest runs"
fi
py -u rice_pipeline.py check "${PIPE_ARGS[@]}" > logs/0_check.log 2>&1 || true
echo "input check -> logs/0_check.log;  free disk: $(df -h . | awk 'NR == 2 {print $4}')"

# ---------------------------------------------------------------- the stages
mtime() { stat -c %Y "$1" 2>/dev/null || echo 0; }

stage_cmd() {   # stage [pipeline step to start at]
  case "$1" in
    pipeline)     py -u rice_pipeline.py all ${2:+--from "$2"} "${PIPE_ARGS[@]}" ;;
    contribution) py -u rice_contribution.py "${PIPE_ARGS[@]}" ;;
    ensemble)     py -u rice_ensemble.py "${PIPE_ARGS[@]}" ;;
    layer2)       py -u rice_layer2.py "${PIPE_ARGS[@]}" ;;
    final)        py -u rice_final.py "${PIPE_ARGS[@]}" ;;
    omicscheck)   py -u rice_omics_check.py "${EVID_ARG[@]}" "${PIPE_ARGS[@]}" ;;
    figures)      rs rice_figures.R "$OUT" "$BOOT" && { [ ! -f rice_paper_figures.R ] || rs rice_paper_figures.R "$OUT"; } ;;
    examples)     py -u rice_examples_excel.py --out-dir "$OUT" --categories "$CATS_FILE" ;;
    sourcedata)   py -u rice_source_data.py --out-dir "$OUT" ;;
  esac
}

run_stage() {   # k stage: runs it in the background, refreshes the status every 30 s, watches it
  local k=$1 s=$2
  local log="logs/${k}_$s.log" from="" tries=0 rc=0 frozen warned=0 step age
  [ "$s" = pipeline ] && from="$PIPELINE_FROM"
  STATE[$s]=running; START[$s]=$(now); unset "END[$s]"; NOTE[$s]=""; write_status
  echo "[$(date '+%H:%M')] stage $k/${#STAGES[@]} $s ...   (log: $log)"
  : > "$log"
  while true; do
    stage_cmd "$s" "$from" >> "$log" 2>&1 &
    CHILD=$!
    local t_run; t_run=$(now)
    frozen=""
    while kill -0 "$CHILD" 2>/dev/null; do
      sleep 30 & wait $!
      kill -0 "$CHILD" 2>/dev/null || break      # finished: no judging
      write_status
      if [ "$s" = pipeline ]; then
        local m; m=$(mtime "$OUT/run_status.json")
        age=$(( $(now) - m ))
        if [ $(( $(now) - t_run )) -gt "$GRACE_S" ] && [ "$m" -ge "$t_run" ] && [ "$age" -gt "$WATCH_S" ]; then
          step="$(grep -o '"current_step": *"[^"]*"' "$OUT/run_status.json" 2>/dev/null | sed 's/.*"\([^"]*\)"$/\1/')"
          frozen="${step:-unknown}"
          break
        fi
      elif [ $warned = 0 ] && [ $(( $(now) - t_run )) -gt "$GRACE_S" ] && [ $(( $(now) - $(mtime "$log") )) -gt "$WATCH_S" ]; then
        warned=1
        NOTE[$s]="no news in its log for $((WATCH_S / 60))+ min: bash rice_master.sh status"
        echo "[$(date '+%H:%M')] WARNING stage $s: nothing new in $log for $((WATCH_S / 60)) min (still running)" >&3
      fi
    done
    if [ -n "$frozen" ]; then
      echo "[$(date '+%H:%M')] stage pipeline: its status stopped refreshing for $((WATCH_S / 60)) min during the" \
           "$frozen step: the process is frozen; stopping it" >&3
      kill_tree "$CHILD"
      wait "$CHILD" 2>/dev/null
      if [ $tries -lt 1 ] && [ "$frozen" != unknown ]; then
        tries=$((tries + 1))
        from="$frozen"
        NOTE[$s]="froze in $frozen, started again from it"
        echo "[$(date '+%H:%M')] stage pipeline: starting again from the $frozen step (all --from $frozen)" >&3
        echo "===== $(date '+%Y-%m-%d %H:%M') frozen in $frozen: started again from it =====" >> "$log"
        continue
      fi
      NOTE[$s]="froze in $frozen twice"
      rc=124
    else
      wait "$CHILD"; rc=$?
    fi
    break
  done
  CHILD=""
  END[$s]=$(now)
  if [ $rc -eq 0 ]; then STATE[$s]=done; else STATE[$s]=failed; fi
  write_status
  echo "[$(date '+%H:%M')] stage $k $s: ${STATE[$s]} after $(hms $((END[$s] - START[$s])))"
  if [ $rc -ne 0 ]; then echo "  last lines of $log:"; tail -n 8 "$log" | sed 's/^/    /'; fi
  return $rc
}

started=0
k=0
for s in "${STAGES[@]}"; do
  k=$((k + 1))
  if [ "$s" = "$FROM" ]; then started=1; fi
  if [ $started = 0 ]; then STATE[$s]="skipped"; continue; fi
  case "$s" in
    pipeline)     run_stage $k $s || {
                    echo "The pipeline failed, so the later stages cannot run. Fix it, then:"
                    echo "  nohup bash rice_master.sh --pipeline-from <step> > master.log 2>&1 &   (the step it stopped in)"
                    exit 1; } ;;
    *)            run_stage $k $s ;;
  esac
done
write_status

# ---------------------------------------------------------------- what came out
echo
echo "finished in $(hms $(($(now) - RUN_START))).  Results:"
echo "  $OUT/rice_gene_master_table.csv, $OUT/gene_function_table.csv     the pipeline's main tables"
echo "  $OUT/ensemble/ensemble_calls.csv, ensemble_summary.csv             first layer: the four models and their mix"
echo "  $OUT/final/final_predictions_all_genes.xlsx (and .csv)             FINAL: every gene, best guess, evidence, abstract"
echo "  $OUT/final/final_calls.csv                                         FINAL calls (first layer; layer 2 breaks ties)"
echo "  $OUT/omics_check/known_gene_verdicts.csv, extra_functions.csv      known genes re-examined by omics"
echo "  $OUT/layer2/layer2_summary.csv                                     second layer: your rules, tested"
echo "  $OUT/figures/*.pdf, *.tiff                                          every figure"
echo "  $OUT/figures/figure_source_data.xlsx                                the numbers behind every figure"
echo "  $OUT/figures/example_genes.xlsx                                     example genes, explained"
failed=""
for s in "${STAGES[@]}"; do [ "${STATE[$s]:-}" = failed ] && failed="$failed $s"; done
if [ -n "$failed" ]; then
  echo
  echo "FAILED:$failed  - see logs/<n>_<stage>.log; after a fix:  nohup bash rice_master.sh --from <stage> > master.log 2>&1 &"
  exit 1
fi
exit 0
