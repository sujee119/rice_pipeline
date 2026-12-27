#!/bin/bash
# Resume the rice_master run after safe_stop_1230.sh, using the CPU only (written 2026-12-01).
# Run:  bash ~/rice_pipeline/resume_cpu.sh          Follow: bash ~/rice_pipeline/rice_master.sh status
# - starts at the first stage that is not "done" (finished stages and ensemble categories are kept)
# - CPU only: CUDA_VISIBLE_DEVICES is empty, and OMICS_EVIDENCE=0 so no stage calls the language model (Ollama)
#   (omicscheck still runs; only its "evidence types" part, which reads papers with qwen2.5:14b, is skipped)
# - later, with the GPU back, add the skipped part (minutes + the language model):
#       cd ~/rice_pipeline && nohup bash rice_master.sh --from omicscheck > master.log 2>&1 &
RP=$HOME/rice_pipeline
cd "$RP" || exit 1
if pgrep -f 'bash rice_master.sh' > /dev/null; then echo "A run is already going: bash rice_master.sh status"; exit 1; fi
from=""
for s in pipeline contribution ensemble layer2 final omicscheck figures examples sourcedata; do
  st=$(awk -v s="$s" '$2 == s {print $3}' master_status.txt)
  if [ "$st" != done ]; then from=$s; break; fi
done
[ -z "$from" ] && { echo "Every stage is done: nothing to resume."; exit 0; }
[ -f master.log ] && cp master.log "logs/master_before_resume_$(date +%Y%m%d-%H%M).log"
echo "Resuming from stage: $from (CPU only; omicscheck without the language model)"
CUDA_VISIBLE_DEVICES="" OMICS_EVIDENCE=0 nohup bash rice_master.sh --from "$from" > master.log 2>&1 &
sleep 5
bash rice_master.sh status
