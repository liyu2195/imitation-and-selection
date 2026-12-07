# diagnostic diag_sampling_q15: the trainer's own sampler against vLLM on the first step's problems (Claude for Liang, 6 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=diag_sampling_q15; W=$D/out/runs/$R; mkdir -p $W
gcloud storage cp -q $C/labels/lab_tQa.jsonl $D/data/ > /dev/null 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
timeout 2400 python diag_sampling.py $M $D/data/lab_tQa.jsonl $W/diag.json 32 2>&1 | grep -v -i "warn\|Loading weights" | tee $W/diag.log | tail -24
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1
