# run ms_snap_q15_tQa_dsftQfull: Stage-1 snapshot of the full fine-tuning twin q15_tQa_dsftQfull: 16 samples per training row and per analysis sibling, the untrained student's settings (temperature 0.8, top-p 0.95, 512 tokens, seed 0) (Claude for Liang, 10 Dec 2026; multi-stage study)
export VLLM_USE_FLASHINFER_SAMPLER=0   # 10 Dec: the fresh environments JIT-build FlashInfer's sampler and fail (nvcc / CUDA headers mismatch); PyTorch top-p/top-k sampler instead
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=ms_snap_q15_tQa_dsftQfull; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl lab_tQb.jsonl lab_gold.jsonl dsft_tQa.jsonl dsft_tQb.jsonl ms_contested_tQ.jsonl ms_sibs_tQ.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
for w in $(seq 1 30); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
S1=$D/stage1/q15_tQa_dsftQfull; mkdir -p $S1
[ -s $S1/model.safetensors ] || gcloud storage cp -q -r "$C/out/runs/q15_tQa_dsftQfull/sft/adapter/*" $S1/ > /dev/null 2>&1
[ -s $S1/model.safetensors ] || { echo "failed: stage-1 model missing $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/ms_snap_q15_tQa_dsftQfull/RUN.failed > /dev/null 2>&1; exit 1; }
timeout 7200 python cot_sample.py --model $S1 --data $D/data/lab_tQa.jsonl --n 16 --out $W/snap_s1_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 3600 python cot_sample.py --model $S1 --data $D/data/ms_sibs_tQ.jsonl --n 16 --out $W/snap_s1_sibs16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/snap_s1_train16.jsonl ] && [ -s $W/snap_s1_sibs16.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
