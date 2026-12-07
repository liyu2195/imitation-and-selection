# untrained student q14 on MATH v2: 16 samples per checked sibling (math2/labels/sib_checked.jsonl), the same sampling as the training-row tries (Claude for Liang, 5 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-14B-Instruct; R=sib16_q14; W=$D/out/m2runs/$R; mkdir -p $W $D/m2data
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
gcloud storage cp -q $C/math2/labels/sib_checked.jsonl $D/m2data/ > /dev/null 2>&1
timeout 40000 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --gpu_mem 0.9 --model $M --data $D/m2data/sib_checked.jsonl --n 16 --out $W/heldout16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/heldout16.jsonl $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/heldout16.jsonl ]; then echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"; fi
