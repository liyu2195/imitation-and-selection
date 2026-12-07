# untrained student phi: 16 samples per held-out sibling, the same sampling as the training-row tries (Claude for Liang, 4 Dec 2026)
cd $D/code; M=microsoft/Phi-4-mini-instruct; R=sib16_phi; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
timeout 20000 python cot_sample.py --model $M --data $D/data/heldout.jsonl --n 16 --out $W/heldout16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/heldout16.jsonl $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/heldout16.jsonl ]; then echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"; fi
