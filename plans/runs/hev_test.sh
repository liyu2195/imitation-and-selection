# held-out evaluation hev_test (Claude for Liang, 4 Dec 2026): q15_tQa_rs1
cd $D/code
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
(
R=q15_tQa_rs1; W=$D/out/runs/$R; mkdir -p $W/ad
gcloud storage ls $C/out/runs/$R/eval_end_heldout.jsonl > /dev/null 2>&1 && exit 0
gcloud storage cp -q -r "$C/out/runs/$R/r1/adapter/*" $W/ad/ > /dev/null 2>&1
timeout 3600 python cot_sample.py --model Qwen/Qwen2.5-1.5B-Instruct --lora $W/ad --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_end_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
[ -s $W/eval_end_heldout.jsonl ] && gcloud storage cp -q $W/eval_end_heldout.jsonl $C/out/runs/$R/ && echo "$R held-out uploaded"
)
