# run q14_gold_sft: sft of q14 on label file gold (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-14B-Instruct; R=q14_gold_sft; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
timeout 7200 python cot_sample.py --gpu_mem 0.9 --model $M --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_base_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/eval_base_heldout.jsonl $C/out/runs/$R/ > /dev/null 2>&1
timeout 25000 python cot_sft.py --student $M --train $D/data/sft_gold.jsonl --out $W/sft  --micro 2 2>&1 | grep -v -i warn | tail -3
[ -s $W/sft/adapter/adapter_config.json ] || timeout 25000 python cot_sft.py --student $M --train $D/data/sft_gold.jsonl --out $W/sft  --micro 1 2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_gold.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 7200 python cot_sample.py --gpu_mem 0.9 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
