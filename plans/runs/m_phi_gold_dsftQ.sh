# MATH run phi_gold_dsftQ: dsftQ of phi on label file gold (Claude for Liang, 4 Dec 2026)
cd $D/code; M=microsoft/Phi-4-mini-instruct; R=phi_gold_dsftQ; W=$D/out/mruns/$R; mkdir -p $W
mkdir -p $D/mdata; gcloud storage cp -q $C/math/data/math_test.jsonl $D/mdata/ > /dev/null 2>&1
gcloud storage ls $C/math/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/math/labels/$x $D/mdata/ > /dev/null 2>&1; done
gcloud storage cp -q $C/math/labels/dsft_goldtQ.jsonl $D/mdata/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --max_len 1536 --micro 2 --student $M --train $D/mdata/dsft_goldtQ.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/math/labels/heldout.jsonl $D/mdata/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/mdata/lab_gold.jsonl; KT=0;; test) DF=$D/mdata/math_test.jsonl; KT=1;; heldout) DF=$D/mdata/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/math/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
