# code benchmark run q15_gold_dsftC: dsftC of q15 on label file gold (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_gold_dsftC; W=$D/out/cruns/$R; mkdir -p $W
export COT_TASK=code; mkdir -p $D/cdata; gcloud storage cp -q $C/code/labels/test.jsonl $D/cdata/ > /dev/null 2>&1
gcloud storage ls $C/code/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/code/labels/$x $D/cdata/ > /dev/null 2>&1; done
gcloud storage cp -q $C/code/labels/dsft_goldtC.jsonl $D/cdata/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --max_len 2048 --micro 2 --student $M --train $D/cdata/dsft_goldtC.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/code/labels/heldout_C.jsonl $D/cdata/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/cdata/lab_gold.jsonl; KT=0;; test) DF=$D/cdata/test.jsonl; KT=1;; heldout) DF=$D/cdata/heldout_C.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/code/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/code/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/code/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
