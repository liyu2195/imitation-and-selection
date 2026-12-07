# MATH v2 run q15_gold_rs1: rs1 of q15 on label file gold (Claude for Liang, 6 Dec 2026; strong-teacher study on MATH)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_gold_rs1; W=$D/out/m2runs/$R; mkdir -p $W
mkdir -p $D/m2data; gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/math2/labels/$x $D/m2data/ > /dev/null 2>&1; done
for w in $(seq 1 90); do gcloud storage ls $C/math2/samples/q15_r1.jsonl.gz > /dev/null 2>&1 && break; sleep 60; done   # the shared round-1 rollouts (plan mt_s_q15)
if gcloud storage cp -q $C/math2/samples/q15_r1.jsonl.gz $W/samples_r1.jsonl.gz > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo shared samples_r1 || { gcloud storage cp -q $C/math2/out/runs/$R/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz; }; then echo reused samples_r1; else timeout 9000 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M  --data $D/m2data/lab_gold.jsonl --n 8 --temperature 0.8 --out $W/samples_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -1; fi
python cot_rs_filter.py --labels $D/m2data/lab_gold.jsonl --samples $W/samples_r1.jsonl --out $W/rs_r1.jsonl | tee $W/heard_r1.json
timeout 9000 python cot_sft.py --max_len 1536 --micro 2 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2
A=$W/r1/adapter

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_gold.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
gzip -f $W/samples_r*.jsonl

gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
