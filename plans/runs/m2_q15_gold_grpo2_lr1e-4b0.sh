# MATH v2 run q15_gold_grpo2_lr1e-4b0: grpo2 of q15 on label file gold (Claude for Liang, 6 Dec 2026; strong-teacher study on MATH)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_gold_grpo2_lr1e-4b0; W=$D/out/m2runs/$R; mkdir -p $W
mkdir -p $D/m2data; gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_gold.jsonl sft_gold.jsonl; do gcloud storage cp -q $C/math2/labels/$x $D/m2data/ > /dev/null 2>&1; done
STEPS=150; MID=100
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/math2/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --max_new 1024 --student $M --data $D/m2data/lab_gold.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 25,50,75,100,125,150 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck$STEPS

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_gold.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
A=$W/grpo/ck$MID

for set in train heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_gold.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
