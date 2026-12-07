# MATH v2 run phi_tQa_grpo2_lr1e-4b0steps450: grpo2 of phi on label file tQa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=microsoft/Phi-4-mini-instruct; R=phi_tQa_grpo2_lr1e-4b0steps450; W=$D/out/m2runs/$R; mkdir -p $W
mkdir -p $D/m2data; gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/math2/labels/$x $D/m2data/ > /dev/null 2>&1; done
STEPS=450; MID=150
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/math2/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 90000 python cot_grpo.py --max_new 1024 --student $M --data $D/m2data/lab_tQa.jsonl --out $W/grpo --gen_chunk 64 --micro 2 --lr 1e-4 --kl_beta 0 --vllm_mem 0.3 --steps 450 --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 25,50,75,100,125,150,175,200,225,250,275,300,325,350,375,400,425,450 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck$STEPS

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_tQa.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
A=$W/grpo/ck$MID

for set in train heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/m2data/lab_tQa.jsonl; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

mkdir -p $W/ck_evals
for set in train heldout; do case $set in train) DF=$D/m2data/lab_tQa.jsonl; KT=0;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/grpo/ck300 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck300_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done

gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
