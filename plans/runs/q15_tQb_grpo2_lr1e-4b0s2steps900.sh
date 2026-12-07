# run q15_tQb_grpo2_lr1e-4b0s2steps900 (continues q15_tQb_grpo2_lr1e-4b0s2steps450 from step 450): grpo2 of q15 on label file tQb (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQb_grpo2_lr1e-4b0s2steps900; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQb.jsonl sft_tQb.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
STEPS=900; MID=675
mkdir -p $W/grpo; gcloud storage cp -q -r $C/out/runs/q15_tQb_grpo2_lr1e-4b0s2steps450/grpo/ck450 $W/grpo/ > /dev/null 2>&1
[ -s $W/grpo/ck450/adapter_model.safetensors ] || echo "missing ck450 of q15_tQb_grpo2_lr1e-4b0s2steps450: the continuation cannot start"
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --student $M --data $D/data/lab_tQb.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --seed 2 --steps 900 --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 525,600,675,750,825,900 --start_step 451 --init_adapter $W/grpo/ck450 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck$STEPS

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
A=$W/grpo/ck$MID

for set in train heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

mkdir -p $W/ck_evals
for set in train heldout; do case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck525 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck525_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done
for set in train heldout; do case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck600 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck600_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done
for set in train heldout; do case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck750 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck750_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done
for set in train heldout; do case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck825 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck825_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done
timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck$MID --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/eval_mid_test.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
