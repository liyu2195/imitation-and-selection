# run q15_tQb_dsft1grpo2_lr1e-4b0: one epoch of distillation (dsftQ), then 150 steps of strong GRPO from that adapter, q15 on label file tQb (Claude for Liang, 5 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQb_dsft1grpo2_lr1e-4b0; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQb.jsonl sft_tQb.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
gcloud storage cp -q $C/labels/dsft_tQb.jsonl $D/data/ > /dev/null 2>&1
timeout 14000 python cot_sft.py --epochs 1 --student $M --train $D/data/dsft_tQb.jsonl --out $W/sft  2>&1 | grep -v -i warn | tail -3
A=$W/sft/adapter
[ -s $A/adapter_config.json ] || { echo "stage 1 failed"; exit 1; }
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
for set in test heldout; do
  case $set in test) DF=$D/data/gsm_test.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_s1_$set.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
done
STEPS=150; MID=100
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --init_adapter $W/sft/adapter --student $M --data $D/data/lab_tQb.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 25,50,75,100,125,150 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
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

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
