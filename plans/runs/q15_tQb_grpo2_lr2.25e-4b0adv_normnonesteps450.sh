# run q15_tQb_grpo2_lr2.25e-4b0adv_normnonesteps450 (advantage r - group mean without std; lr 2.25e-4 = 1e-4 x 2.25, the measured ratio of mean |advantage| with and without std on the strong runs' rollouts, so the average step size matches): grpo2 of q15 on label file tQb (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQb_grpo2_lr2.25e-4b0adv_normnonesteps450; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQb.jsonl sft_tQb.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
STEPS=450; MID=150
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 60000 python cot_grpo.py --student $M --data $D/data/lab_tQb.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --lr 2.25e-4 --kl_beta 0 --adv_norm none --steps 450 --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 25,50,75,100,125,150,175,200,225,250,275,300,325,350,375,400,425,450 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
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
for set in train heldout; do case $set in train) DF=$D/data/lab_tQb.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; [ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck300 --data $DF --n 1 --temperature 0 --out $W/ck_evals/eval_ck300_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
