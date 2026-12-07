# run q15_tQa_grpo_steps60: grpo of q15 on label file tQa (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tQa_grpo_steps60; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
STEPS=60; MID=30
timeout 34000 python cot_grpo.py --student $M --data $D/data/lab_tQa.jsonl --out $W/grpo --gen_chunk 256 --micro 8 --steps 60 --ck_steps 30,60 2>&1 | grep -v -i warn | tail -4
A=$W/grpo/ck$STEPS

for w in $(seq 1 40); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
for set in train test heldout; do
  case $set in train) DF=$D/data/lab_tQa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
A=$W/grpo/ck$MID

for w in $(seq 1 40); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
for set in train heldout; do
  case $set in train) DF=$D/data/lab_tQa.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
