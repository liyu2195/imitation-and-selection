# checkpoint evaluations q15b0s450: q15_tQa_grpo2_lr1e-4b0steps450@225,300,375 q15_tQb_grpo2_lr1e-4b0steps450@225,300,375 (Claude for Liang, 4 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=ckeval_q15b0s450; W=$D/out/runs/$R; mkdir -p $W $D/adapters
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
ALL=1
SRC=q15_tQa_grpo2_lr1e-4b0steps450; gcloud storage cp -q $C/labels/lab_tQa.jsonl $D/data/ > /dev/null 2>&1; mkdir -p $W/$SRC
gcloud storage cp -q "$C/out/runs/$SRC/ck_evals/*" $W/$SRC/ > /dev/null 2>&1
for set in heldout train; do
  O=$W/$SRC/eval_ck225_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck225; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck225/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQa.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
for set in heldout train; do
  O=$W/$SRC/eval_ck300_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck300; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck300/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQa.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
for set in heldout train; do
  O=$W/$SRC/eval_ck375_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck375; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck375/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQa.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
SRC=q15_tQb_grpo2_lr1e-4b0steps450; gcloud storage cp -q $C/labels/lab_tQb.jsonl $D/data/ > /dev/null 2>&1; mkdir -p $W/$SRC
gcloud storage cp -q "$C/out/runs/$SRC/ck_evals/*" $W/$SRC/ > /dev/null 2>&1
for set in heldout train; do
  O=$W/$SRC/eval_ck225_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck225; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck225/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQb.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
for set in heldout train; do
  O=$W/$SRC/eval_ck300_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck300; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck300/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQb.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
for set in heldout train; do
  O=$W/$SRC/eval_ck375_$set.jsonl; [ -s $O ] && continue
  A=$D/adapters/${SRC}_ck375; mkdir -p $A; [ -s $A/adapter_config.json ] || gcloud storage cp -q "$C/out/runs/$SRC/grpo/ck375/*" $A/ > /dev/null 2>&1
  case $set in train) DF=$D/data/lab_tQb.jsonl;; heldout) DF=$D/data/heldout.jsonl;; esac
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $O --keep_text 0 2>&1 | grep -v -i warn | tail -1
  [ -s $O ] && gcloud storage cp -q $O $C/out/runs/$SRC/ck_evals/ > /dev/null 2>&1 || ALL=0
done
if [ $ALL = 1 ]; then echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"; fi
