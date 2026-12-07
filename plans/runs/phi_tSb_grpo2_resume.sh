# run phi_tSb_grpo2, resumed (Claude for Liang, 4 Dec 2026): the first attempt on st-sft7 stopped at step 116 when the machine reached its
# 6-hour limit; this continues from the step-100 checkpoint on the same disk (same data order and rollout seeds; AdamW restarts).
cd $D/code; M=microsoft/Phi-4-mini-instruct; R=phi_tSb_grpo2; W=$D/out/runs/$R; mkdir -p $W
gcloud storage ls $C/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in lab_tSb.jsonl sft_tSb.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done
STEPS=150; MID=100
[ -s $W/grpo/ck100/adapter_model.safetensors ] || { echo "no ck100 on disk: cannot resume"; exit 1; }
python3 - $W/grpo <<'PY'
import json, os, sys
d = sys.argv[1]
for name in ('train_log.jsonl', 'samples.jsonl'):   # drop the first attempt's steps after the checkpoint
    p = os.path.join(d, name)
    if not os.path.exists(p): continue
    keep = [l for l in open(p) if l.strip() and json.loads(l)['step'] <= 100]
    open(p, 'w').writelines(keep); print(name, 'kept', len(keep), 'lines')
PY
rm -rf $W/grpo/ck125 $W/grpo/ck150 $W/grpo/_cur
mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --student $M --data $D/data/lab_tSb.jsonl --out $W/grpo --gen_chunk 64 --micro 2  --temperature 1.0 --top_p 1.0 --tis_cap 2 --ck_steps 125,150 --start_step 101 --init_adapter $W/grpo/ck100 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
A=$W/grpo/ck$STEPS

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tSb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
A=$W/grpo/ck$MID

for set in train heldout; do
  [ $set = heldout ] && for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/data/lab_tSb.jsonl; KT=0;; test) DF=$D/data/gsm_test.jsonl; KT=1;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
