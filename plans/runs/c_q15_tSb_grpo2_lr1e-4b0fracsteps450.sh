# code benchmark run q15_tSb_grpo2_lr1e-4b0fracsteps450 (continues q15_tSb_grpo2_lr1e-4b0frac from step 150): strong GRPO of q15 on label file tSb, steps 151-450 (Claude for Liang, 5 Dec 2026)
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=q15_tSb_grpo2_lr1e-4b0fracsteps450; W=$D/out/cruns/$R; mkdir -p $W
mkdir -p $D/cdata; export COT_TASK=code; gcloud storage cp -q $C/code/labels/test.jsonl $D/cdata/ > /dev/null 2>&1
gcloud storage ls $C/code/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
for x in labsig_tSb.jsonl lab_tSb.jsonl sft_tSb.jsonl; do gcloud storage cp -q $C/code/labels/$x $D/cdata/ > /dev/null 2>&1; done
STEPS=450; MID=300
rm -rf $W/init; mkdir -p $W/init; gcloud storage cp -q -r $C/code/out/runs/q15_tSb_grpo2_lr1e-4b0frac/grpo/ck150 $W/init/ > /dev/null 2>&1
[ -s $W/init/ck150/adapter_model.safetensors ] || { echo "missing ck150 of q15_tSb_grpo2_lr1e-4b0frac: the continuation cannot start"; exit 0; }
rm -rf $W/grpo $W/eval_*.jsonl; mkdir -p $W/grpo; ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/code/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
timeout 34000 python cot_grpo.py --reward frac --label_sigs $D/cdata/labsig_tSb.jsonl --max_new 1024 --max_model_len 3200 --student $M --data $D/cdata/lab_tSb.jsonl --out $W/grpo --gen_chunk 128 --micro 4 --lr 1e-4 --kl_beta 0 --temperature 1.0 --top_p 1.0 --tis_cap 2 --steps 450 --ck_steps 200,250,300,350,400,450 --start_step 151 --init_adapter $W/init/ck150 2>&1 | tee $W/trainer.log | grep -v -i warn | tail -4
kill $LIVE 2> /dev/null
gcloud storage cp -q -r $W/grpo/ck$STEPS $W/grpo/ck$MID $C/code/out/runs/$R/grpo/ > /dev/null 2>&1; gcloud storage cp -q $W/grpo/*.jsonl $C/code/out/runs/$R/grpo/ > /dev/null 2>&1; gcloud storage cp -q $W/trainer.log $C/code/out/runs/$R/ > /dev/null 2>&1
A=$W/grpo/ck$STEPS

for set in train test heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/code/labels/heldout.jsonl $D/cdata/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/cdata/lab_tSb.jsonl; KT=0;; test) DF=$D/cdata/test.jsonl; KT=1;; heldout) DF=$D/cdata/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_end_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done
gcloud storage cp -q $W/eval_end_*.jsonl $C/code/out/runs/$R/ > /dev/null 2>&1
A=$W/grpo/ck$MID

for set in train heldout; do
  [ $set = heldout ] && for w in $(seq 1 90); do gcloud storage cp -q $C/code/labels/heldout.jsonl $D/cdata/ > /dev/null 2>&1 && break; sleep 60; done
  case $set in train) DF=$D/cdata/lab_tSb.jsonl; KT=0;; test) DF=$D/cdata/test.jsonl; KT=1;; heldout) DF=$D/cdata/heldout.jsonl; KT=1;; esac
  [ -s $DF ] || continue
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $A --data $DF --n 1 --temperature 0 --out $W/eval_mid_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1
done

gcloud storage cp -q -r $W/* $C/code/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/code/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/code/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
